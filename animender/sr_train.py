"""P11 controlled 5k architecture screen. Requires the independently approved screen digest."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import dataset
from .export import shader, load_model
from .losses import RestoreLoss, Weights
from .model import SR_VARIANTS, SuperResolution
from .sr_evaluate import center, score, compare
from .sr_qa import require
from .sr_sampling import Inventory
from .sr_sources import BASE
from .train import runtime, save

STEPS = 5000
BATCH = 32
MICRO = 16
SEED = 42
INTERVAL = 1000
RECIPE = dict(
    steps=STEPS,
    batch=BATCH,
    micro=MICRO,
    seed=SEED,
    lr=0.0002,
    end_lr=0.000001,
    ema_cap=0.999,
    optimizer="AdamW",
    weight_decay=0.01,
    clip=1.0,
    precision="bf16",
    loss="charbonnier+0.1*gradient+0.1*ssim",
    center=120,
)


def setup():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    require(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "requires CUDA BF16",
    )


def fixed_json(path, doc):
    if path.exists():
        require(dataset.read(path) == doc, "frozen record changed " + path.name)
    else:
        dataset.atomic(path, doc)


def trace_for(inv, count):
    keys = sorted(inv.buffers)
    refs = {k: i for i, k in enumerate(keys)}
    random = np.random.default_rng([SEED, 11])
    transforms = random.integers(0, 2, (count, 2), dtype=np.int32)
    trace = np.empty((count, 5), dtype="<i4")
    counts = Counter()
    shots = defaultdict(set)
    for i, (family, shot, key, j) in enumerate(inv.sample(SEED, count)):
        trace[i] = (refs[key], j, *transforms[i], shot)
        counts[family] += 1
        shots[family].add((key[1], shot))
    return trace, dict(
        columns=["shard", "index", "frame", "horizontal_flip", "shot"],
        keys=[list(k) for k in keys],
        counts=dict(counts),
        unique_shots={k: len(v) for k, v in shots.items()},
    )


def lock_inputs(root, inv, digest):
    trace, meta = trace_for(inv, STEPS * BATCH)
    path = root / "order.npy"
    if path.exists():
        require(
            np.array_equal(trace, np.load(path, allow_pickle=False)),
            "training order drift",
        )
    else:
        from .sr_data import commit

        commit(path, trace, len(trace))
    fixed_json(root / "order.json", meta)
    env = runtime(torch.device("cuda"))
    for module in (
        "sr_train",
        "sr_evaluate",
        "sr_sampling",
        "sr_qa",
        "sr_data",
        "dataset",
    ):
        env["code"][module] = dataset.filehash(Path(__file__).with_name(module + ".py"))
    config = dict(
        recipe=RECIPE,
        seal=digest,
        order=dataset.filehash(path),
        mapping=dataset.filehash(root / "order.json"),
        runtime=env,
    )
    fixed_json(root / "experiment.json", config)
    return config, trace.reshape(STEPS, BATCH, 5)


def split_pixels(pixels, flips):
    # Packed host buffer, one nonblocking transfer. Spatial transforms apply to both images.
    pixels = pixels.float() / 65535
    pieces = pixels.split([96 * 96 * 3, 192 * 192 * 3], dim=1)

    def reshape(raw, n):
        a = raw.reshape(-1, n, n, 3)
        if flips is not None:
            a = torch.where(flips[:, None, None, None], a.flip(2), a)
        return a.permute(0, 3, 1, 2)

    return reshape(pieces[0], 96), reshape(pieces[1], 192)


def assemble(arrays, indices, host):
    raw = host.numpy()
    for i in np.lexsort((indices[:, 1], indices[:, 0])):
        k, j, t = indices[i, :3]
        record = arrays[k][j]
        raw[i, : 96 * 96 * 3] = record["p540"][t].ravel()
        raw[i, 96 * 96 * 3 :] = record["hq"][t].ravel()
    return host


def batches(inv, trace, start, end):
    arrays = [inv.buffers[k] for k in sorted(inv.buffers)]
    flips = torch.as_tensor(trace[:, :, 3].copy(), device="cuda", dtype=torch.bool)
    slots = [
        torch.empty(BATCH, (192**2 + 96**2) * 3, dtype=torch.uint16, pin_memory=True)
        for _ in range(2)
    ]
    with ThreadPoolExecutor(1) as pool:

        def submit(i):
            return pool.submit(assemble, arrays, trace[i], slots[i % 2])

        pending = submit(start)
        for i in range(start, end):
            begin = time.perf_counter()
            # The caller synchronizes each step before recycling a page-locked slot.
            host = pending.result()
            wait = time.perf_counter() - begin
            if i + 1 < end:
                pending = submit(i + 1)
            yield i + 1, wait, split_pixels(host.cuda(non_blocking=True), flips[i])


def validation_data(inv):
    episodes = defaultdict(list)
    for r, _ in inv.validation():
        family, _, key, _ = r
        episodes[family, key[1]].append(r)
    require(
        len(episodes) == 8 and len({k[0] for k in episodes}) == 2, "validation split"
    )
    result = {}
    for key, rows in episodes.items():
        # Fixed, interleaved quick subset. All pairs participate at 5k.
        order = np.random.default_rng(SEED).permutation(len(rows))
        values = inv.read([rows[i] for i in order])

        def tensor(field):
            return (
                torch.from_numpy(np.stack([v[field] for v in values]))
                .cuda()
                .float()
                .permute(0, 1, 4, 2, 3)
                / 65535
            )

        result[key] = (tensor("p540"), tensor("hq"))
    return result


class Engine:
    def __init__(self, variant, steps=None):
        if steps is None:
            steps = STEPS
        torch.manual_seed(SEED)
        self.model = SuperResolution(variant).to(
            "cuda", memory_format=torch.channels_last
        )
        self.ema = deepcopy(self.model).eval().requires_grad_(False)
        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=RECIPE["lr"],
            weight_decay=RECIPE["weight_decay"],
            fused=True,
        )
        self.lr = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, steps, eta_min=RECIPE["end_lr"]
        )
        self.criterion = RestoreLoss(Weights())
        self.step = 0

    def state(self, config):
        return dict(
            step=self.step,
            config=config,
            ema=self.ema.state_dict(),
            model=self.model.state_dict(),
            optimizer=self.opt.state_dict(),
            scheduler=self.lr.state_dict(),
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),
        )

    def restore(self, saved, config):
        require(saved["config"] == config, "incompatible experiment")
        self.step = saved["step"]
        require(saved["scheduler"]["last_epoch"] == self.step, "schedule mismatch")
        self.model.load_state_dict(saved["model"])
        self.ema.load_state_dict(saved["ema"])
        self.opt.load_state_dict(saved["optimizer"])
        self.lr.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["cpu_rng"].cpu())
        torch.cuda.set_rng_state(saved["cuda_rng"].cpu())

    def update(self, x, y):
        require(len(x) == len(y) == BATCH, "incomplete step")
        self.opt.zero_grad(set_to_none=True)
        terms = []
        for i in range(0, BATCH, MICRO):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = self.model(x[i : i + MICRO])
            loss, parts = self.criterion(
                center(pred)[:, None], center(y[i : i + MICRO])[:, None]
            )
            (loss * (MICRO / BATCH)).backward()
            terms.append(
                torch.stack([loss.detach(), *(t.detach() for t in parts.values())])
            )
        grad = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 1.0, error_if_nonfinite=True
        )
        stats = torch.stack(terms).mean(0)
        if not torch.isfinite(stats).all():
            raise FloatingPointError("loss")
        cur_lr = self.opt.param_groups[0]["lr"]
        self.opt.step()
        self.lr.step()
        self.step += 1
        with torch.no_grad():
            decay = min(0.999, (1 + self.step) / (10 + self.step))
            torch._foreach_lerp_(
                list(self.ema.parameters()), list(self.model.parameters()), 1 - decay
            )
        return dict(
            lr=cur_lr,
            grad=float(grad),
            **dict(zip(["loss", *parts], stats.tolist(), strict=True)),
        )


def verify_fusion(engine):
    x = torch.linspace(0, 1, 3 * 96 * 96, device="cuda").reshape(1, 3, 96, 96)
    with torch.inference_mode():
        delta = (engine.ema(x) - engine.ema.deploy()(x)).abs().max().item()
    require(delta <= 1e-5, "fusion mismatch")
    return delta


def smoke(root):
    """Synthetic single-batch overfit with an exact interrupted-step comparison."""
    root.mkdir(parents=True, exist_ok=True)
    reports = {}
    g = torch.Generator(device="cuda").manual_seed(SEED)
    a = torch.rand((4, 3, 12, 12), generator=g, device="cuda")
    y = (
        F.interpolate(a, size=(192, 192), mode="nearest")
        .repeat(8, 1, 1, 1)
        .contiguous(memory_format=torch.channels_last)
    )
    x = F.avg_pool2d(y, 2)
    for v in SR_VARIANTS:
        config = dict(variant=v, purpose="synthetic-check")
        e = Engine(v, 100)
        metrics = []
        torch.cuda.reset_peak_memory_stats()
        for _ in range(20):
            metrics.append(e.update(x, y))
        path = root / (v + ".pt")
        save(path, e.state(config))
        expected = e.update(x, y)
        ref = Engine(v, 100)
        ref.restore(torch.load(path, map_location="cpu", weights_only=True), config)
        actual = ref.update(x, y)
        require(actual == expected, "loss changed after resume")
        for m, n in [(e.model, ref.model), (e.ema, ref.ema)]:
            require(
                all(
                    torch.equal(a, b)
                    for a, b in zip(m.parameters(), n.parameters(), strict=True)
                ),
                "different resumed weights",
            )
        start = time.perf_counter()
        for _ in range(79):
            metrics.append(ref.update(x, y))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        require(metrics[-1]["loss"] < metrics[0]["loss"], "overfit check")
        model = load_model(path)
        e2 = Engine(v, 100)
        e2.restore(torch.load(path, map_location="cpu", weights_only=True), config)
        require(shader(model) == shader(e2.ema.cpu()), "export mismatch")
        reports[v] = dict(
            first=metrics[0]["loss"],
            last=metrics[-1]["loss"],
            resume_exact=True,
            fusion=verify_fusion(ref),
            ms_per_step=elapsed * 1000 / 79,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        print(v, reports[v], flush=True)
    dataset.atomic(root / "results.json", reports)


def load_checked(path, config):
    manifest = dataset.read(path.with_suffix(".json"))
    require(dataset.filehash(path) == manifest["checkpoint"], "checkpoint hash")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    require(
        obj["config"] == config and obj["step"] == manifest["step"], "bad checkpoint"
    )
    require(manifest["step"] * BATCH == manifest["next_sample"], "bad sampler cursor")
    require(
        manifest["log"] == dataset.filehash(path.with_suffix(".metrics.json")),
        "training log hash",
    )
    return obj


def benchmark(events):
    elapsed = np.array([e["ms"] for e in events])
    return dict(
        ms=float(elapsed.mean()),
        median_ms=float(np.median(elapsed)),
        p95_ms=float(np.quantile(elapsed, 0.95)),
        peak_mib=max(e["peak_mib"] for e in events),
        data_wait_pct=100 * sum(e["wait_ms"] for e in events) / elapsed.sum(),
        last100_loss=float(np.mean([e["loss"] for e in events[-100:]])),
    )


def publish(folder, engine, config, validation):
    path = folder / f"ema-step-{engine.step:06}.pt"
    save(path, dict(step=engine.step, config=config, ema=engine.ema.state_dict()))
    deployed = load_model(path)
    code = shader(deployed)
    require(code == shader(deepcopy(engine.ema).cpu()), "EMA export drift")
    glsl = folder / (engine.model.variant + ".glsl")
    glsl.write_text(code)
    save(
        folder / "fp32-fused.pt",
        dict(variant=engine.model.variant, deployed=deployed.deploy().state_dict()),
    )
    full = score(deployed.deploy().cuda(), validation)
    result = dict(
        checkpoint=dataset.filehash(path),
        shader=dataset.filehash(glsl),
        fused=dataset.filehash(folder / "fp32-fused.pt"),
        metrics=full,
    )
    dataset.atomic(folder / "final.json", result)
    print(engine.model.variant, "final", full["macro"], flush=True)
    return full


def checkpoint(folder, engine, config, events, validation):
    step = engine.step
    path = folder / f"step-{step:06}.pt"
    quick = score(engine.ema.deploy(), validation, quick=True)
    fusion = verify_fusion(engine)
    summary = benchmark(events)
    require(
        len(events) == INTERVAL and all(math.isfinite(x) for x in summary.values()),
        "bad interval metrics",
    )
    require(
        all(torch.isfinite(p).all() for p in engine.model.parameters()),
        "nonfinite model",
    )
    dataset.atomic(path.with_suffix(".metrics.json"), events)
    save(path, engine.state(config))
    dataset.atomic(
        path.with_suffix(".json"),
        dict(
            step=step,
            next_sample=step * BATCH,
            checkpoint=dataset.filehash(path),
            log=dataset.filehash(path.with_suffix(".metrics.json")),
            quick=quick,
            summary=summary,
            fusion=fusion,
        ),
    )
    print(engine.model.variant, step, quick["macro"], summary, flush=True)


def run_variant(root, v, inv, config, trace, validation, limit):
    cfg = dict(config, variant=v)
    folder = root / v
    folder.mkdir(exist_ok=True)
    engine = Engine(v)
    for stop in range(INTERVAL, limit + 1, INTERVAL):
        path = folder / f"step-{stop:06}.pt"
        if path.with_suffix(".json").exists():
            engine.restore(load_checked(path, cfg), cfg)
            continue
        require(engine.step == stop - INTERVAL, "missing interval")
        events = []
        indices = trace[engine.step : stop]
        require(indices.shape == (INTERVAL, BATCH, 5), "wrong exposure count")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        last = time.perf_counter()
        for step, wait, (x, y) in batches(inv, trace, engine.step, stop):
            r = engine.update(x, y)
            torch.cuda.synchronize()
            end = time.perf_counter()
            require(
                step == engine.step and math.isfinite(r["loss"]), "bad training step"
            )
            events.append(
                dict(
                    step=step,
                    ms=(end - last) * 1000,
                    wait_ms=wait * 1000,
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                    **r,
                )
            )
            if step % 100 == 0:
                print(
                    v, step, round(r["loss"], 6), round(events[-1]["ms"], 2), flush=True
                )
            last = end
        checkpoint(folder, engine, cfg, events, validation)
        # Re-open the durable state; no random stream or sampler state lives only in RAM.
        engine = Engine(v)
        engine.restore(load_checked(path, cfg), cfg)
    if limit == STEPS:
        return publish(folder, engine, cfg, validation)


def run(root, digest, limit):
    setup()
    with dataset.lock(root):
        for k in SR_VARIANTS:
            smoke_result = dataset.read(root / "smoke" / "results.json")[k]
            require(
                smoke_result["resume_exact"]
                and smoke_result["fusion"] <= 1e-5
                and smoke_result["last"] < smoke_result["first"],
                "incomplete smoke",
            )
        inv = Inventory(BASE / "shards", "screen", digest)
        require(
            sum(len(a) for a in inv.tree["train"].values()) == 64,
            "wrong training split",
        )
        config, trace = lock_inputs(root, inv, digest)
        validation = validation_data(inv)
        results = {name: score(name, validation) for name in ("bilinear", "bicubic")}
        fixed_json(root / "interpolation.json", results)
        if limit == STEPS:
            require(
                dataset.read(root / "gate.json") == gate_report(root, config),
                "first 1k not approved",
            )
        for variant in SR_VARIANTS:
            results[variant] = run_variant(
                root, variant, inv, config, trace, validation, limit
            )
        if limit == INTERVAL:
            dataset.atomic(root / "gate.json", gate_report(root, config))
        else:
            report = compare(results)
            dataset.atomic(root / "comparison.json", report)
            print({k: v["macro"]["psnr"] for k, v in report.items()}, flush=True)


def gate_report(root, config):
    """The formal pilot is always restored from the exact same 5k schedule."""
    reports = {}
    for v in SR_VARIANTS:
        path = root / v / f"step-{INTERVAL:06}.pt"
        state = load_checked(path, dict(config, variant=v))
        meta = dataset.read(path.with_suffix(".json"))
        quick = meta["quick"]
        require(
            len(quick["episodes"]) == 8
            and len(quick["titles"]) == 2
            and meta["fusion"] <= 1e-5,
            "quick check failed",
        )
        require(
            state["step"] == INTERVAL and state["scheduler"]["T_max"] == STEPS,
            "wrong schedule",
        )
        reports[v] = dict(
            checkpoint=meta["checkpoint"], quick=quick["macro"], summary=meta["summary"]
        )
    return dict(config=dataset.digest(config), models=reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("smoke", "gate", "finish"))
    p.add_argument("--out", type=Path, default=Path("runs/p11"))
    p.add_argument("--digest")
    args = p.parse_args()
    if args.action == "smoke":
        setup()
        smoke(args.out / "smoke")
    elif args.digest:
        run(args.out, args.digest, INTERVAL if args.action == "gate" else STEPS)
    else:
        p.error("use the approved 72-episode seal digest")
