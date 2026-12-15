"""Controlled SR-B scale study (P12.3) and two-seed confirmation (P12.4)."""

import argparse
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from . import dataset
from .export import load_model, shader
from .model import SuperResolution
from .sr_evaluate import center, score
from .sr_first_resize import fingerprint
from .sr_qa import require
from .sr_sampling import Inventory
from .sr_scale_data import AUX, plan, stream, validation
from .sr_sources import BASE
from .sr_train import (
    BATCH,
    INTERVAL,
    MICRO,
    RECIPE,
    Engine,
    checkpoint,
    fixed_json,
    load_checked,
    publish,
    setup,
)
from .train import runtime, save

VARIANT = "sr-b"
ARMS = ("small", "expanded", "aux")
SCREEN = 10000
CONFIRM = 40000
COEFF = 0.1


def lowpass(image):
    """Half-pixel centered separable [1,3,3,1]/8 at stride 2. Score the interior only."""
    t = image.new_tensor([1, 3, 3, 1]) / 8
    kernel = (t[:, None] * t[None, :]).expand(3, 1, 4, 4).contiguous()
    return F.conv2d(image, kernel, stride=2, padding=1, groups=3)


def auxiliary(pred, ref):
    require(
        pred.shape[-2:] == (384, 384) and ref.shape[-2:] == (192, 192),
        "auxiliary scale",
    )
    residual = center(lowpass(pred.float())) - center(ref.float())
    return (residual.square() + 1e-6).sqrt().mean()


class ScaleEngine(Engine):
    def __init__(self, steps, seed, variant=VARIANT):
        super().__init__(variant, steps)
        # The frozen P11 constructor always uses 42. Reinitialize both copies for seed 43.
        if seed != 42:
            torch.manual_seed(seed)
            initial = SuperResolution(variant).state_dict()
            self.model.load_state_dict(initial)
            self.ema.load_state_dict(initial)

    def update(self, x, y, help_pair=None):
        if help_pair is None:
            return super().update(x, y)
        require(len(x) == len(y) == BATCH, "primary batch")
        a, b = help_pair
        require(len(a) == len(b) == AUX, "auxiliary batch")
        self.opt.zero_grad(set_to_none=True)
        stats = []
        for i in range(0, BATCH, MICRO):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = self.model(x[i : i + MICRO])
            loss, parts = self.criterion(
                center(pred)[:, None], center(y[i : i + MICRO])[:, None]
            )
            (loss * (MICRO / BATCH)).backward()
            stats.append(
                torch.stack([loss.detach(), *(t.detach() for t in parts.values())])
            )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            high = self.model(a)
        extra = auxiliary(high, b)
        (COEFF * extra).backward()
        grad = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 1.0, error_if_nonfinite=True
        )
        terms = torch.stack(stats).mean(0)
        require(
            torch.isfinite(terms).all() and torch.isfinite(extra), "nonfinite objective"
        )
        lr = self.opt.param_groups[0]["lr"]
        self.opt.step()
        self.lr.step()
        self.step += 1
        with torch.no_grad():
            decay = min(0.999, (1 + self.step) / (10 + self.step))
            torch._foreach_lerp_(
                list(self.ema.parameters()), list(self.model.parameters()), 1 - decay
            )
        return dict(
            lr=lr,
            grad=float(grad),
            loss=float(terms[0] + COEFF * extra.detach()),
            aux=float(extra.detach()),
            **dict(zip(parts, terms[1:].tolist(), strict=True)),
        )


def checked(folder, cfg, step):
    path = folder / f"step-{step:06}.pt"
    state = load_checked(path, cfg)
    info = dataset.read(path.with_suffix(".json"))
    events = dataset.read(path.with_suffix(".metrics.json"))
    steps = cfg["recipe"]["steps"]
    require(
        state["step"] == step
        and state["scheduler"]["T_max"] == steps
        and state["scheduler"]["last_epoch"] == step
        and info["fusion"] <= 1e-5
        and len(info["quick"]["episodes"]) == 24,
        "invalid checkpoint",
    )
    require(len(events) == INTERVAL, "incomplete log")
    for i, r in enumerate(events, step - INTERVAL + 1):
        lr = 1e-6 + (2e-4 - 1e-6) * 0.5 * (1 + math.cos(math.pi * (i - 1) / steps))
        total = r["pixel"] + 0.1 * (r["edge"] + r["ssim"]) + COEFF * r.get("aux", 0)
        require(
            i == r["step"]
            and all(math.isfinite(v) for v in r.values())
            and ("aux" in r) == (cfg["arm"] == "aux")
            and abs(total - r["loss"]) < 1e-6
            and abs(lr - r["lr"]) < 1e-13,
            "invalid training event",
        )
    return state


def full_check(folder, engine, cfg, val):
    step = engine.step
    path = folder / f"ema-step-{step:06}.pt"
    record = folder / (
        "final.json" if step == cfg["recipe"]["steps"] else f"full-{step:06}.json"
    )
    if not record.exists():
        if record.name == "final.json":
            publish(folder, engine, cfg, val)
        else:
            save(path, {"step": step, "config": cfg, "ema": engine.ema.state_dict()})
            fixed_json(
                record,
                {
                    "checkpoint": dataset.filehash(path),
                    "metrics": score(load_model(path).deploy().cuda(), val),
                },
            )
    doc = dataset.read(record)
    require(
        dataset.filehash(path) == doc["checkpoint"]
        and len(doc["metrics"]["episodes"]) == 24,
        "incomplete full evaluation",
    )
    model = load_model(path)
    require(fingerprint(model) == fingerprint(engine.ema), "EMA changed")
    if record.name == "final.json":
        glsl = folder / (cfg["variant"] + ".glsl")
        require(
            dataset.filehash(glsl) == doc["shader"]
            and glsl.read_text() == shader(model)
            and dataset.filehash(folder / "fp32-fused.pt") == doc["fused"],
            "export drift",
        )
    return doc["metrics"]


def train(root, arm, inv, aux, val, traces, config, start, stop, depth):
    variant = config.get("variant", VARIANT)
    cfg = dict(config, variant=variant, arm=arm)
    steps, seed = cfg["recipe"]["steps"], cfg["recipe"]["seed"]
    folder = root / arm / variant
    folder.mkdir(parents=True, exist_ok=True)
    trace = traces["small" if arm == "small" else "expanded"]
    neighbor = traces["aux"] if arm == "aux" else None
    engine = ScaleEngine(steps, seed, variant)
    require(fingerprint(engine.model) == config["initial"], "initialization mismatch")
    if start:
        engine.restore(checked(folder, cfg, start), cfg)
    result = None
    for end in range(start + INTERVAL, stop + 1, INTERVAL):
        if not (folder / f"step-{end:06}.json").exists():
            events = []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            last = time.perf_counter()
            for step, wait, batch in stream(
                inv, aux, trace, neighbor, engine.step, end, depth
            ):
                row = engine.update(*batch)
                torch.cuda.synchronize()
                now = time.perf_counter()
                require(step == engine.step, "sampler drift")
                events.append(
                    dict(
                        step=step,
                        ms=(now - last) * 1000,
                        wait_ms=wait * 1000,
                        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                        **row,
                    )
                )
                if step % 100 == 0:
                    print(arm, step, round(row["loss"], 6), flush=True)
                last = now
            checkpoint(folder, engine, cfg, events, val)
        engine = ScaleEngine(steps, seed, variant)
        engine.restore(checked(folder, cfg, end), cfg)
        if end % 5000 == 0:
            result = full_check(folder, engine, cfg, val)
    return result


def gate(root, config):
    variant = config.get("variant", VARIANT)
    info = {}
    for arm in config["arms"]:
        folder = root / arm / variant
        checked(folder, dict(config, arm=arm, variant=variant), INTERVAL)
        m = dataset.read(folder / "step-001000.json")
        info[arm] = {
            "checkpoint": m["checkpoint"],
            "quick": m["quick"]["macro"],
            "summary": m["summary"],
        }
    return {"models": info, "config": dataset.digest(config)}


def check_budget(candidate, control):
    """P15 only varies the SR head. Lock all sampling and optimizer settings."""
    require(candidate["arms"] == ["small"] and "small" in control["arms"], "pool")
    require(control["recipe"] == dict(RECIPE, steps=CONFIRM, seed=42), "budget")
    for key in ("recipe", "seals", "orders", "reference", "auxiliary"):
        require(candidate[key] == control[key], "different " + key)
    require(candidate["runtime"]["code"] == control["runtime"]["code"], "code drift")
    for key in ("sr_scale_data", "sr_first_resize"):
        require(candidate["source"][key] == control["source"][key], "changed " + key)


def experiment(
    root, reference, seals, steps, seed, arms, depth, only_gate=False, *, quality=None
):
    variant = "sr-a" if quality is not None else VARIANT
    setup()
    control = dataset.read(reference / "experiment.json")
    require(control["recipe"] == RECIPE, "P11 baseline")
    for name, h in control["runtime"]["code"].items():
        require(
            dataset.filehash(Path(__file__).with_name(name + ".py")) == h,
            "changed P11 source " + name,
        )
    inv, aux = [
        Inventory(BASE / "shards", stage, seals[stage]) for stage in ("full", "multi")
    ]
    for source, n in [(inv, 202), (aux, 201)]:
        require(
            sum(map(len, source.tree["train"].values())) == n
            and sum(map(len, source.tree["val"].values())) == 24,
            "changed population",
        )
    traces, orders = plan(root, inv, aux, steps, seed)
    val = validation(inv)
    cfg = {
        "recipe": dict(RECIPE, steps=steps, seed=seed),
        "arms": list(arms),
        "seals": seals,
        "orders": orders,
        "reference": dataset.filehash(reference / "experiment.json"),
        "runtime": runtime(torch.device("cuda")),
        "source": {
            k: dataset.filehash(Path(__file__).with_name(k + ".py"))
            for k in ("sr_scale", "sr_scale_data", "sr_first_resize")
        },
        "initial": fingerprint(ScaleEngine(steps, seed, variant).model),
        "auxiliary": {
            "samples": AUX,
            "weight": COEFF,
            "filter": [1, 3, 3, 1],
            "stride": 2,
        },
        "selection": "RGB PSNR in each title and development 4K review",
    }
    if quality is not None:
        check_budget(cfg, dataset.read(quality / "experiment.json"))
        cfg["variant"] = variant
        cfg["quality_control"] = dataset.filehash(quality / "experiment.json")
    fixed_json(root / "experiment.json", cfg)
    baseline = reference / variant / "ema-step-005000.pt"
    require(
        dataset.filehash(baseline)
        == dataset.read(baseline.parent / "final.json")["checkpoint"],
        "P11 weights",
    )
    controls = {
        "bicubic": score("bicubic", val),
        "p11": score(load_model(baseline).deploy().cuda(), val),
    }
    fixed_json(root / "controls.json", controls)
    for arm in arms:
        train(root, arm, inv, aux, val, traces, cfg, 0, INTERVAL, depth)
    check = gate(root, cfg)
    fixed_json(root / "gate.json", check)
    if only_gate:
        return
    if max(m["summary"]["data_wait_pct"] for m in check["models"].values()) > 25:
        require(depth >= 12, "increase read-ahead depth and resume")
    for arm in arms:
        controls[arm] = train(
            root, arm, inv, aux, val, traces, cfg, INTERVAL, steps, depth
        )
    for value in controls.values():
        require(
            {k: v["pairs"] for k, v in value["episodes"].items()}
            == {k: v["pairs"] for k, v in controls["p11"]["episodes"].items()},
            "different evaluation data",
        )
    fixed_json(root / "proxy.json", controls)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, default=Path("runs/p11"))
    p.add_argument("--full", required=True)
    p.add_argument("--multi", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=(42, 43), default=42)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--gate-only", action="store_true")
    p.add_argument("--confirm", nargs=2, choices=ARMS, metavar=("CONTROL", "CANDIDATE"))
    p.add_argument("--match-quality", type=Path, help="P15 control directory (P12.4 seed42)")
    args = p.parse_args()
    if args.match_quality:
        require(not args.confirm and args.seed == 42, "P15 fixed control")
        require(args.out.resolve() != args.match_quality.resolve(), "separate output")
    if args.confirm:
        require(
            tuple(args.confirm) in [("small", "expanded"), ("expanded", "aux")],
            "compare one change only",
        )
    else:
        require(args.seed == 42, "screen seed")
    with dataset.lock(args.out):
        experiment(
            args.out,
            args.reference,
            {"full": args.full, "multi": args.multi},
            CONFIRM if args.confirm or args.match_quality else SCREEN,
            args.seed,
            ("small",) if args.match_quality else args.confirm or ARMS,
            args.depth,
            args.gate_only,
            quality=args.match_quality,
        )


if __name__ == "__main__":
    main()
