"""Train one V1 ablation on explicitly prepared episode shards."""

import argparse
import json
import math
import os
import platform
import subprocess
import tempfile
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import dataset
from .losses import RestoreLoss, Weights
from .model import VARIANTS, AniMender


class Patches:
    def __init__(self, folder, split):
        rows = json.loads(Path("data/manifests/pairs.json").read_text())["pairs"]
        self.shards = {}
        self.ids = {}
        seasons = {}
        for row in rows:
            path = folder / (row["id"] + ".npy")
            if row["split"] != split or not path.exists():
                continue
            shard = np.load(path, mmap_mode="r")
            self.shards[row["id"]] = shard
            self.ids[id(shard)] = row["id"]
            seasons.setdefault((row["series_id"], row["season"]), []).append(shard)
        if not self.shards:
            raise ValueError(f"No prepared {split} episodes in {folder}")
        self.seasons = list(seasons.values())
        sizes = [sum(len(s) for s in group) for group in self.seasons]
        self.weights = np.sqrt(sizes) / np.sqrt(sizes).sum()

    def sample(self, rng, frames, trace=None):
        group = self.seasons[rng.choice(len(self.seasons), p=self.weights)]
        shard = group[rng.integers(len(group))]
        index = int(rng.integers(len(shard)))
        record = shard[index]
        y, x = rng.integers(0, record["rgb"].shape[-2] - 128 + 1, size=2)
        patch = record["rgb"][:, :frames, y : y + 128, x : x + 128]
        flip = rng.random() < 0.5
        if trace is not None:
            trace.append([self.ids[id(shard)], index, int(x), int(y), flip, int(record["cut"])])
        if flip:
            patch = patch[:, :, :, ::-1]
        return patch


def to_device(patches, device):
    batch = torch.from_numpy(np.stack(patches)).to(device, dtype=torch.float32)
    return (batch.permute(1, 0, 2, 5, 3, 4) / 65535).unbind(0)


@torch.no_grad()
def validate(model, data, device):
    losses = []
    for shard in data.shards.values():
        x, y = to_device([r["rgb"][:, :1, 8:136, 8:136] for r in shard[:8]], device)
        pred = model(x[:, 0]).clamp(0, 1)
        losses.append([(x[:, 0] - y[:, 0]).square().mean(), (pred - y[:, 0]).square().mean()])
    mse = torch.stack([torch.stack(pair) for pair in losses]).mean(0)
    return (-10 * mse.clamp_min(1e-12).log10()).tolist()


def save(path, state):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(state, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def runtime(device):
    gpu = device.type == "cuda"
    return dict(
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name() if gpu else None,
        platform=platform.platform(),
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip()
        if gpu
        else None,
        code={
            n: dataset.filehash(Path(__file__).with_name(n + ".py"))
            for n in ["train", "model", "losses", "evaluate", "export"]
        },
    )


def train(args):
    from .evaluate import report, write

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = device.type == "cuda"
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    key = dataset.require_seal(args.patches, ["train", "val"], args.partial)
    seal = dataset.read(args.patches / "approved.json")
    if not args.smoke and seal["profile"] not in ("d1", "d2"):
        raise ValueError("formal training requires D1/D2 approval")
    train_data = Patches(args.patches, "train")
    val_data = Patches(args.patches, "val")
    weights = Weights(frequency=args.fdl, chroma=args.chroma, temporal=args.temporal)
    frames = args.frames or (2 if weights.temporal else 1)
    amp = gpu and torch.cuda.is_bf16_supported()
    checkpoint = args.output / "last.pt"
    events = args.output / "steps.jsonl"
    if not args.resume and (
        checkpoint.exists() or events.exists() or (args.output / "config.json").exists()
    ):
        raise FileExistsError("Choose a fresh run or use --resume")
    config = dict(
        variant=args.variant,
        seed=args.seed,
        batch=args.batch,
        micro=args.micro,
        lr=args.lr,
        steps=args.steps,
        weights=asdict(weights),
        dataset=key,
        frames=frames,
        runtime=runtime(device),
        bf16=amp,
        deterministic=args.deterministic,
        interval=args.interval,
        full_interval=args.full_interval,
        smoke=args.smoke,
        partial=args.partial,
        init=dataset.filehash(args.init_ema) if args.init_ema else None,
    )
    saved = None
    if args.resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config["init"] = saved["config"]["init"]
        if config != saved["config"]:
            raise ValueError("Run configuration or dataset changed")
    model = AniMender(args.variant).to(device)
    if args.init_ema:
        initial = torch.load(args.init_ema, map_location="cpu", weights_only=True)
        if initial["config"]["variant"] != args.variant:
            raise ValueError("EMA architecture mismatch")
        model.load_state_dict(initial["ema"])
    ema = deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=1e-6)
    criterion = RestoreLoss(weights).to(device)
    start, best = 0, -math.inf
    if saved:
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start, best = saved["step"], saved["best"]
        torch.set_rng_state(saved["cpu_rng"])
        if gpu:
            torch.cuda.set_rng_state(saved["cuda_rng"])
        if args.stop_at and args.stop_at <= start:
            raise ValueError("stop-at already reached")
        with events.open() as log:
            lines = [next(log) for _ in range(start)]
        if any(json.loads(line)["step"] != i for i, line in enumerate(lines, 1)):
            raise ValueError("step log mismatch")
        tmp = events.with_suffix(".tmp")
        tmp.write_text("".join(lines))
        tmp.replace(events)
    dataset.atomic(args.output / "config.json", config)

    def sync():
        if gpu:
            torch.cuda.synchronize()

    with events.open("a", buffering=1) as log:
        for step in range(start + 1, args.steps + 1):
            sync()
            if gpu:
                torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            rng = np.random.default_rng([args.seed, step])
            opt.zero_grad(set_to_none=True)
            metrics = {}
            trace = []
            wait = 0.0
            lr = opt.param_groups[0]["lr"]
            for _ in range(args.batch // args.micro):
                t = time.perf_counter()
                samples = [train_data.sample(rng, frames, trace) for _ in range(args.micro)]
                stacked = np.stack(samples)
                wait += time.perf_counter() - t
                x, y = (
                    torch.from_numpy(stacked)
                    .to(device, dtype=torch.float32)
                    .permute(1, 0, 2, 5, 3, 4)
                    / 65535
                ).unbind(0)
                mask = torch.tensor([s[-1] == 0 for s in trace[-args.micro :]], device=device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    pred = model(x.flatten(0, 1)).reshape_as(x)
                loss, terms = criterion(pred, y, mask)
                (loss * (args.micro / args.batch)).backward()
                for name, term in dict(terms, total=loss).items():
                    metrics[name] = metrics.get(name, 0.0) + term.detach() * (
                        args.micro / args.batch
                    )
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            with torch.no_grad():
                decay = min(0.999, (1 + step) / (10 + step))
                for avg, current in zip(ema.parameters(), model.parameters()):
                    avg.lerp_(current, 1 - decay)
            sync()
            elapsed = time.perf_counter() - begin
            event = dict(
                step=step,
                lr=lr,
                loss={n: v.item() for n, v in metrics.items()},
                grad_norm=grad.item(),
                seconds=elapsed,
                samples_per_s=args.batch / elapsed,
                data_wait_s=wait,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20 if gpu else 0,
                trace=trace,
            )
            checkpoint_due = step % args.interval == 0 or step == args.steps
            if checkpoint_due:
                raw, restored = validate(ema, val_data, device)
                event.update(quick_psnr=restored, lq_psnr=raw)
                state = dict(config=config, step=step, ema=ema.state_dict())
                if restored > best:
                    best = restored
                    save(args.output / "best.pt", state)
                if step % args.full_interval == 0 or step == args.steps:
                    tag = args.output / f"ema-step-{step:06}"
                    save(tag.with_suffix(".pt"), state)
                    result = report(ema.deploy().eval(), val_data, device)
                    result.update(
                        dataset=key,
                        step=step,
                        checkpoint=dataset.filehash(tag.with_suffix(".pt")),
                        split="val",
                    )
                    write(tag, result)
                    event["macro_psnr"] = result["macro_psnr"]
                print(step, event["loss"]["total"], restored, event.get("macro_psnr"), flush=True)
            log.write(json.dumps(event, allow_nan=False) + "\n")
            if checkpoint_due:
                os.fsync(log.fileno())
                save(
                    checkpoint,
                    dict(
                        state,
                        best=best,
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        scheduler=scheduler.state_dict(),
                        cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state() if gpu else None,
                    ),
                )
                if step == args.stop_at:
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="fast")
    parser.add_argument("--patches", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for name, default in [
        ("steps", 20000),
        ("interval", 500),
        ("full-interval", 0),
        ("batch", 32),
        ("micro", 2),
        ("seed", 42),
    ]:
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--lr", type=float, default=2e-4)
    for name in ("fdl", "chroma", "temporal"):
        parser.add_argument("--" + name, type=float, default=0.0)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true")
    group.add_argument("--init-ema", type=Path)
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--frames", type=int, choices=[1, 2])
    for flag in ["smoke", "partial", "deterministic"]:
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    args.full_interval = args.full_interval or args.interval
    if (
        min(args.batch, args.micro, args.steps, args.interval, args.full_interval) < 1
        or args.batch % args.micro
        or args.full_interval % args.interval
    ):
        parser.error(
            "positive sizes, batch divisible by micro and full-interval divisible by interval"
        )
    if args.stop_at is not None and not (
        0 < args.stop_at <= args.steps
        and (args.stop_at % args.interval == 0 or args.stop_at == args.steps)
    ):
        parser.error("stop-at must be a checkpoint")
    if (
        min(args.fdl, args.chroma, args.temporal, args.seed) < 0
        or args.lr <= 0
        or (args.temporal and args.frames == 1)
    ):
        parser.error("check weights, learning rate and temporal frame count")
    if args.partial and not args.smoke:
        parser.error("partial mode requires --smoke")
    with dataset.lock(args.patches, shared=True), dataset.lock(args.output):
        train(args)
