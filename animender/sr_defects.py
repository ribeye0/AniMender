"""P12.2 independent SR-B loss ablations. Reuse P11 primary samples and single-frame inference."""

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import dataset
from .export import load_model
from .sr_evaluate import center, luma, span, score
from .sr_first_resize import fingerprint
from .sr_qa import require
from .sr_sampling import Inventory
from .sr_sources import BASE
from .sr_train import (
    Engine,
    STEPS,
    BATCH,
    INTERVAL,
    RECIPE,
    batches,
    checkpoint,
    fixed_json,
    load_checked,
    publish,
    setup,
    trace_for,
    validation_data,
)

ROOT = Path("runs/p12.2")
REFERENCE = Path("runs/p11")
VARIANT = "sr-b"
ARMS = {
    "contour": dict(weight=0.5, primary="line_mae", diagnostic="overshoot_fraction"),
    "still": dict(weight=0.2, primary="static_delta", diagnostic="static_delta"),
}


def support(x, y):
    """HQ 3x3 contrast with local LR evidence. The center 60 LR pixels cover 120 HR."""
    low = luma(x[..., 17:79, 17:79])
    contrast = F.interpolate(span(low), scale_factor=2, mode="nearest")
    return (span(luma(y)) >= 12 / 255) & (contrast[..., 1:-1, 1:-1] >= 6 / 255)


def stable(x, x2, y, y2):
    """Inputs from QA-approved same-shot adjacent pairs only. Veto abrupt changes."""
    dy = (y - y2).abs().amax(1, keepdim=True)
    dx = (x - x2).abs().amax(1, keepdim=True)
    safe = (dy.mean((2, 3), keepdim=True) <= 8 / 255) & (
        dx.mean((2, 3), keepdim=True) <= 8 / 255
    )
    near = F.max_pool2d(dx[..., 17:79, 17:79], 3, 1)
    low = F.interpolate(near, scale_factor=2, mode="nearest")[..., 1:-1, 1:-1]
    return safe & (F.max_pool2d(dy, 3, 1) <= 2 / 255) & (low <= 8 / 255)


def penalty(arm, x, p, y, other=None):
    if arm == "contour":
        mask = support(x, y)
        error = ((p - y).square() + 1e-6).sqrt()
    else:
        require(arm == "still" and other is not None, "missing temporal pair")
        x2, p2, y2 = other
        mask = stable(x, x2, y, y2)
        error = ((p - p2) - (y - y2)).abs()
    value = error[..., 1:-1, 1:-1].mean(1, keepdim=True) * mask
    # No large gradient multiplier when very few reliable pixels remain.
    return value.mean(), mask.float().mean()


class DefectEngine(Engine):
    def __init__(self, arm):
        require(arm in ARMS, "unknown defect")
        super().__init__(VARIANT)
        self.arm = arm
        self.base = self.criterion
        self.criterion = self.objective

    def objective(self, pred, target):
        loss, parts = self.base(pred, target)
        sl = slice(self.cursor, self.cursor + len(pred))
        self.cursor = sl.stop
        other = None
        if self.arm == "still":
            x2, y2 = self.neighbor
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p2 = self.model(x2[sl])
            other = x2[sl], center(p2.float()), center(y2[sl])
        extra, area = penalty(
            self.arm, self.source[sl], pred[:, 0].float(), target[:, 0], other
        )
        parts.update(extra=extra, coverage=area)
        return loss + ARMS[self.arm]["weight"] * extra, parts

    def update(self, x, y, neighbor=None):
        require((self.arm == "still") == (neighbor is not None), "unexpected pair")
        self.source, self.neighbor, self.cursor = x, neighbor, 0
        try:
            row = super().update(x, y)
            require(self.cursor == BATCH, "microbatch offset")
            return row
        finally:
            self.source = self.neighbor = None


def opposite(trace):
    other = trace.copy()
    require(np.isin(other[:, :, 2], [0, 1]).all(), "frame index")
    other[:, :, 2] = 1 - other[:, :, 2]
    return other


def stream(arm, inv, trace, start, stop):
    primary = batches(inv, trace, start, stop)
    if arm == "contour":
        for i, w, (x, y) in primary:
            yield i, w, (x, y, None)
    else:
        adjacent = batches(inv, opposite(trace), start, stop)
        for (i, w, (x, y)), (j, t, neighbor) in zip(primary, adjacent, strict=True):
            require(i == j, "unmatched steps")
            yield i, w + t, (x, y, neighbor)


def checked(folder, config, step):
    path = folder / f"step-{step:06}.pt"
    state = load_checked(path, config)
    meta = dataset.read(path.with_suffix(".json"))
    log = dataset.read(path.with_suffix(".metrics.json"))
    require(
        state["step"] == step
        and state["scheduler"]["T_max"] == STEPS
        and meta["fusion"] <= 1e-5,
        "bad state",
    )
    require(
        len(meta["quick"]["episodes"]) == 8 and len(meta["quick"]["titles"]) == 2,
        "validation coverage",
    )
    require(
        len(log) == INTERVAL and sum(v["extra"] for v in log) > 0, "empty objective"
    )
    for i, row in enumerate(log, step - INTERVAL + 1):
        expected = (
            row["pixel"]
            + 0.1 * (row["edge"] + row["ssim"])
            + ARMS[config["arm"]]["weight"] * row["extra"]
        )
        require(
            row["step"] == i
            and all(math.isfinite(v) for v in row.values())
            and abs(row["loss"] - expected) < 1e-6
            and 0 <= row["coverage"] <= 1,
            "loss audit",
        )
    return state


def validate_gate(root, config):
    by_arm = {}
    for arm in ARMS:
        folder = root / arm / VARIANT
        checked(folder, dict(config, arm=arm, variant=VARIANT), INTERVAL)
        m = dataset.read(folder / "step-001000.json")
        require(m["summary"]["data_wait_pct"] <= 25, "investigate input latency")
        by_arm[arm] = dict(
            checkpoint=m["checkpoint"], summary=m["summary"], quick=m["quick"]["macro"]
        )
    return dict(models=by_arm, config=dataset.digest(config))


def train(root, config, arm, inv, trace, val, limit):
    folder = root / arm / VARIANT
    folder.mkdir(parents=True, exist_ok=True)
    cfg = dict(config, arm=arm, variant=VARIANT)
    engine = DefectEngine(arm)
    require(fingerprint(engine.model) == config["initial"], "initialization drift")
    for stop in range(INTERVAL, limit + 1, INTERVAL):
        if not (folder / f"step-{stop:06}.json").exists():
            events = []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for step, wait, args in stream(arm, inv, trace, engine.step, stop):
                stats = engine.update(*args)
                torch.cuda.synchronize()
                end = time.perf_counter()
                require(step == engine.step, "sample cursor")
                events.append(
                    dict(
                        step=step,
                        ms=1000 * (end - start),
                        wait_ms=1000 * wait,
                        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                        **stats,
                    )
                )
                if step % 100 == 0:
                    print(
                        arm,
                        step,
                        round(stats["loss"], 6),
                        round(stats["coverage"], 4),
                        flush=True,
                    )
                start = end
            checkpoint(folder, engine, cfg, events, val)
        engine = DefectEngine(arm)
        engine.restore(checked(folder, cfg, stop), cfg)
    if limit == STEPS:
        return publish(folder, engine, cfg, val)


def run(root, reference, limit):
    setup()
    prev = dataset.read(reference / "experiment.json")
    require(prev["recipe"] == RECIPE, "P11 settings")
    for k, h in prev["runtime"]["code"].items():
        require(
            dataset.filehash(Path(__file__).with_name(k + ".py")) == h,
            "changed P11 module " + k,
        )
    inv = Inventory(BASE / "shards", "screen", prev["seal"])
    require(sum(map(len, inv.tree["train"].values())) == 64, "screen split")
    plan, meta = trace_for(inv, STEPS * BATCH)
    order = reference / "order.npy"
    require(
        dataset.filehash(order) == prev["order"]
        and np.array_equal(np.load(order, allow_pickle=False), plan),
        "trace mismatch",
    )
    require(
        dataset.filehash(reference / "order.json") == prev["mapping"]
        and dataset.read(reference / "order.json") == meta,
        "mapping mismatch",
    )
    trace = plan.reshape(STEPS, BATCH, 5)
    val = validation_data(inv)
    baseline = dataset.read(reference / VARIANT / "final.json")
    pt = reference / VARIANT / "ema-step-005000.pt"
    require(dataset.filehash(pt) == baseline["checkpoint"], "P11 weights")
    require(
        score(load_model(pt).deploy().cuda(), val) == baseline["metrics"],
        "P11 scores changed",
    )
    cfg = dict(
        recipe=RECIPE,
        arms=ARMS,
        real_seal=prev["seal"],
        order=prev["order"],
        mapping=prev["mapping"],
        reference=dataset.filehash(reference / "experiment.json"),
        baseline=baseline["checkpoint"],
        source=dataset.filehash(Path(__file__)),
        initial=fingerprint(Engine(VARIANT).model),
        environment=dict(
            torch=str(torch.__version__),
            gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,
        ),
    )
    fixed_json(root / "experiment.json", cfg)
    if limit == STEPS:
        require(
            validate_gate(root, cfg) == dataset.read(root / "gate.json"),
            "unverified gate",
        )
    results = {"p11": baseline["metrics"]}
    for arm in ARMS:
        print(arm, limit, flush=True)
        results[arm] = train(root, cfg, arm, inv, trace, val, limit)
    if limit == INTERVAL:
        fixed_json(root / "gate.json", validate_gate(root, cfg))
    else:
        for v in results.values():
            require(
                {k: a["pairs"] for k, a in v["episodes"].items()}
                == {k: a["pairs"] for k, a in results["p11"]["episodes"].items()}
                and sum(a["pairs"] for a in v["titles"].values()) == 503,
                "validation mismatch",
            )
        fixed_json(root / "proxy.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("gate", "finish"))
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=REFERENCE)
    args = p.parse_args()
    with dataset.lock(args.out):
        run(args.out, args.reference, INTERVAL if args.action == "gate" else STEPS)
