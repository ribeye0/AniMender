"""Reconcile P2 training traces, published checkpoints, and fixed-D1 metrics."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .. import dataset
from ..model import VARIANTS
from ..qa import require

TITLES = ("aru_majo_ga_shinu_made", "katsute_mahou_shoujo")
PATCHES = Path("data/patches/v1-d1")
STEPS = range(1000, 5001, 1000)


def trace(path):
    h = hashlib.sha256()
    times, peaks, losses, quick = [], [], [], []
    with path.open() as events:
        for i, line in enumerate(events, 1):
            v = json.loads(line)
            require(i == v["step"] and len(v["trace"]) == 32, "invalid training step")
            require(
                ("quick_psnr" in v) == (i % 500 == 0) and ("macro_psnr" in v) == (i % 1000 == 0),
                "evaluation interval",
            )
            h.update(json.dumps(v["trace"], separators=(",", ":")).encode())
            times.append(v["seconds"])
            peaks.append(v["peak_mib"])
            losses.append(v["loss"]["total"])
            if i % 500 == 0:
                quick.append(
                    {k: v[k] for k in ("step", "quick_psnr", "lq_psnr", "macro_psnr") if k in v}
                )
    require(len(times) == 5000 and np.isfinite(losses).all(), "incomplete run or nonfinite loss")
    return {
        "draw_sha256": h.hexdigest(),
        "steps": len(times),
        "peak_mib": max(peaks),
        "step_ms": float(np.median(times[100:]) * 1000),
        "train_seconds": sum(times),
        "loss_first500": float(np.mean(losses[:500])),
        "loss_last500": float(np.mean(losses[-500:])),
        "quick": quick,
    }


def checkpoint(path, config, step, episodes):
    pt = torch.load(path, map_location="cpu", weights_only=True)
    require(pt["config"] == config and pt["step"] == step and "ema" in pt, "checkpoint mismatch")
    result = dataset.read(path.with_suffix(".json"))
    require(
        result["step"] == step
        and result["split"] == "val"
        and result["dataset"] == config["dataset"]
        and result["checkpoint"] == dataset.filehash(path),
        "invalid evaluation provenance",
    )
    overall = result["overall"]
    series = result["series"]
    require(
        set(result["episodes"]) == episodes
        and all(v["n"] == 32 for v in result["episodes"].values())
        and set(series) == set(TITLES)
        and all(v["n"] == 384 for v in series.values())
        and overall["n"] == 768
        and overall["motion_n"] == 759
        and result["direct"]["n"] == 765,
        "wrong validation coverage",
    )
    scores = [series[t]["psnr"] for t in TITLES]
    raw = [series[t]["lq_psnr"] for t in TITLES]
    require(math.isclose(sum(scores) / 2, result["macro_psnr"], abs_tol=1e-10), "wrong aggregation")
    return {
        "variant": config["variant"],
        "seed": config["seed"],
        "step": step,
        "path": str(path),
        "sha256": result["checkpoint"],
        "macro_psnr": sum(scores) / 2,
        "raw_macro": sum(raw) / 2,
        "gain_db": (sum(scores) - sum(raw)) / 2,
        "scores": scores,
        "gains": [a - b for a, b in zip(scores, raw)],
        "raw": raw,
        "overall": overall,
        "direct": result["direct"],
        "episode_wins": [
            sum(
                e["gain_db"] > 0 for uid, e in result["episodes"].items() if uid.startswith(t + "_")
            )
            for t in TITLES
        ],
    }


def pool(candidates, excluded=()):
    eligible = [v for v in candidates if min(v["gains"]) > 0 and v["sha256"] not in excluded]
    return max(eligible, key=lambda v: v["macro_psnr"], default=None)


def need_repeat(a, b):
    diff = [x - y for x, y in zip(a["scores"], b["scores"], strict=True)]
    return abs(a["macro_psnr"] - b["macro_psnr"]) < 0.05 or min(diff) < 0 < max(diff)


def collect(root, seed, variants):
    require(len(set(variants)) == len(variants), "duplicate variant")
    episodes = {r["id"] for r in dataset.rows() if r["split"] == "val"}
    with dataset.lock(PATCHES, shared=True):
        key = dataset.require_seal(PATCHES, ["train", "val"])
        require(dataset.read(PATCHES / "approved.json")["profile"] == "d1", "expected D1")
    common = None
    runs = {}
    baseline = None
    for variant in variants:
        folder = root / f"seed-{seed}" / variant
        config = dataset.read(folder / "config.json")
        expected = {
            "dataset": key,
            "seed": seed,
            "variant": variant,
            "steps": 5000,
            "interval": 500,
            "full_interval": 1000,
            "batch": 32,
            "frames": 1,
            "lr": 2e-4,
            "smoke": False,
            "partial": False,
            "init": None,
            "weights": {"edge": 0.1, "ssim": 0.1, "frequency": 0, "chroma": 0, "temporal": 0},
        }
        require(all(config[k] == v for k, v in expected.items()), "not a P2 run")
        summary = trace(folder / "steps.jsonl")
        setup = {k: v for k, v in config.items() if k != "variant"}
        if common is None:
            common = (setup, summary["draw_sha256"])
        require((setup, summary["draw_sha256"]) == common, "settings or draws differ")
        pts = [checkpoint(folder / f"ema-step-{s:06}.pt", config, s, episodes) for s in STEPS]
        for entry, event in zip(pts, summary["quick"][1::2], strict=True):
            if baseline is None:
                baseline = entry["raw"]
            require(
                entry["macro_psnr"] == event["macro_psnr"] and entry["raw"] == baseline,
                "score or raw input mismatch",
            )
        top = max(pts, key=lambda v: v["macro_psnr"])
        valid = pool(pts)
        # Bench the strongest raw result too if no checkpoint clears both titles.
        runs[variant] = dict(
            summary, checkpoints=pts, eligible=valid, top=top, benchmark=valid or top
        )
        print(
            variant,
            "best",
            top["step"],
            top["macro_psnr"],
            top["gains"],
            "eligible",
            valid and valid["step"],
        )
    result = {"dataset": key, "config": common[0], "runs": runs}
    output = root / f"seed-{seed}"
    dataset.atomic(output / "comparison.json", result)
    with (output / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "variant",
                "seed",
                "step",
                "macro_psnr",
                "gain_db",
                *TITLES,
                "delta_a",
                "delta_b",
                "ssim",
                "edge_mae",
                "chroma_mae",
                "delta_mae",
                "shift_mae",
                "direct_psnr",
                "sha256",
            ]
        )
        for run in runs.values():
            for e in run["checkpoints"]:
                writer.writerow(
                    [e[k] for k in ("variant", "seed", "step", "macro_psnr", "gain_db")]
                    + e["scores"]
                    + e["gains"]
                    + [
                        e["overall"][k]
                        for k in ("ssim", "edge_mae", "chroma_mae", "delta_mae", "shift_mae")
                    ]
                    + [e["direct"]["psnr"], e["sha256"]]
                )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/p2"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    collect(args.root, args.seed, args.models or VARIANTS)
