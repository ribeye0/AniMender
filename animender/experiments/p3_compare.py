"""Verify paired runs, report fixed-step contrasts, and keep best checkpoints separate."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import dataset
from .p2 import TITLES, checkpoint
from .p3 import PRIMARY, ROOT, inputs, summarize
from ..qa import require

STEPS = (500, 1000, 1500, 2000)
METRICS = ("ssim", "edge_mae", "chroma_mae", "delta_mae", "shift_mae")
CONTRASTS = (
    ("control", "P2"),
    ("E4", "control"),
    ("E5", "control"),
    ("E6", "control"),
    ("C", "control"),
    ("T", "control"),
    ("E5", "E4"),
    ("E6", "E5"),
    ("CT", "C"),
    ("CT", "T"),
    ("CT", "control"),
    ("FT", "E4"),
    ("FT", "T"),
    ("FT", "control"),
)


def contrast(a, b):
    """Always use branch minus reference. Episodes are paired within each title."""
    result = {
        "macro_psnr": a["macro_psnr"] - b["macro_psnr"],
        "titles": [x - y for x, y in zip(a["scores"], b["scores"], strict=True)],
    }
    rows = [dataset.read(Path(e["path"]).with_suffix(".json"))["episodes"] for e in (a, b)]
    rng = np.random.default_rng(42)
    groups = [sorted(k for k in rows[0] if k.startswith(t + "_")) for t in TITLES]
    require(all(len(g) == 12 for g in groups), "expected 12 episodes per title")
    indices = rng.integers(12, size=(5000, 2, 12))
    for k in METRICS:
        values = np.array(
            [[rows[0][uid][k] - rows[1][uid][k] for uid in group] for group in groups]
        )
        sample = values[np.arange(2)[:, None], indices].mean(axis=(1, 2))
        result[k] = {
            "difference": a["overall"][k] - b["overall"][k],
            "titles": values.mean(axis=1).tolist(),
            "episode_wins": int(((values > 0) if k == "ssim" else (values < 0)).sum()),
            "episode_mean_ci95": np.percentile(sample, [2.5, 97.5]).tolist(),
        }
    return result


def collect(seed, models, source, root=ROOT):
    require(len(models) == len(set(models)) and "control" in models, "need one control")
    episodes = {r["id"] for r in dataset.rows() if r["split"] == "val"}
    pt = Path(source["path"])
    baseline = checkpoint(pt, dataset.read(pt.parent / "config.json"), 4000, episodes)
    require(baseline["sha256"] == source["init"], "wrong P2")
    runs = {"P2": {"benchmark": dict(baseline, variant="P2")}}
    common = None
    dest = root / f"seed-{seed}"
    rows = []
    for branch in models:
        folder = dest / branch
        config = dataset.read(folder / "config.json")
        summary = summarize(folder, source, branch, seed, 2000, config["micro"])
        comparable = {k: v for k, v in config.items() if k != "weights"}
        match = (summary["trace"], comparable)
        if common is None:
            common = match
        require(match == common, "unpaired draws or settings")
        pts = []
        for step, score in zip(STEPS, summary["validation"], strict=True):
            item = checkpoint(folder / f"ema-step-{step:06}.pt", config, step, episodes)
            require(
                item["macro_psnr"] == score and item["raw"] == baseline["raw"], "stale validation"
            )
            pts.append(dict(item, variant=branch))
            rows.append(
                {
                    "branch": branch,
                    "step": step,
                    "macro_psnr": score,
                    **dict(zip(TITLES, item["scores"])),
                    **item["overall"],
                    "sha256": item["sha256"],
                }
            )
        runs[branch] = {
            "weights": config["weights"],
            "summary": summary,
            "checkpoints": pts,
            "top": max(pts, key=lambda p: p["macro_psnr"]),
            "benchmark": pts[-1],
        }
    deltas = {
        a + "-" + b: contrast(runs[a]["benchmark"], runs[b]["benchmark"])
        for a, b in CONTRASTS
        if a in runs and b in runs
    }
    result = {
        "dataset": source["dataset"],
        "source": source,
        "config": common[1],
        "runs": runs,
        "contrasts": deltas,
    }
    with (dest / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    dataset.atomic(dest / "comparison.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("branches", nargs="*")
    args = parser.parse_args()
    with dataset.lock(ROOT):
        collect(args.seed, args.branches or PRIMARY, inputs())
