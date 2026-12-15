"""Audit the exact D1 starts against LQ and HQ presentation times and fingerprints."""

import argparse
from pathlib import Path

import numpy as np

from animender.alignment.align import timeline
from animender.alignment.fingerprints import cache_key, sources

from . import d2_pairs, dataset
from .d1 import CONFIGS
from .decode import windows
from .prepare import candidates, select
from .qa import require
from .temporal_review import check_reviews


def histogram(clock, indices):
    duration = clock[-1] + np.median(np.diff(clock))
    return np.histogram(clock[indices], range=(0, duration), bins=10)[0].tolist()


def thumbs(source, positions):
    path, limit = source
    key = cache_key(path, limit, True)
    with np.load(Path("data/alignment/cache") / (key + ".npz")) as cache:
        return cache["frames"][positions].astype(np.int16)


def inspect(row, records=None, configs=CONFIGS, folder=None):
    uid = row["id"]
    cfg = configs[row["split"]]
    with np.load(Path("data/alignment") / (uid + ".npz")) as f:
        z = dict(f)
    starts = select(z, cfg["samples"], cfg["seed"], uid, cfg["burst"])[0]
    if folder is not None and cfg["samples"] == 256 and row["split"] == "train":
        starts = d2_pairs.effective(folder, uid, z, starts)
    pairs = starts[:, None] + [0, 1]
    require(np.all(np.diff(starts) > 0), uid + " repeated/unordered starts")
    part = z["lq_part"]
    lp = z["lq_pts_us"]
    hp = z["hq_pts_us"]
    chosen = part[starts]
    if records is not None:
        for field in ("lq_pts_us", "hq_pts_us", "status", "score"):
            require(np.array_equal(records[field], z[field][pairs]), uid + " mismatch in " + field)
        require(np.array_equal(records["lq_part"], chosen), uid + " part mismatch")
    hq, *parts = sources(row)
    left = np.empty((len(pairs), 2, 576), dtype=np.int16)
    right = thumbs(hq, z["hq_frame"][pairs])
    offsets = hp - lp
    sections = []
    anomalies = []
    for p, src in enumerate(parts):
        section = part == p
        sections.append((lp[section], None))
        group = chosen == p
        left[group] = thumbs(src, z["lq_frame"][pairs[group]])
        base = np.median(offsets[section & (z["status"] > 0)])
        odd = group & (np.abs(offsets[starts] - base) > 800000)
        anomalies.extend(np.flatnonzero(odd).tolist())
    clock = timeline(sections)
    same = (left[:, 0] == left[:, 1]).all(axis=1)
    held = np.abs(left[:, 0] - left[:, 1]).mean(axis=1) <= 1
    # Compare adjacent samples, even when their random crop positions differ.
    repeats = (left[:-1] == left[1:]).all(axis=(1, 2)) & (chosen[:-1] == chosen[1:])
    changes = np.abs((left[:, 1] - left[:, 0]) - (right[:, 1] - right[:, 0])).mean(axis=1)
    return {
        "id": uid,
        "split": row["split"],
        "samples": len(starts),
        "parts": np.bincount(chosen, minlength=len(parts)).tolist(),
        "windows": sum(1 for _ in windows(z, starts, cfg["batch_size"])),
        "inferred": int((z["status"][pairs] == 2).any(axis=1).sum()),
        "deciles": histogram(clock, starts),
        "available": histogram(clock, candidates(z)),
        "shared_lq_frames": int((np.diff(starts) == 1).sum()),
        "identical_frames": int(same.sum()),
        "near_static": int(held.sum()),
        "consecutive_repeats": int(repeats.sum()),
        "offset_outliers": anomalies,
        "change_mae": np.round(changes, 3).tolist(),
        "lq_us": lp[starts].tolist(),
    }


def summarize(episodes, configs=CONFIGS):
    result = {}
    for split, cfg in configs.items():
        group = [e for e in episodes if e["split"] == split]
        if not group:
            continue
        result[split] = dict(
            episodes=len(group),
            parts=sum(len(e["parts"]) for e in group),
            **{
                key: sum(e[key] for e in group)
                for key in (
                    "samples",
                    "inferred",
                    "windows",
                    "shared_lq_frames",
                    "identical_frames",
                    "near_static",
                    "consecutive_repeats",
                )
            },
            **{
                key: np.sum([e[key] for e in group], axis=0).tolist()
                for key in ("deciles", "available")
            },
            offset_outliers=sum(len(e["offset_outliers"]) for e in group),
        )
        require(
            result[split]["samples"]
            == cfg["samples"] * len(group)
            == sum(result[split]["deciles"]),
            "wrong total",
        )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("runs/p1/selection.json"))
    args = ap.parse_args()
    check_reviews()
    episodes = [inspect(r) for r in dataset.rows() if r["split"] in CONFIGS]
    result = summarize(episodes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset.atomic(args.output, {"summary": result, "episodes": episodes})
    print(result)
