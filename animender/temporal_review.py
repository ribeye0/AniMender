"""Quarantine confirmed timing mistakes, retaining the original indices for replay."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np

from animender.alignment.align import alignment_key, atomic_write

from . import dataset
from .qa import require

RULES = Path("data/manifests/temporal_reviews.json")


def affected(z, rule):
    a, b = rule["lq_interval_us"]
    lo, hi = rule["offset_us"]
    pts = z["lq_pts_us"]
    delta = z["hq_pts_us"] - pts
    return (
        (z["status"] > 0)
        & (z["lq_part"] == rule["part"])
        & (pts >= a)
        & (pts < b)
        & (delta >= lo)
        & (delta <= hi)
    )


def quarantine(z, info, rule):
    require(info["key"] == rule["key"], "review references another source or algorithm")
    mask = affected(z, rule)
    if "review" in info:
        require(
            info["review"] == rule and not mask.any(), "conflicting review, inspect original index"
        )
        return False
    require(int(mask.sum()) == rule["expected_frames"] > 0, "review no longer matches")
    z["status"][mask] = 0
    for key in ("hq_frame", "hq_pts_us"):
        z[key][mask] = -1
    for i, k in enumerate(("unresolved", "matched", "inferred")):
        info[k] = int((z["status"] == i).sum())
    info.update(coverage=round(float((z["status"] > 0).mean()), 5), review=rule)
    return True


def check_reviews(root=Path("data/alignment")):
    for uid, rule in dataset.read(RULES).items():
        with np.load(root / (uid + ".npz")) as f:
            info = json.loads(f["metadata"].item())
            require(
                info.get("review") == rule
                and info["key"] == rule["key"]
                and not affected(dict(f), rule).any(),
                uid + " missing or stale temporal review",
            )


def backup(path, folder):
    dst = folder / dataset.filehash(path) / path.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        atomic_write(dst, lambda f: f.write(path.read_bytes()))
    require(dataset.filehash(dst) == dataset.filehash(path), "backup mismatch")
    print("original", dst)


def apply(root, originals):
    rows = {r["id"]: r for r in dataset.rows() if r["split"] in ("train", "val")}
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = root / "progress.json"
        log = dataset.read(progress)
        require(
            not log["failed"] and not log.get("current") and log["completed"] == log["total"],
            "incomplete alignment",
        )
        for uid, rule in dataset.read(RULES).items():
            path = root / (uid + ".npz")
            with np.load(path) as f:
                z = dict(f)
            info = json.loads(z.pop("metadata").item())
            require(
                info["id"] == uid
                and info["key"] == alignment_key(rows[uid], True) == log["results"][uid]["key"],
                "stale alignment",
            )
            changed = quarantine(z, info, rule)
            if changed:
                backup(path, originals)
                atomic_write(
                    path,
                    lambda f, info=info, z=z: np.savez_compressed(
                        f, metadata=json.dumps(info, ensure_ascii=False), **z
                    ),
                )
            if log["results"][uid] != info:
                backup(progress, originals)
                log["results"][uid] = info
                dataset.atomic(progress, log)
            print(uid, "updated" if changed else "already applied", info["coverage"])
        check_reviews(root)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data/alignment"))
    ap.add_argument("--originals", type=Path, default=Path("data/qa/v1-d1/originals"))
    args = ap.parse_args()
    apply(args.root, args.originals)
