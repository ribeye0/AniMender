"""Screen for long cross-split reuse on cached safe-area video thumbnails."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from animender.alignment.fingerprints import cache_key, sources

from . import dataset


def features(pts, gray):
    # Two samples/s. Index four coarse masks spanning six seconds.
    ix = np.searchsorted(pts, np.arange(pts[0], pts[-1], 500000))
    a = gray[ix].reshape(-1, 4, 4, 6, 6).mean(axis=(2, 4), dtype=np.float32).reshape(-1, 24)
    a -= a.mean(1, keepdims=True)
    std = a.std(1)
    a /= np.maximum(std, 1)[:, None]
    bits = np.packbits(a > 0, axis=1)
    return pts[ix], a, std, bits


def matches(streams):
    lookup = defaultdict(list)
    previous = {}
    flags = []
    # Insert held-out splits first and only query them for the training streams.
    for split, name, pts, a, std, bits in streams:
        if len(a) < 17:
            continue
        for k in range(3):
            masks = bits[:, k].astype("uint64") | (bits[:, (k + 1) % 3].astype("uint64") << 8)
            keys = sum(masks[d : d + len(a) - 16] << (d * 4) for d in (0, 4, 8, 12))
            for i in np.flatnonzero(
                np.minimum.reduce([std[d : d + len(keys)] for d in (0, 4, 8, 12)]) >= 7
            ):
                key = (k, int(keys[i]))
                for other, j in lookup.get(key, ()):
                    if other == name:
                        continue
                    oldsplit, op, oa = previous[other]
                    if oldsplit == split:
                        continue
                    corr = (a[i : i + 17] * oa[j : j + 17]).mean(axis=1)
                    if (corr > 0.97).sum() >= 15 and corr.mean() > 0.95:
                        flags.append([name, int(pts[i]), other, int(op[j]), float(corr.mean())])
                        break
                if split != "train":
                    lookup[key].append((name, i))
        if split != "train":
            previous[name] = (split, pts, a)
    return [list(v) for v in sorted(set(map(tuple, flags)))]


def streams(rows):
    for row in sorted(rows, key=lambda r: r["split"] == "train"):
        for index, (path, limit) in enumerate(sources(row)):
            p = Path("data/alignment/cache") / (cache_key(path, limit, True) + ".npz")
            with np.load(p) as f:
                yield (
                    row["split"],
                    row["id"] + (":hq" if not index else f":lq{index}"),
                    *features(f["pts"], f["frames"]),
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("runs/p0/overlap.json"))
    args = ap.parse_args()
    rows = dataset.rows()
    flags = matches(streams(rows))
    result = dict(
        sources=sum(1 + len(r["lq_paths"]) for r in rows),
        candidate_windows=len(flags),
        manifest=dataset.filehash(dataset.MANIFEST),
        flags=flags,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset.atomic(args.output, result)
    print(result["sources"], len(flags))
