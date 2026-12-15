"""Build a memory-mapped patch shard per episode from its temporal index."""

import argparse
import json
import tempfile
from pathlib import Path
from zlib import crc32

import cv2
import numpy as np

from animender.alignment.align import alignment_key

from . import cuts, dataset
from .decode import paired
from .spatial import Registration, matrix, translation

__all__ = ["RECORD", "SIDE", "build", "candidates", "select", "translation"]

SIDE = 144
RECORD = np.dtype(
    [
        ("lq_part", "i2"),
        ("lq_pts_us", "i8", 2),
        ("hq_pts_us", "i8", 2),
        ("status", "u1", 2),
        ("score", "f4", 2),
        ("xy", "i4", 2),
        ("hq_shift", "f4", 2),
        ("response", "f4"),
        ("hq_scale", "f4"),
        ("method", "U8"),
        ("safe_box", "i4", 4),
        ("residual", "f4", 2),
        ("cut_score", "f4", 2),
        ("cut", "u1"),
        ("rgb", "<u2", (2, 2, SIDE, SIDE, 3)),
    ]
)


def candidates(z):
    # Exclude cuts in the mapping, repeated target frames and A/B boundaries.
    # The corpus uses 24/30 fps. Near-coincident PTS at the end of some
    # streaming files must not become a temporal loss target.
    dh, dl = np.diff(z["hq_pts_us"]), np.diff(z["lq_pts_us"])
    return np.flatnonzero(
        (z["status"][:-1] > 0)
        & (z["status"][1:] > 0)
        & (np.diff(z["lq_part"]) == 0)
        & (np.diff(z["lq_frame"]) == 1)
        & (np.diff(z["hq_frame"]) == 1)
        & (dh >= 15000)
        & (dh < 65000)
        & (dl >= 15000)
        & (dl < 65000)
    )


def select(z, samples, seed, uid, burst=1, per_part=False):
    """Stratified random starts. Optional nearby pairs amortize the seek."""
    rng = np.random.default_rng([seed, crc32(uid.encode())])
    indices = candidates(z)
    sections = (
        [indices[z["lq_part"][indices] == p] for p in np.unique(z["lq_part"])]
        if per_part
        else [indices]
    )
    if samples < 1 or burst < 1 or any(len(section) < samples for section in sections):
        raise ValueError(f"Cannot select {samples} pairs per section for {uid}")
    groups = (samples + burst - 1) // burst
    selected = []
    buckets = (b for section in sections for b in np.array_split(section, groups))
    counts = [len(a) for a in np.array_split(np.arange(samples), groups)]
    for bucket, n in zip(buckets, counts * len(sections), strict=True):
        first = rng.integers(len(bucket) - n + 1)
        # Spread a burst over up to one second, with a random start.
        span = min(len(bucket) - first, max(n, 24))
        selected.extend(bucket[first + np.linspace(0, span - 1, n, dtype=int)])
    return np.asarray(selected), rng


def build(row, directory, samples, seed, batch_size=8, burst=1, per_part=False):
    uid = row["id"]
    with np.load(Path("data/alignment") / (uid + ".npz")) as data:
        z = dict(data)
    meta = json.loads(z["metadata"].item())
    if any(meta[k] != row[k] for k in ("id", "split", "lq_paths", "hq_path")) or meta[
        "key"
    ] not in {alignment_key(row, cuda) for cuda in (True, False)}:
        raise ValueError(f"Stale alignment for {uid}")
    selected, rng = select(z, samples, seed, uid, burst, per_part)
    samples = len(selected)
    registration = Registration()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (uid + ".npy")
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        records = np.lib.format.open_memmap(tmp, mode="w+", dtype=RECORD, shape=(samples,))
        for record, (index, lq, hq) in zip(
            records, paired(row, z, selected, batch_size), strict=True
        ):
            record["lq_part"] = z["lq_part"][index]
            for key in ("lq_pts_us", "hq_pts_us", "status", "score"):
                record[key] = z[key][index : index + 2]
            record["cut_score"] = cuts.score(lq), cuts.score(hq)
            record["cut"] = cuts.classify(*record["cut_score"])
            if record["cut"]:
                registration.history.clear()
            fit = registration.fit(lq, hq, record["lq_part"], record["lq_pts_us"][0])
            record["hq_shift"] = fit.params[:2]
            record["hq_scale"] = fit.params[2]
            record["response"], record["method"] = fit.response, fit.method
            record["residual"] = fit.before, fit.after
            record["safe_box"] = fit.box
            x, y = rng.integers(fit.box[:2], fit.box[2:] - SIDE + 1)
            record["xy"] = x, y
            transform = matrix(fit.params, (x, y))
            for i in range(2):
                record["rgb"][0, i] = lq[i][y : y + SIDE, x : x + SIDE]
                record["rgb"][1, i] = cv2.warpAffine(
                    hq[i], transform, (SIDE, SIDE), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
                )
        records.flush()
        del records
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    print(target, samples, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--id", action="append")
    group.add_argument("--split", choices=["train", "val", "test", "all"])
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("data/patches"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--burst", type=int, default=1)
    parser.add_argument("--per-part", action="store_true", help="Sample each LQ file separately")
    parser.add_argument("--retries", type=int, default=1)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    rows = dataset.rows()
    known = {r["id"]: r for r in rows}
    ids = args.id or [r["id"] for r in rows if args.split in (r["split"], "all")]
    if (
        args.retries < 0
        or args.seed < 0
        or args.samples < 1
        or set(ids) - known.keys()
        or args.burst < 1
        or not 1 <= args.batch_size <= 16
    ):
        parser.error("Check IDs, samples, burst and batch size (1 to 16)")
    config = dict(
        samples=args.samples,
        seed=args.seed,
        batch_size=args.batch_size,
        burst=args.burst,
        per_part=args.per_part,
    )
    dataset.build_all(
        [known[uid] for uid in dict.fromkeys(ids)], args.output, config, build, args.retries
    )
