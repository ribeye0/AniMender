"""Compare serial exact-PTS decoding and paired windows on identical frame requests."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np

from .color import probe
from .decode import decode, paired, windows
from .prepare import select


def serial(row, z, indices):
    for i in indices:
        lq = decode(row["lq_paths"][z["lq_part"][i]], z["lq_pts_us"][i : i + 2])
        hq = decode(row["hq_path"], z["hq_pts_us"][i : i + 2])
        yield i, lq, hq


def measure(iterator):
    elapsed = 0.0
    checksum = hashlib.sha256()
    start = time.perf_counter()
    for i, lq, hq in iterator:
        elapsed += time.perf_counter() - start
        checksum.update(int(i).to_bytes(8, "little"))
        for rgb in lq + hq:
            checksum.update(rgb)
        start = time.perf_counter()
    return elapsed + time.perf_counter() - start, checksum.hexdigest()


def benchmark(uid, count, burst, repeats, batch_size):
    with np.load(Path("data/alignment") / (uid + ".npz")) as data:
        z = dict(data)
    row = json.loads(z["metadata"].item())
    selected, _ = select(z, count, 42, uid, burst)
    for path in [*row["lq_paths"], row["hq_path"]]:
        probe(path)
    tests = {
        "serial": lambda: serial(row, z, selected),
        "batch": lambda: paired(row, z, selected, batch_size),
    }
    timings = {k: [] for k in tests}
    hashes = set()
    for repeat in range(repeats):
        for key in list(tests)[:: (-1) ** repeat]:
            elapsed, digest = measure(tests[key]())
            timings[key].append(round(elapsed, 4))
            hashes.add(digest)
    if len(hashes) != 1:
        raise ValueError("Decoded pixels differ between runs")
    ratio = statistics.median(timings["serial"]) / statistics.median(timings["batch"])
    return {
        "id": uid,
        "samples": count,
        "burst": burst,
        "batch_size": batch_size,
        "sha256": hashes.pop(),
        "serial_calls": 2 * count,
        "batch_calls": 2 * len(list(windows(z, selected, batch_size))),
        "seconds": timings,
        "median_speedup": round(ratio, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", default="majo_no_tabitabi_s01e01")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--burst", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("data/qa/benchmark.json"))
    args = parser.parse_args()
    result = benchmark(args.id, args.samples, args.burst, args.repeats, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
