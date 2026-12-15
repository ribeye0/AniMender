"""Build an offline P4 report from the locked candidate and measured results."""

import csv
import json
from pathlib import Path

import numpy as np

from .. import dataset
from .p4_video import ROOT
from ..qa import require


def build():
    decision = dataset.read(ROOT / "decision.json")
    for path, expected in decision["reports"].items():
        require(dataset.filehash(ROOT / path) == expected, "stale P4 report")
    native = dataset.read(ROOT / "native/results.json")
    training = dataset.read(ROOT / "comparison.json")
    weakest = dataset.read(ROOT / "weakest/results.json")
    require(
        native["clips"][weakest["clip"] - 1]["key"] == weakest["key"],
        "wrong diagnostic",
    )
    rows = dataset.read(ROOT / "clock/results.json")["rows"]
    for row in rows:
        row["warm_dropped"], row["warm_decoder_dropped"] = row["warm_drops"]
    fields = [
        "mode",
        "shader",
        "round",
        "fps",
        "samples",
        "elapsed",
        "warmup",
        "warm_dropped",
        "warm_decoder_dropped",
        "p50_ms",
        "p95_ms",
        "dropped",
        "decoder_dropped",
        "ok",
    ]
    with (ROOT / "clock/results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        p = ROOT / "clock" / r["mode"] / r["shader"] / str(r["round"])
        times = np.load(p / "frame_ms.npy")
        require(
            len(times) == r["samples"] and np.percentile(times, 95) == r["p95_ms"],
            "changed timings",
        )
        r["curve"] = [round(float(np.percentile(x, 95)), 3) for x in np.array_split(times, 60)]
        r.pop("command")
    data = dict(
        decision=decision,
        native=native,
        training=training,
        rows=rows,
        weakest=weakest["clip"],
    )
    template = Path(__file__).with_suffix(".html").read_text()
    (ROOT / "index.html").write_text(
        template.replace("__DATA__", json.dumps(data, allow_nan=False).replace("<", "\\u003c"))
    )


if __name__ == "__main__":
    build()
