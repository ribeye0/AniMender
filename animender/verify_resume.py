"""Compare complete deterministic and resumed optimizer states and every training draw."""

import argparse
import json
from pathlib import Path

import torch

from . import dataset


def equal(a, b, key):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0, msg=key)
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(key)
        for k in a:
            equal(a[k], b[k], key + "." + str(k))
    elif isinstance(a, (tuple, list)):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            equal(x, y, f"{key}.{i}")
    elif a != b:
        raise ValueError(key)


def compare(a, b):
    left, right = [torch.load(d / "last.pt", map_location="cpu", weights_only=True) for d in [a, b]]
    equal(left, right, "checkpoint")
    traces = [
        [json.loads(line) for line in (d / "steps.jsonl").read_text().splitlines()] for d in (a, b)
    ]
    if len(traces[0]) != left["step"] or left["step"] != left["config"]["steps"]:
        raise ValueError("incomplete")
    for i, (x, y) in enumerate(zip(*traces, strict=True), 1):
        for k in ["seconds", "data_wait_s", "peak_mib", "samples_per_s"]:
            x.pop(k)
            y.pop(k)
        if x["step"] != i:
            raise ValueError("duplicate step")
        equal(x, y, f"step {i}")
    return dict(
        steps=left["step"],
        samples=sum(len(s["trace"]) for s in traces[0]),
        identical=[
            "draws",
            "augmentations",
            "losses",
            "gradient_norms",
            "metrics",
            "model",
            "ema",
            "optimizer",
            "scheduler",
            "rng",
        ],
        macro_psnr=traces[0][-1]["macro_psnr"],
        dataset=left["config"]["dataset"],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    result = compare(args.a, args.b)
    dataset.atomic(args.output, result)
    print(result)
