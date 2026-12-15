"""Paired RGB measures on a common center, aggregated by episode and title."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch

from . import dataset
from .export import load_model
from .losses import chroma, gradients
from .train import Patches, to_device


def mae(x):
    return x.abs().flatten(1).mean(1)


def measures(a, b):
    from torch.nn.functional import avg_pool2d

    x, y = a.flatten(0, 1), b.flatten(0, 1)
    mx, my, xx, yy, xy = avg_pool2d(torch.cat((x, y, x * x, y * y, x * y), 1), 7, 1).chunk(5, 1)
    ssim = (2 * mx * my + 0.01**2) / (mx.square() + my.square() + 0.01**2)
    ssim *= (2 * (xy - mx * my) + 0.03**2) / (
        (xx - mx.square()).clamp_min(0) + (yy - my.square()).clamp_min(0) + 0.03**2
    )
    return dict(
        mse=(a - b).square().flatten(1).mean(1),
        ssim=ssim.reshape(len(a), -1).mean(1),
        chroma_mae=mae((chroma(x) - chroma(y)).reshape(len(a), -1)),
        edge_mae=sum(mae(i - j) for i, j in zip(gradients(a), gradients(b))) / 2,
        delta_mae=mae(a.diff(dim=1) - b.diff(dim=1)),
    )


def summary(items):
    if not items:
        return {"n": 0}
    result = dict(n=len(items), motion_n=sum(not v["cut"] for v in items))
    for k in items[0]:
        if k in ("direct", "cut", "series", "episode"):
            continue
        values = [r[k] for r in items if not (k.endswith("delta_mae") and r["cut"])]
        result[k] = float(np.mean(values)) if values else None
    for prefix in ("", "lq_"):
        result[prefix + "psnr"] = -10 * math.log10(max(result.pop(prefix + "mse"), 1e-12))
    result["gain_db"] = result["psnr"] - result["lq_psnr"]
    return result


def group(items, key):
    return {k: summary([r for r in items if r[key] == k]) for k in sorted({r[key] for r in items})}


@torch.no_grad()
def report(model, patches, device):
    titles = {r["id"]: r["series_id"] for r in dataset.rows()}
    items = []
    for uid, shard in patches.shards.items():
        for start in range(0, len(shard), 4):
            samples = shard[start : start + 4]
            x, y = to_device([r["rgb"] for r in samples], device)

            def restore(dy, dx):
                inp = x[..., dy : dy + 136, dx : dx + 136]
                out = model(inp.flatten(0, 1)).clamp(0, 1).reshape_as(inp)
                return out[..., 20 - dy : 116 - dy, 20 - dx : 116 - dx]

            target = y[..., 20:116, 20:116]
            base = x[..., 20:116, 20:116]
            output = restore(0, 0)
            metrics = measures(output, target)
            metrics.update({"lq_" + k: v for k, v in measures(base, target).items()})
            metrics["shift_mae"] = (
                sum(mae(output - restore(i, j)) for i, j in [(1, 0), (0, 1), (1, 1)]) / 3
            )
            values = torch.stack(list(metrics.values()), 1).cpu().tolist()
            for row, rec in zip(values, samples, strict=True):
                if not np.isfinite(row).all():
                    raise ValueError("nonfinite evaluation")
                items.append(
                    dict(
                        zip(metrics, row),
                        episode=uid,
                        series=titles[uid],
                        cut=int(rec["cut"]) if "cut" in rec.dtype.names else 0,
                        direct=bool((rec["status"] == 1).all()),
                    )
                )
    series = group(items, "series")
    return dict(
        overall=summary(items),
        series=series,
        episodes=group(items, "episode"),
        direct=summary([r for r in items if r["direct"]]),
        by_cut=group(items, "cut"),
        macro_psnr=float(np.mean([v["psnr"] for v in series.values()])),
    )


def evaluate(model, patches, device):
    return report(model, patches, device)["overall"]


def write(out, result):
    dataset.atomic(out.with_suffix(".json"), result)
    rows = []
    for key in ("overall", "direct", "series", "episodes", "by_cut"):
        for uid, v in ({key: result[key]} if key in ("overall", "direct") else result[key]).items():
            rows.append(dict(group=key, id=uid, **v))
    with out.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoints", nargs="+", type=Path)
    ap.add_argument("--patches", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--selection", type=Path, help="Locked JSON with checkpoint hashes for test")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with dataset.lock(args.patches, shared=True):
        if args.split == "test":
            if (
                args.partial
                or not args.selection
                or dataset.read(args.selection)["checkpoints"]
                != [dataset.filehash(p) for p in args.checkpoints]
            ):
                ap.error("test requires matching locked checkpoint hashes")
            if dataset.read(args.patches / "approved.json")["profile"] != "test":
                ap.error("test quota not approved")
        splits = (
            ["test"]
            if args.split == "test"
            else list(dataset.read(args.patches / "plan.json")["configs"])
        )
        if args.split == "val" and ("test" in splits or "val" not in splits):
            ap.error("unexpected split")
        key = dataset.require_seal(args.patches, splits, args.partial)
        data = Patches(args.patches, args.split)
        args.output.mkdir(parents=True, exist_ok=True)
        for i, path in enumerate(args.checkpoints):
            result = report(load_model(path).deploy().to(device), data, device)
            result.update(dataset=key, checkpoint=dataset.filehash(path), split=args.split)
            write(args.output / f"{i}-{path.stem}", result)
            print(path, result["macro_psnr"], result["overall"])
