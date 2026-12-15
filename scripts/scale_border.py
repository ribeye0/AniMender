"""Attribute full-frame luma overshoot to the outer 32 pixels and the interior."""

import argparse
from pathlib import Path

import numpy as np
import torch

from animender import dataset
from animender.export import load_model
from animender.sr_evaluate import luma
from animender.sr_qa import require
from animender.sr_review import up, upper
from animender.sr_scale import VARIANT
from animender.sr_sources import BASE


def split(values, margin):
    inside = values[..., margin:-margin, margin:-margin]
    require(inside.numel() > 0 and margin > 0, "invalid border")
    total = values.sum()
    n = inside.sum()
    return torch.stack(
        [
            total / values.numel(),
            n / inside.numel(),
            (total - n) / (values.numel() - inside.numel()),
        ]
    )


@torch.inference_mode()
def review(root, reference):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dataset.read(root / "experiment.json")
    results = dataset.read(root / "review/diagnostics.json")
    path = reference / "native/manifest.json"
    book = dataset.read(path)
    selection = BASE / "selection.json"
    dev = {
        c["id"]
        for c in dataset.read(selection)["book"]["clips"]
        if c["kind"] == "development"
    }
    require(
        dataset.filehash(path) == results["manifest"]
        and dataset.filehash(selection) == book["selection"]
        and dev == {c["id"] for c in book["clips"]},
        "development data mismatch",
    )
    models = {}
    for k in cfg["arms"]:
        folder = root / k / VARIANT
        pt = folder / f"ema-step-{cfg['recipe']['steps']:06}.pt"
        require(
            dataset.filehash(pt) == dataset.read(folder / "final.json")["checkpoint"],
            "weights",
        )
        models[k] = (
            load_model(pt).deploy().to("cuda", memory_format=torch.channels_last)
        )
    records = {}
    for c in book["clips"]:
        uid = c["id"]
        file = path.parent / (uid + ".npy")
        require(dataset.filehash(file) == c["sha256"], "changed clip")
        rows = {k: [] for k in models}
        for frame in np.load(file, mmap_mode="r", allow_pickle=False):
            x = (
                torch.from_numpy(np.array(frame)).cuda().float().permute(2, 0, 1)[None]
                / 65535
            )
            y = luma(x)
            low, high = -up(upper(-y)), up(upper(y))
            for k, m in models.items():
                q = luma(m(x).clamp(0, 1))
                rows[k].append(split(torch.maximum(low - q, q - high) > 4 / 255, 32))
        records[uid] = {}
        for k, v in rows.items():
            stats = torch.stack(v).double().mean(0).tolist()
            require(
                abs(stats[0] - results["clips"][uid][k]["overshoot_fraction"]) < 1e-8,
                "full frame replay",
            )
            records[uid][k] = dict(
                zip(["whole", "inside", "border"], stats, strict=True)
            )
        print(uid, flush=True)
    macro = {
        k: {
            m: sum(c["weight"] * records[c["id"]][k][m] for c in book["clips"])
            for m in ["whole", "inside", "border"]
        }
        for k in models
    }
    dataset.atomic(root / "border.json", {"macro": macro, "clips": records})
    print(macro)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=Path("runs/p11"))
    args = p.parse_args()
    review(args.out, args.reference)
