"""Additional paired validation diagnostics. All masks use HQ and cut labels only."""

import argparse
from pathlib import Path

import torch

from .. import dataset
from ..export import load_model
from ..losses import chroma, gradients
from .p2_review import review
from .p3 import PATCHES, ROOT
from ..qa import require
from ..train import Patches, to_device


def sums(pred, target, valid):
    """Return additive numerator/denominator pairs, avoiding averages of empty masks."""
    x, y = pred.flatten(0, 1), target.flatten(0, 1)
    cb, cr = (chroma(x) - chroma(y)).unbind(1)

    def count(t):
        return t.new_tensor(t.numel(), dtype=torch.float64)

    def pair(t, weight):
        return torch.stack([t.sum(dtype=torch.float64), weight.sum(dtype=torch.float64)])

    stats = {"cb_bias": pair(cb, count(cb)), "cr_bias": pair(cr, count(cr))}
    # Compute one mean per patch and channel before taking the magnitude to avoid cancellation.
    patch_bias = torch.stack([cb, cr]).mean((-2, -1)).abs()
    stats["patch_bias"] = pair(patch_bias, count(patch_bias))
    for a, b in zip(gradients(pred), gradients(target), strict=True):
        flat = b.abs().amax(dim=2, keepdim=True) <= 1 / 255
        excess = (a.abs() - b.abs()).clamp_min(0).mean(dim=2, keepdim=True)
        stats["flat_excess"] = stats.get("flat_excess", 0) + pair(excess * flat, flat)
        edge = b.abs().amax(dim=2, keepdim=True) >= 0.04
        stats["strong_edge_ratio"] = stats.get("strong_edge_ratio", 0) + pair(
            a.abs() * edge, b.abs() * edge
        )
    # Only edges at pixels with visible same-shot change in the second frame.
    motion = target[:, 1] - target[:, 0]
    moving = (motion.abs().amax(1, keepdim=True) >= 0.03) & valid[:, None, None, None]
    error = pred[:, 1] - target[:, 1]
    stats["motion_mae"] = pair(error.abs().mean(1, keepdim=True) * moving, moving)
    stats["lag_projection"] = pair((-motion * error) * moving, motion.square() * moving)
    for dim in (-2, -1):
        a = pred[:, 1].diff(dim=dim).abs()
        b = target[:, 1].diff(dim=dim).abs()
        mask = (moving.narrow(dim, 0, a.size(dim)) | moving.narrow(dim, 1, a.size(dim))) & (
            b.amax(1, keepdim=True) >= 0.04
        )
        stats["moving_edge_ratio"] = stats.get("moving_edge_ratio", 0) + pair(a * mask, b * mask)
    return stats


def combine(items):
    result = {}
    for k in items[0]:
        num, den = torch.stack([d[k] for d in items]).sum(0).tolist()
        require(den > 0, "empty diagnostic mask")
        result[k] = num / den
    return result


@torch.inference_mode()
def diagnostics(model, patches, device):
    records = {}
    for uid, shard in patches.shards.items():
        blocks = []
        for start in range(0, len(shard), 4):
            batch = shard[start : start + 4]
            x, y = to_device([r["rgb"] for r in batch], device)
            inp = x[..., :136, :136]
            restored = model(inp.flatten(0, 1)).clamp(0, 1).reshape_as(inp)
            stable = torch.tensor(
                [int(r["cut"]) == 0 for r in batch], device=device, dtype=torch.bool
            )
            blocks.append(sums(restored[..., 20:116, 20:116], y[..., 20:116, 20:116], stable))
        records[uid] = {key: torch.stack([v[key] for v in blocks]).sum(0) for key in blocks[0]}
    return {
        "overall": combine(list(records.values())),
        "episodes": {uid: combine([row]) for uid, row in records.items()},
    }


def assess(folder, cache, patches=PATCHES, stage="P3"):
    comparison = folder / "comparison.json"
    rows = dataset.read(comparison)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output = {}
    with dataset.lock(patches, shared=True):
        require(dataset.require_seal(patches, ["train", "val"]) == rows["dataset"], "data changed")
        data = Patches(patches, "val")
        for name, info in rows["runs"].items():
            path = Path(info["benchmark"]["path"])
            sha = dataset.filehash(path)
            require(sha == info["benchmark"]["sha256"], "checkpoint changed")
            model = load_model(path).deploy().to(device)
            output[name] = {"sha256": sha, **diagnostics(model, data, device)}
            print(name, output[name]["overall"], flush=True)
    dest = folder / "review"
    review(cache, comparison, dest, [])
    page = dest / "index.html"
    page.write_text(page.read_text().replace("P2 固定場景", stage + " 固定場景"))
    scenes = dataset.read(dest / "review.json")
    for name, info in output.items():
        clips = scenes["runs"][name]["clips"]
        require(len(clips) == 12 and all(c["frames"] == 240 for c in clips), "incomplete scenes")
        info["overall"]["static_change"] = sum(
            c["mean_static_delta"] * c["static_pixels"] for c in clips
        ) / sum(c["static_pixels"] for c in clips)
        info["overall"]["max_phase"] = max(c["max_phase"] for c in clips)
    dataset.atomic(folder / "diagnostics.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with dataset.lock(ROOT):
        assess(ROOT / f"seed-{args.seed}", Path("runs/p2/clips"))
