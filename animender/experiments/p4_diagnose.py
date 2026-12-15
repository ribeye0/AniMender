"""Replay the weakest native scene. Keep diagnostics separate from candidate selection."""

import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .. import dataset
from ..evaluate import measures
from ..export import load_model
from .p2_scenes import REGIONS
from .p4_native import tensor
from .p4_video import CACHE, ROOT, capture, clips, prepare
from ..qa import require
from ..spatial import SAFE

DEST = ROOT / "weakest"


def breakdown(target, images):
    # Partition the safe area by the largest local HQ range across channels.
    contrast = (F.max_pool2d(target, 3, 1, 1) + F.max_pool2d(-target, 3, 1, 1)).amax(
        1, keepdim=True
    )
    masks = {
        "flat": contrast <= 2 / 255,
        "strong": contrast >= 0.04,
        "mid": (contrast > 2 / 255) & (contrast < 0.04),
    }
    row = {"area_" + k: m.float().mean().item() for k, m in masks.items()}
    for key, image in images.items():
        err = image - target
        row.update(
            {key + "_" + k: v.item() for k, v in measures(image[None], target[None]).items()}
        )
        # Each band's contribution to total MSE uses the same denominator.
        for k, m in masks.items():
            row[key + "_" + k] = (err.square() * m).mean().item()
        row[key + "_bias_mse"] = err.mean((2, 3)).square().mean().item()
    return row


@torch.inference_mode()
def diagnose():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    results = dataset.read(ROOT / "native/results.json")
    idx = min(range(12), key=lambda i: results["clips"][i]["gain_db"])
    row = results["clips"][idx]
    c = clips()[idx]
    folder = CACHE / str(idx + 1)
    info = prepare(c, folder)
    cand = results["candidate"]
    pt, shader = Path(cand["path"]), Path(cand["shader"])
    require(
        cand["sha256"] == dataset.filehash(pt)
        and cand["shader_sha256"] == dataset.filehash(shader),
        "candidate mismatch",
    )
    model = load_model(pt).cuda().deploy()
    raw, target = [np.load(folder / (k + ".npy"), mmap_mode="r") for k in ("input", "target")]
    reports = []
    px, py, ref = REGIONS[idx]
    with capture(c, DEST, shader) as (pixels, gpu):
        require(gpu == row["gpu"] and info["id"] == row["id"], "capture mismatch")
        for i, f in enumerate(info["fits"]):
            x, y, x1, y1 = f["box"]
            tx, ty = SAFE[:2]
            pair = slice(2 * i, 2 * i + 2)
            a = torch.cat([tensor(z) for z in raw[pair]])
            out = model(a).clamp(0, 1)
            play = torch.cat([tensor(z) for z in pixels[pair]])
            t = torch.cat([tensor(z) for z in target[pair, y - ty : y1 - ty, x - tx : x1 - tx]])
            imgs = {"raw": a, "fp32": out, "glsl": play}
            reports.append(breakdown(t, {k: v[..., y:y1, x:x1] for k, v in imgs.items()}))
            if ref // 2 == i:
                reference = tensor(
                    target[ref, py + 32 - ty : py + 224 - ty, px + 32 - tx : px + 352 - tx]
                )
                crops = [
                    v[ref % 2, :, py + 32 : py + 224, px + 32 : px + 352] for v in (a, out, play)
                ]
                require(
                    x <= px + 32 and y <= py + 32 and x1 >= px + 352 and y1 >= py + 224,
                    "crop outside safe region",
                )
                h = reference[0]
                top = torch.cat([*crops, h], 2)
                diffs = torch.cat([*(p - h for p in crops), crops[2] - crops[1]], 2)
                im = torch.cat([top, 0.5 + 8 * diffs], 1).permute(1, 2, 0)
                rgb = (im.clamp(0, 1).cpu().numpy() * 255).round().astype("uint8")
                require(
                    cv2.imwrite(str(DEST / "detail.png"), rgb[:, :, ::-1]),
                    "failed to write PNG",
                )
    totals = {k: float(np.mean([r[k] for r in reports])) for k in reports[0]}
    gain = 10 * math.log10(totals["raw_mse"] / totals["glsl_mse"])
    require(len(reports) == 120 and abs(gain - row["gain_db"]) < 1e-4, "replay mismatch")
    print(idx + 1, gain, totals)
    dataset.atomic(
        DEST / "results.json",
        dict(clip=idx + 1, key=row["key"], gain_db=gain, mean=totals, pairs=reports),
    )


if __name__ == "__main__":
    with dataset.lock(DEST):
        diagnose()
