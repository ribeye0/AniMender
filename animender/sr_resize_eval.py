"""P12.1 held-out resize kernels, unseen geometry and full 2160p procedural references."""

from collections import defaultdict
import argparse
import math
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from . import dataset
from .export import load_model
from .sr_qa import require
from .sr_evaluate import center, luma
from .sr_first_resize import ARMS, ROOT, REFERENCE, VARIANT
from .sr_production import NATIVE, HELD_FILTER, compress, scene, render


def get_models(root, reference):
    models = {}
    for arm, folder in [("p11", reference), *((arm, root / arm) for arm in ARMS)]:
        path = folder / VARIANT / "ema-step-005000.pt"
        require(
            dataset.filehash(path)
            == dataset.read(path.parent / "final.json")["checkpoint"],
            "weights",
        )
        models[arm] = (
            load_model(path).deploy().to("cuda", memory_format=torch.channels_last)
        )
    return models


def rgb(a):
    return (
        torch.from_numpy(np.ascontiguousarray(a)).cuda().float().permute(0, 3, 1, 2)
        / 255
    )


def predict(models, x):
    yield (
        "bicubic",
        F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False).clamp(
            0, 1
        ),
    )
    for k, m in models.items():
        yield k, m(x).clamp(0, 1)


def psnr(mse):
    return -10 * math.log10(max(1e-12, mse))


def held_patches(models):
    # Identical content, labels, text and compression across all four input grids.
    values = defaultdict(lambda: defaultdict(list))
    for start in range(0, 192, 16):
        specs = [scene(i, held=True) for i in range(start, start + 16)]
        for s in NATIVE:
            triplets = [render(dict(spec, side=s)) for spec in specs]
            target = center(rgb(np.stack([r[2] for r in triplets])))
            for key, j in [("direct", 0), (str(s * 1080 // 96), 1)]:
                if j == 0 and s != NATIVE[0]:
                    continue
                x = rgb(np.stack([r[j] for r in triplets]))
                for name, out in predict(models, x):
                    values[key][name].append(
                        float((center(out) - target).square().mean())
                    )
    return {
        k: {m: psnr(float(np.mean(a))) for m, a in v.items()} for k, v in values.items()
    }


def vector_canvas(h, phase):
    """Sample analytic curves at pixel centers with vertical box coverage.

    The 24 horizontal bands have separate centerlines, so mass and first
    moments track line width and position without skeletonization.
    """
    w = h * 16 // 9
    scale = 2160 / h
    x = (np.arange(w, dtype=np.float32) + 0.5) * scale
    y = (np.arange(h, dtype=np.float32) + 0.5) * scale
    arr = np.full((h, w), 224, np.float32)
    for j in range(24):
        a, b = round(j * 80 / scale), round((j + 1) * 80 / scale)
        freq = 110 + j * 29
        cy = (
            40
            + 80 * j
            + phase
            + 22 * np.sin(x * 2 * np.pi / freq + j * 0.72)
            + 5 * np.cos(x * 0.026 + j)
        )
        width = (1.4, 1.8, 2.2, 3.4, 4.2, 5.0)[j % 6]
        d = y[a:b, None] - cy[None]
        fraction = np.clip(
            (
                np.minimum(d + scale * 0.5, width * 0.5)
                - np.maximum(d - scale * 0.5, -width * 0.5)
            )
            / scale,
            0,
            1,
        )
        arr[a:b] -= fraction * 192
    arr[y >= 1920] = np.clip(48 + x / 30, 0, 255)
    return np.repeat(np.rint(arr).astype(np.uint8)[:, :, None], 3, axis=2)


def caption(a):
    # Post-scale text stays fixed while the drawing pans.
    h = a.shape[0]
    r = h // 1080
    for j in range(8):
        cv2.putText(
            a,
            f"V{j}  0.125 / 4K",
            ((48 + 228 * j) * r, 1024 * r),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.74 * r,
            (246, 246, 246),
            r,
            cv2.LINE_AA,
        )
    return a


def profiles(q):
    # Exclude external boundaries and 32 pixels on the left/right.
    band = q[:1920, 32:-32].reshape(24, 80, -1)
    ink = ((224 / 255 - band) / (192 / 255)).clamp(0, 1)
    coords = torch.arange(80, device=q.device)[:, None] + 0.5
    width = ink.sum(1)
    centroid = (coords * ink).sum(1) / width.clamp_min(1.0e-6)
    return width, centroid, ink.amax(1)


def metric(out, ref):
    w, c, peak = profiles(out)
    wt, ct, expected = profiles(ref)
    mask = expected >= 0.6
    values = [
        (out[32:-32, 32:-32] - ref[32:-32, 32:-32]).square().mean(),
        (w - wt).abs().mean(),
        (c - ct).abs().mean(),
        ((peak < 0.35) & mask).sum() / mask.sum(),
        (out[1990:2070] - ref[1990:2070]).abs().mean(),
    ]
    return torch.stack(values), c - ct


def canvases(root, models):
    records = {}
    path = root / "charts"
    path.mkdir(exist_ok=True)
    for height in [1080, 720, 810, 900]:
        totals = defaultdict(list)
        for phase in (0.0, 0.5, 1.0, 1.5):
            ref = caption(vector_canvas(2160, phase))
            low = vector_canvas(height, phase)
            if height != 1080:
                low = cv2.resize(low, (1920, 1080), interpolation=HELD_FILTER)
            src = compress(caption(low), 92)
            inp = rgb(src[None])
            target = luma(rgb(ref[None]))[0, 0]
            for name, out in predict(models, inp):
                q = luma(out)[0, 0]
                vals, offset = metric(q, target)
                totals[name].append((vals, offset))
                if phase == 0.5:
                    for label, arr in [(name, q), ("reference", target)]:
                        samples = torch.cat(
                            [arr[0:192, 800:1568], arr[1952:2080, 800:1568]]
                        )
                        require(
                            cv2.imwrite(
                                str(path / f"{height}-{label}.png"),
                                samples.mul(255).round().byte().cpu().numpy(),
                            ),
                            "chart",
                        )
        summary = {}
        for name, series in totals.items():
            values = torch.stack([a for a, _ in series]).mean(0)
            # Frame-to-frame change of the signed centroid error, removing the true translation.
            drift = torch.stack([a for _, a in series]).diff(dim=0).abs().mean()
            require(
                torch.isfinite(values).all() and torch.isfinite(drift),
                "nonfinite synthetic metrics",
            )
            summary[name] = dict(
                luma_psnr=psnr(float(values[0])),
                width_mae=float(values[1]),
                center_mae=float(values[2]),
                weak_fraction=float(values[3]),
                text_band_mae=float(values[4]),
                phase_mae=float(drift),
            )
        records[str(height)] = summary
        print(height, summary, flush=True)
    return records


@torch.inference_mode()
def run(root, reference):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cv2.setNumThreads(1)
    models = get_models(root, reference)
    result = dict(patches=held_patches(models), canvases=canvases(root, models))
    dataset.atomic(root / "synthetic.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=type(ROOT), default=ROOT)
    p.add_argument("--reference", type=type(REFERENCE), default=REFERENCE)
    a = p.parse_args()
    run(a.out, a.reference)
