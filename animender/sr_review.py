"""Fixed 1080p development clips and no-reference 4K diagnostics. Never read blind clips."""

import argparse
from collections import defaultdict
from pathlib import Path
import os
import tempfile

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from . import dataset
from .decode import decode
from .export import load_model
from .model import SR_VARIANTS
from .sr_evaluate import luma
from .sr_native import select_three
from .sr_qa import require, selection_for
from .sr_sampling import evaluation_groups
from .sr_sources import BASE, catalog, index, thumb_path

LABELS = ["bilinear", "bicubic", *SR_VARIANTS]


def locations(frame):
    """Select candidate-free detail and lower text-band regions on a 1080p image."""
    grey = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32) / 65535
    edge = np.abs(grey - cv2.GaussianBlur(grey, (5, 5), 1.1))
    activity = cv2.boxFilter(np.minimum(edge, 0.1), -1, (192, 96))
    regions = {}
    for name, (x0, y0, x1, y1) in [
        ("line", (230, 165, 1690, 740)),
        ("lower", (460, 900, 1460, 1020)),
    ]:
        scores = activity[y0:y1:8, x0:x1:8]
        j, i = np.unravel_index(scores.argmax(), scores.shape)
        regions[name] = [int(x0 + i * 8 - 96), int(y0 + j * 8 - 48)]
    return regions


def store_clip(path, source, pts):
    if path.exists():
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        raw = np.lib.format.open_memmap(
            tmp, mode="w+", dtype="<u2", shape=(len(pts), 1080, 1920, 3)
        )
        for i in range(0, len(pts), 24):
            frames = decode(source, pts[i : i + 24])
            for j, frame in enumerate(frames):
                raw[i + j] = frame
            del frames
        raw.flush()
        del raw
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def prepare(root):
    root.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    rows = catalog()
    selection = selection_for(rows)
    book = selection["book"]
    groups = evaluation_groups(book, rows)
    weights = {uid: g["per_clip_weight"] for g in groups for uid in g["ids"]}
    original = {r["id"]: r for r in dataset.rows()}
    records = []
    legacy = Path("data/alignment")
    for c in book["clips"]:
        if c["kind"] != "development":
            continue
        uid = c["id"]
        row = original[uid]
        require(
            row["split"] == "val" and row["lq_paths"] == rows[uid][1080]["lq_paths"],
            "unexpected source",
        )
        z = index(row, legacy)
        times = z["lq_pts_us"]
        ii = np.flatnonzero(
            (times >= c["start_us"])
            & (times < c["start_us"] + c["duration_s"] * 1_000_000)
        )
        require(
            (z["status"][ii] == 1).all()
            and len(ii) == c["frames"]
            and (np.diff(times[ii]) > 0).all(),
            "development span",
        )
        with np.load(thumb_path(row["hq_path"], legacy)) as fp:
            samples = select_three(c, z, fp["frames"])
        chosen = np.searchsorted(ii, samples).tolist()
        require(
            len(chosen) == 3 and np.array_equal(ii[chosen], samples), "sample indices"
        )
        path = root / (uid + ".npy")
        store_clip(path, row["lq_paths"][0], times[ii])
        frames = np.load(path, mmap_mode="r", allow_pickle=False)
        boxes = locations(frames[chosen[1]])
        records.append(
            dict(
                id=uid,
                weight=weights[uid],
                pts=times[ii].tolist(),
                samples=chosen,
                boxes=boxes,
                baseline=c["baseline"],
                sha256=dataset.filehash(path),
            )
        )
        print(uid, len(ii), flush=True)
    require(
        len(records) == 24 and abs(sum(c["weight"] for c in records) - 1) < 1e-8,
        "development book",
    )
    doc = dict(
        selection=dataset.filehash(BASE / "selection.json"),
        groups=groups,
        clips=records,
    )
    path = root / "manifest.json"
    if path.exists():
        require(dataset.read(path) == doc, "changed validation input")
    else:
        dataset.atomic(path, doc)


def upper(x):
    return F.max_pool2d(x, 3, 1, 1)


def up(x):
    return F.interpolate(x, scale_factor=2, mode="nearest")


def stats(src, out, base, previous):
    """Diagnostics, not quality scores. No assumption of native 4K ground truth."""
    y = luma(src)
    q = luma(out)
    err = q - luma(base)
    low = -up(upper(-y))
    high = up(upper(y))
    excess = torch.maximum(low - q, q - high).clamp_min(0)
    small = F.avg_pool2d(out, 2)
    vals = [
        (small - src).abs().mean(),
        err.abs().mean(),
        excess.mean(),
        (excess > 4 / 255).float().mean(),
        err[..., 1728:, :].abs().mean(),
    ]
    if previous is not None:
        prior_input, prior_err = previous
        still = up(upper((src - prior_input).abs().amax(1, keepdim=True))) <= 2 / 255
        vals.extend([((err - prior_err).abs() * still).sum(), still.sum().float()])
    else:
        vals.extend([q.new_zeros(()), q.new_zeros(())])
    return torch.stack(vals), (src, err)


def contact(out, uid, method, frame, boxes):
    for name, (x, y) in boxes.items():
        patch = frame[0, :, 2 * y : 2 * y + 192, 2 * x : 2 * x + 384].permute(1, 2, 0)
        a = patch.mul(255).round().byte().cpu().numpy()[:, :, ::-1]
        require(
            a.shape == (192, 384, 3)
            and cv2.imwrite(str(out / f"{uid}-{name}-{method}.png"), a),
            "crop write",
        )


@torch.inference_mode()
def assess(root, *, reference=None, candidates=None, per_frame=False, step=5000):
    reference = root if reference is None else reference
    labels = LABELS if candidates is None else list(candidates)
    folders = {v: root / v for v in SR_VARIANTS} if candidates is None else candidates
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    book = dataset.read(reference / "native" / "manifest.json")
    require(
        book["selection"] == dataset.filehash(BASE / "selection.json"),
        "wrong development book",
    )
    valid = {
        c["id"]: c
        for c in dataset.read(BASE / "selection.json")["book"]["clips"]
        if c["kind"] == "development"
    }
    require(
        {c["id"] for c in book["clips"]} == set(valid) and len(book["clips"]) == 24,
        "wrong membership",
    )
    models = {}
    for v, folder in folders.items():
        path = folder / f"ema-step-{step:06}.pt"
        require(
            dataset.filehash(path) == dataset.read(folder / "final.json")["checkpoint"],
            "unapproved weights",
        )
        models[v] = (
            load_model(path).deploy().to("cuda", memory_format=torch.channels_last)
        )
    dest = root / "review"
    dest.mkdir(exist_ok=True)
    metrics = [
        "backprojection_mae",
        "bilinear_delta",
        "overshoot",
        "overshoot_fraction",
        "lower_delta",
        "static_delta",
    ]
    report = {}
    for c in book["clips"]:
        uid = c["id"]
        path = reference / "native" / (uid + ".npy")
        require(dataset.filehash(path) == c["sha256"], "bad development pixels")
        frames = np.load(path, mmap_mode="r", allow_pickle=False)
        require(
            len(frames) == valid[uid]["frames"]
            and c["pts"][0] == valid[uid]["start_us"],
            "unsafe span",
        )
        per_method = defaultdict(list)
        previous = {}
        for i, raw in enumerate(frames):
            src = (
                torch.from_numpy(np.array(raw)).cuda().float().permute(2, 0, 1)[None]
                / 65535
            )
            base = F.interpolate(
                src, scale_factor=2, mode="bilinear", align_corners=False
            )
            for v in labels:
                if v == "bilinear":
                    out = base
                elif v == "bicubic":
                    out = F.interpolate(
                        src, scale_factor=2, mode=v, align_corners=False
                    ).clamp(0, 1)
                else:
                    out = models[v](src).clamp(0, 1)
                a, previous[v] = stats(src, out, base, previous.get(v))
                per_method[v].append(a)
                if i == c["samples"][1]:
                    contact(dest, uid, v, out, c["boxes"])
        summary = {}
        timeline = {}
        for v, vals in per_method.items():
            a = torch.stack(vals).double().cpu().numpy()
            require(np.isfinite(a).all() and a[:, 6].sum() > 0, "invalid diagnostics")
            means = [*a[:, :5].mean(0), a[:, 5].sum() / a[:, 6].sum()]
            summary[v] = dict(zip(metrics, means, strict=True))
            if per_frame:
                timeline[v] = [
                    dict(
                        pts_us=pts,
                        overshoot_fraction=float(t[3]),
                        static_delta=float(t[5] / t[6]) if t[6] else None,
                    )
                    for pts, t in zip(c["pts"], a, strict=True)
                ]
        if per_frame:
            dataset.atomic(dest / (uid + ".frames.json"), timeline)
        report[uid] = summary
        dataset.atomic(dest / (uid + ".json"), summary)
        print(uid, len(frames), flush=True)
    means = {
        v: {
            k: sum(c["weight"] * report[c["id"]][v][k] for c in book["clips"])
            for k in metrics
        }
        for v in labels
    }
    dataset.atomic(
        dest / "diagnostics.json",
        dict(
            frames=sum(len(c["pts"]) for c in book["clips"]),
            manifest=dataset.filehash(reference / "native" / "manifest.json"),
            macro=means,
            clips=report,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "assess"))
    p.add_argument("--out", type=Path, default=Path("runs/p11"))
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.out / "native")
    else:
        assess(args.out)
