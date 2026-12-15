"""Measure the original P4 shader on every test frame and preserve actual player crops."""

import math
from pathlib import Path

import cv2
import numpy as np
import torch

from .. import dataset as d
from ..export import load_model
from .p4_native import measure
from .p4_video import capture, prepare
from .p5_lock import ROOT, SELECTION, TITLES, once, rows
from .p5_scenes import FROZEN, scenes
from .p5_score import scored
from ..qa import require

OUT = ROOT / "native"


def crops(folder, rendered, region, dest):
    x, y, k = region
    area = np.s_[:, y + 32 : y + 224, x + 32 : x + 352]
    a = np.load(folder / "input.npy", mmap_mode="r")[area].astype(np.float32) / 257
    b = rendered[area].astype(np.float32) / 257
    diff = b - a
    changes = np.mean(np.abs(diff), axis=(1, 2, 3))
    # Same-position steady areas only. Avoid interpreting motion as flicker.
    stable = np.abs(np.diff(a, axis=0)).max(axis=-1) <= 1
    delta = np.abs(np.diff(diff, axis=0)).mean(axis=-1)
    per_frame = np.sum(delta * stable, axis=(1, 2)) / np.maximum(1, stable.sum((1, 2)))
    peak = int(np.argmax(per_frame)) + 1
    refs = [k, int(np.argmax(changes)), peak - 1, peak]
    for j in set(refs):
        triptych = np.hstack([a[j], b[j], 128 + 8 * diff[j]])
        require(
            cv2.imwrite(
                str(dest / f"{j}.png"), np.rint(triptych[:, :, ::-1]).clip(0, 255).astype("uint8")
            ),
            "preview",
        )
    return dict(
        images=refs,
        mean_change=float(changes.mean()),
        peak_change=float(changes.max()),
        steady_pixels=int(stable.sum()),
        steady_delta=float(delta[stable].mean()) if stable.any() else None,
        peak_steady=float(per_frame.max()),
    )


def title_scores(entries):
    mapping = {r["id"]: r["series_id"] for r in rows()}
    out = {}
    for title in TITLES:
        subset = [r for r in entries if mapping[r["id"]] == title]
        require(len(subset) == 6 and all(r["frames"] == 240 for r in subset), "wrong coverage")
        out[title] = {
            k: -10 * math.log10(sum(r[k + "_mse"] for r in subset) / 6) for k in ("raw", "output")
        }
    return out


def run():
    scored()
    selected = d.read(SELECTION)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_model(Path(selected["checkpoint"])).cuda()
    fused = model.deploy()
    shader = Path(selected["shader"])
    records = []
    for i, c in enumerate(scenes(), 1):
        dest = OUT / str(i)
        cache = ROOT / "video" / str(i)
        path = dest / "check.json"
        key = d.digest([d.filehash(FROZEN), selected, c, d.filehash(Path(__file__))])
        if path.exists():
            rec = d.read(path)
            require(rec["key"] == key, "old result")
        else:
            info = prepare(c, cache)
            with capture(c, dest, shader) as (pixels, gpu):
                require(gpu == info["gpu"] == selected["gpu"], "GPU mismatch")
                rec = measure(model, fused, cache, info, pixels, c["region"])
                rec.update(
                    key=key,
                    gpu=gpu,
                    review=crops(cache, pixels, c["region"], dest),
                    reference=d.filehash(cache / "index.json"),
                    frames_hash=d.filehash(dest / "frames.json"),
                )
            del pixels
            once(path, rec)
        records.append(rec)
        print(i, rec["id"], rec["gain_db"], rec["ok"], flush=True)
    titles = title_scores(records)
    once(
        OUT / "results.json",
        dict(
            clips=records,
            titles=titles,
            ok=all(r["ok"] for r in records),
            shader=selected["shader_sha256"],
        ),
    )
    print(titles)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    with d.lock(OUT), d.lock(ROOT / "video"):
        run()
