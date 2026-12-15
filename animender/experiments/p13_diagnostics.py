"""Non-voting P13 diagnostics on locked input frames. Never infer a native 4K target."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .. import dataset as d
from ..decode import decode
from ..export import load_model
from ..sr_guard import Guard
from ..sr_native import classify, estimate, luma, select_three
from ..sr_qa import require
from ..sr_review import stats
from ..sr_sources import index, thumb_path
from .p13_render import ROOT, STILLS, tensor


def inverse_axis(size, n, kernel):
    p = (np.arange(size) + 0.5) * n / size - 0.5
    z = np.abs(p[:, None] - np.arange(n))
    if kernel == "linear":
        mat = np.maximum(1 - z, 0)
    else:
        a = -0.5 if kernel == "catmull-rom" else -0.75
        mat = np.where(
            z < 1,
            (a + 2) * z**3 - (a + 3) * z**2 + 1,
            np.where(z < 2, a * (z - 1) * (z - 2) ** 2, 0),
        )
    mat /= mat.sum(axis=1, keepdims=True)
    return np.linalg.solve(mat.T @ mat, mat.T).astype(np.float32)


def diagnostic(img, regions, h, k, folder):
    # Compare the same half-pixel bicubic interpolation in both paths.
    # Only expose a matched interior region. The rest of the image stays direct.
    matches = [r for r in regions if r["height"] == h and r["kernel"] == k]
    if not matches:
        return None
    r = max(matches, key=lambda v: v["confidence"])
    x = 2 * (100 + r["column"] * 860 + 270)
    y = 2 * (r["band"] + 16)
    shrunk = (
        inverse_axis(1080, h, k)
        @ img.astype(np.float32)
        @ inverse_axis(1920, round(h * 16 / 9), k).T
    )

    def scale(a):
        return cv2.resize(
            a.astype(np.float32), (3840, 2160), interpolation=cv2.INTER_CUBIC
        )[y : y + 192, x : x + 640].clip(0, 255)

    direct, restored = map(scale, [img, shrunk])
    pair = np.vstack([direct, restored]).round().astype(np.uint8)
    require(cv2.imwrite(str(folder / "inverse.png"), pair), "scale diagnostic")
    return {"x": x, "y": y, "mae": float(np.abs(direct - restored).mean() / 255)}


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    lock = d.read(ROOT / "lock.json")
    require(
        d.filehash(ROOT / "lock.json") == d.read(ROOT / "commitment.json")["lock"],
        "lock changed",
    )
    pt = Path("runs/p12.4/seed42/small/sr-b/ema-step-040000.pt")
    require(d.filehash(pt) == lock["weights"], "weights changed")
    model = Guard(load_model(pt)).deploy().to("cuda", memory_format=torch.channels_last)
    rows = {r["id"]: r for r in d.rows()}
    folder = ROOT / "diagnostics"
    folder.mkdir(exist_ok=True)
    book = {}
    for i, c in enumerate(lock["clips"]):
        sub = folder / str(i)
        sub.mkdir(exist_ok=True)
        r = rows[c["id"]]
        z = index(r, Path("data/alignment"))
        with np.load(thumb_path(r["hq_path"], Path("data/alignment"))) as item:
            ii = select_three(c, z, item["frames"])
        info = {}
        for side, source in [("lq", c["source"]), ("hq", r["hq_path"])]:
            pts = z[side + "_pts_us"][ii].tolist()
            frames = luma(source, pts)
            samples = {hashlib.sha256(a.tobytes()).hexdigest(): a for a in frames}
            regions = [estimate(a) for a in samples.values()]
            tag, h, k = classify(regions)
            info[side] = {
                "state": tag,
                "height": h,
                "kernel": k,
                "pts": pts,
                "distinct": len(samples),
            }
            d.atomic(sub / (side + ".json"), regions)
            if side == "lq" and tag == "candidate":
                for a, bands in zip(samples.values(), regions, strict=True):
                    result = diagnostic(a, bands, h, k, sub)
                    if result:
                        info[side]["inverse"] = result
                        break
        # BD input stress check, distinct from the primary streaming ballot.
        pts = [c["hq_pts"][j] for j in STILLS]
        bd = []
        for frame in decode(r["hq_path"], pts):
            x = tensor(frame)
            base = F.interpolate(
                x, scale_factor=2, mode="bilinear", align_corners=False
            )
            cubic = F.interpolate(
                x, scale_factor=2, mode="bicubic", align_corners=False
            )
            vals = {}
            for name, pred in [("bicubic", cubic), ("edge", model(x))]:
                values, _ = stats(x, pred.clamp(0, 1), base, None)
                vals[name] = float(values[3])
            bd.append(vals)
        info["bd"] = {"pts": pts, "overshoot": bd}
        book[c["id"]] = info
        d.atomic(folder / "partial.json", book)
        print(i, info["lq"]["state"], info["hq"]["state"], flush=True)
    d.atomic(folder / "summary.json", book)


if __name__ == "__main__":
    run()
