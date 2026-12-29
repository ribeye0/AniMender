"""Frozen P13 development-title holdout. Paused gpu-next readbacks only."""

import secrets
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .. import dataset as d
from ..sr_qa import require
from ..sr_review import stats
from ..sr_sources import BASE, index
from .p4_video import ART, OPTIONS, capture

ROOT = Path("runs/p13")
VERSIONS = {
    "native": None,
    "fast": Path("GLSL/AniMender-Restore-x1.glsl"),
    "edge": Path("runs/p12.5/edge.glsl"),
    "off": None,
    "art": ART,
}
STILLS = (24, 60, 96)
TITLES = ("aru_majo_ga_shinu_made", "katsute_mahou_shoujo")
RULE = {
    "minimum_decisions": 8,
    "both_titles_positive": True,
    "new_persistent_defects": 0,
}
GPU = "AMD Radeon RX 9070 XT (RADV GFX1201)"


def once(p, doc):
    if p.exists():
        require(d.read(p) == doc, "changed frozen record " + p.name)
    else:
        d.atomic(p, doc)


def freeze():
    selection = BASE / "selection.json"
    require(
        d.filehash(selection)
        == d.read(Path("runs/p11/native/manifest.json"))["selection"],
        "selection changed",
    )
    hashes = {k: d.filehash(p) if p else None for k, p in VERSIONS.items()}
    weights = Path("runs/p12.4/seed42/small/sr-b/ema-step-040000.pt")
    exports = d.read(Path("runs/p12.5/exports.json"))
    require(
        hashes["edge"] == exports["shaders"]["edge"]
        and d.filehash(weights) == exports["weights"]
        and hashes["fast"] == d.read(Path("runs/p6/baseline/verified.json"))["fast"],
        "changed candidates",
    )
    clips = d.read(selection)["book"]["clips"]
    rows = {r["id"]: r for r in d.rows()}
    plan = []
    for c in clips:
        if c["kind"] != "blind":
            continue
        uid = c["id"]
        r = rows[uid]
        require(
            r["split"] == "val"
            and len(r["lq_paths"]) == 1
            and c["duration_s"] == 5
            and c["frames"] == 120,
            "clip metadata",
        )
        z = index(r, Path("data/alignment"))
        t = z["lq_pts_us"]
        start = c["start_us"]
        ii = np.flatnonzero((t >= start) & (t < start + 5000000))
        require(
            len(ii) == 120
            and t[ii[0]] == start
            and np.all(z["status"][ii] == 1)
            and np.max(abs(np.diff(t[ii]) - 1e6 * 1001 / 24000)) < 1100
            and [int(z["hq_frame"][i]) for i in (ii[0], ii[-1])]
            == [c["first_hq"], c["last_hq"]],
            "timing",
        )
        for other in clips:
            if other["kind"] == "development" and other["id"] == uid:
                require(
                    other["start_us"] + 2000000 <= start
                    or start + 5000000 <= other["start_us"],
                    "overlap",
                )
        plan.append(
            {
                **c,
                "source": r["lq_paths"][0],
                "lq_pts_us": t[ii].tolist(),
                "hq_pts": z["hq_pts_us"][ii].tolist(),
                "title": uid.split("_s01e")[0],
            }
        )
    require(
        sorted(c["id"] for c in plan)
        == sorted(f"{title}_s01e{ep:02}" for title in TITLES for ep in range(1, 12, 2)),
        "unexpected holdout",
    )
    record = {
        "selection": d.filehash(selection),
        "weights": exports["weights"],
        "shaders": hashes,
        "mpv": subprocess.check_output(["mpv", "--version"], text=True).splitlines()[0],
        "options": OPTIONS,
        "gpu": GPU,
        "script": d.filehash(Path("scripts/mpv/p4_capture.lua")),
        "clips": plan,
        "stills": list(STILLS),
        "rule": RULE,
        "roi": "native midpoint Laplacian energy, lower for E11",
        "pair": ["fast", "edge"],
    }
    once(ROOT / "lock.json", record)
    path = ROOT / "key.json"
    if not path.exists():
        rng = secrets.SystemRandom()
        order = rng.sample(range(12), 12)
        left = {
            i
            for title in TITLES
            for i in rng.sample(
                [i for i, c in enumerate(plan) if c["title"] == title], 3
            )
        }
        d.atomic(
            path,
            {
                "salt": secrets.token_hex(24),
                "rows": [[i, "edge" if i in left else "fast"] for i in order],
            },
        )
    once(
        ROOT / "commitment.json",
        {"key": d.filehash(path), "lock": d.filehash(ROOT / "lock.json")},
    )
    return plan


def region(image, lower):
    gray = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY).astype(
        np.float32
    )
    score = cv2.boxFilter(
        np.minimum(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), 6000), -1, (320, 192)
    )
    top, end = (912, 980) if lower else (180, 820)
    a = score[top:end:8, 240:1680:8]
    i, j = np.unravel_index(a.argmax(), a.shape)
    return [int((240 + 8 * j - 160) * 2), int((top + i * 8 - 96) * 2)]


def rgb8(a):
    return ((a.astype(np.uint32) + 128) // 257).astype(np.uint8)


def tensor(a):
    data = np.ascontiguousarray(a)
    if not data.flags.writeable:
        data = data.copy()
    return torch.from_numpy(data).cuda().float().permute(2, 0, 1)[None] / 65535


@torch.inference_mode()
def process(i, c, name):
    folder = ROOT / "raw" / str(i)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / name
    meta = out / "result.json"
    if meta.exists():
        for f, h in d.read(meta)["files"].items():
            require(d.filehash(out / f) == h, "stale capture")
        return
    native = name == "native"
    with capture(c, out, VERSIONS[name], upscale=not native, count=120) as (
        frames,
        gpu,
    ):
        require(gpu == GPU, "wrong Vulkan device")
        if native:
            xy = region(frames[60], c["id"].endswith("e11"))
            shape = (120, 1080, 1920, 3)
            dtype = np.uint16
        else:
            src = np.load(folder / "native/pixels.npy", mmap_mode="c")
            xy = d.read(folder / "native/result.json")["xy"]
            shape = (120, 384, 640, 3)
            dtype = np.uint8
        x, y = xy
        a = np.lib.format.open_memmap(
            out / "pixels.npy", mode="w+", shape=shape, dtype=dtype
        )
        prev = None
        values = []
        for j, frame in enumerate(frames):
            if native:
                a[j] = frame
                continue
            a[j] = rgb8(frame[y : y + 384, x : x + 640])
            if j in STILLS:
                require(
                    cv2.imwrite(
                        str(out / f"{j}.png"),
                        rgb8(frame)[:, :, ::-1],
                        [cv2.IMWRITE_PNG_COMPRESSION, 1],
                    ),
                    "still",
                )
            inp = tensor(src[j])
            b = F.interpolate(inp, scale_factor=2, mode="bilinear", align_corners=False)
            result, prev = stats(inp, tensor(frame), b, prev)
            values.append(result)
        a.flush()
        info = {"xy": xy, "gpu": gpu}
        if values:
            vals = torch.stack(values).double().cpu().numpy()
            require(
                np.isfinite(vals).all() and vals[:, 6].sum() > 0, "invalid diagnostics"
            )
            info["metrics"] = [
                *vals[:, :5].mean(0).tolist(),
                float(vals[:, 5].sum() / vals[:, 6].sum()),
            ]
            info["per_frame"] = vals.tolist()
        info["files"] = {
            p.name: d.filehash(p)
            for p in [
                out / "frames.json",
                out / "pixels.npy",
                *sorted(out.glob("*.png")),
            ]
        }
        d.atomic(meta, info)
    print(i, name, "verified", flush=True)


def main():
    with d.lock(ROOT):
        plan = freeze()
        cv2.setNumThreads(2)
        for i, c in enumerate(plan):
            for name in VERSIONS:
                process(i, c, name)


if __name__ == "__main__":
    main()
