"""Randomized, synchronized, pixel-for-pixel crops from three independent 4K mpv renders."""

import argparse
import hashlib
import json
import secrets
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .. import dataset
from .p2_scenes import REGIONS
from .p4_video import ART, OPTIONS, ROOT, capture, clips
from ..qa import require

OUT = ROOT / "blind"
NAMES = ("off", "artcnn", "fast")
LABELS = {
    "off": "mpv ewa_lanczos",
    "artcnn": "ArtCNN C4F32",
    "fast": "AniMender Fast ＋ ewa_lanczos",
}


def source(i, c, name, glsl, folder, regions=REGIONS):
    x, y, _ = regions[i - 1]
    x, y = (x + 32) * 2, (y + 32) * 2
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (name + ".npy")
    meta = folder / (name + ".json")
    spec = {
        "shader": dataset.filehash(glsl) if glsl else None,
        "clip": dataset.digest(c),
        "box": [x, y, 640, 384],
        "options": OPTIONS,
        "script": dataset.filehash(Path("scripts/mpv/p4_capture.lua")),
    }
    previous = dataset.read(meta) if meta.exists() else None
    if previous is not None:
        require(previous["spec"] == spec, "changed blind settings")
        if path.exists():
            require(previous["hash"] == dataset.filehash(path), "changed blind input")
            return previous
    with capture(c, folder / name, glsl, upscale=True) as (pixels, gpu):
        crop = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(240, 384, 640, 3))
        for pos, frame in enumerate(pixels):
            crop[pos] = np.rint(frame[y : y + 384, x : x + 640].astype(np.float32) / 257).astype(
                np.uint8
            )
        crop.flush()
    rec = {"spec": spec, "gpu": gpu, "hash": dataset.filehash(path)}
    require(previous is None or rec == previous, "blind rendering no longer matches")
    dataset.atomic(meta, rec)
    return rec


def combine(i, c, folder, order, regions=REGIONS, out=OUT):
    inputs = [np.load(folder / (name + ".npy"), mmap_mode="r") for name in order]
    frame = regions[i - 1][2]
    path = out / f"{i}.webm"
    poster = out / f"{i}.png"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x384",
        "-r",
        "24000/1001",
        "-i",
        "-",
        "-c:v",
        "libvpx-vp9",
        "-pix_fmt",
        "gbrp",
        "-colorspace",
        "rgb",
        "-color_range",
        "pc",
        "-lossless",
        "1",
        "-cpu-used",
        "6",
        "-row-mt",
        "1",
        "-threads",
        "4",
        "-lag-in-frames",
        "0",
        str(path),
    ]
    digest = hashlib.sha256()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for j, parts in enumerate(zip(*inputs, strict=True)):
            pixels = np.hstack(parts)
            if j == frame:
                require(cv2.imwrite(str(poster), pixels[:, :, ::-1]), "poster failed")
            encoder.stdin.write(pixels)
            digest.update(pixels)
    require(encoder.returncode == 0, "blind clip failed")
    result = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-pix_fmt",
            "rgb24",
            "-c:v",
            "rawvideo",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ],
        text=True,
    )
    require(result.strip().lower() == "sha256=" + digest.hexdigest(), "lossless RGB check failed")
    return {
        "id": c["id"],
        "category": c["category"],
        "description": c["description"],
        "frame": frame,
        "media": dataset.filehash(path),
        "rgb": digest.hexdigest(),
    }


def run(stage):
    manifest = OUT / "order.json"
    if not manifest.exists():
        order = [secrets.SystemRandom().sample(NAMES, 3) for _ in REGIONS]
        dataset.atomic(manifest, order)
    order = dataset.read(manifest)
    require(len(order) == 12 and all(sorted(t) == sorted(NAMES) for t in order), "invalid order")
    shaders = {"off": None, "artcnn": ART, "fast": ROOT / "AniMender-Fast.glsl"}
    if stage == "final":
        require(
            dataset.filehash(shaders["fast"])
            == dataset.read(ROOT / "candidate.json")["shader_sha256"],
            "candidate changed",
        )
    data = []
    devices = set()
    for i, c in enumerate(clips(), 1):
        folder = OUT / "raw" / str(i)
        for name in NAMES[:2] if stage == "references" else NAMES:
            rec = source(i, c, name, shaders[name], folder)
            devices.add(rec["gpu"])
            require(len(devices) == 1, "Vulkan device changed")
            print(i, c["id"], name, rec["gpu"], flush=True)
        if stage == "final":
            data.append(combine(i, c, folder, order[i - 1]))
    if stage == "final":
        dataset.atomic(OUT / "clips.json", data)
        markup = Path(__file__).with_suffix(".html").read_text()
        meta = {
            "scenes": data,
            "order": order,
            "labels": LABELS,
            "id": dataset.digest([data, order]),
        }
        (OUT / "index.html").write_text(
            markup.replace("__DATA__", json.dumps(meta).replace("<", "\\u003c"))
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["references", "final"])
    with dataset.lock(OUT):
        run(parser.parse_args().stage)
