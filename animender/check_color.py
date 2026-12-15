"""Verify 8/10 bit SDR levels against reference codes and mpv's headless image VO."""

import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .decode import decode


def chart(folder, depth):
    # Legal-range neutral steps, one extra 10-bit level, then chromatic patches.
    factor = 1 << (depth - 8)
    yuv = (
        np.array(
            [
                [16, 128, 128],
                [64, 128, 128],
                [128, 128, 128],
                [235, 128, 128],
                [128, 128, 128],
                [128, 160, 128],
                [128, 128, 160],
                [128, 96, 96],
            ]
        )
        * factor
    )
    yuv[4, 0] += 1
    path = folder / f"chart{depth}.mkv"
    dtype = np.uint8 if depth == 8 else "<u2"
    pix = "yuv420p" if depth == 8 else "yuv420p10le"
    raw = b"".join(
        np.tile(np.repeat(c, w // len(c)), (h, 1)).astype(dtype).tobytes()
        for c, w, h in zip(yuv.T, [1920, 960, 960], [1080, 540, 540])
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix,
        "-s",
        "1920x1080",
        "-i",
        "-",
        "-vf",
        "setparams=colorspace=bt709:range=limited:color_primaries=bt709:color_trc=bt709",
        "-c:v",
        "ffv1",
        "-threads",
        "2",
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        path,
    ]
    subprocess.run(cmd, input=raw, check=True)
    y, u, v = ((yuv / factor - [16, 128, 128]) / [219, 224, 224]).T
    expected = np.stack([y + 1.5748 * v, y - 0.187324 * u - 0.468124 * v, y + 1.8556 * u], axis=1)
    return path, expected.clip(0, 1)


def check(depth):
    with tempfile.TemporaryDirectory() as folder:
        path, reference = chart(Path(folder), depth)
        rgb = decode(path, [0])[0][540, 120::240].astype(float) / 65535
        subprocess.run(
            [
                "mpv",
                "--no-config",
                "--really-quiet",
                "--no-audio",
                "--vo=image",
                "--vo-image-format=png",
                "--vo-image-high-bit-depth=yes",
                "--frames=1",
                "--vo-image-outdir=" + folder,
                path,
            ],
            check=True,
            timeout=20,
        )
        img = cv2.imread(str(next(Path(folder).glob("*.png"))), cv2.IMREAD_UNCHANGED)
        player = img[540, 120::240, 2::-1].astype(float) / np.iinfo(img.dtype).max
        return {
            "depth": depth,
            "mpv_dtype": str(img.dtype),
            "reference_error_8bit": float(np.abs(rgb - reference).max() * 255),
            "mpv_difference_8bit": float(np.abs(rgb - player).max() * 255),
            "adjacent_step_16bit": round((rgb[4, 0] - rgb[2, 0]) * 65535),
        }


if __name__ == "__main__":
    checks = [check(d) for d in (8, 10)]
    print(checks)
    target = Path("data/qa/levels.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(checks, indent=2) + "\n")
    if any(
        c["reference_error_8bit"] > 0.1
        or c["mpv_difference_8bit"] > 2
        or c["adjacent_step_16bit"] <= 0
        for c in checks
    ):
        raise SystemExit("SDR chart validation failed")
