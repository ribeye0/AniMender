"""Freeze full-frame validation references and native gpu-next input for P4."""

import argparse
import json
import os
import re
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from .. import cuts, dataset, scenes
from ..color import probe, rgb_filter
from ..qa import require
from ..spatial import SAFE, Registration, matrix

ROOT = Path("runs/p4")
CACHE = ROOT / "video"
FROZEN = Path("runs/p0/scenes.json")
ART = Path(os.environ.get("ARTCNN_SHADER", "data/baselines/ArtCNN_C4F32.glsl")).expanduser()
OPTIONS = [
    "--no-config",
    "--vo=gpu-next",
    "--gpu-api=vulkan",
    "--no-audio",
    "--no-sub",
    "--no-osc",
    "--no-input-default-bindings",
    "--no-input-terminal",
    "--osd-level=0",
    "--hwdec=no",
    "--scale=ewa_lanczos",
    "--dither-depth=no",
    "--focus-on=never",
]


def clips():
    data = dataset.read(FROZEN)
    expected, rows = scenes.load()
    require(data["sha256"] == dataset.filehash(scenes.SCENES), "manifest changed")
    for c, ref in zip(data["scenes"], expected, strict=True):
        row = rows[ref["id"]]
        require(
            all(c[k] == v for k, v in ref.items())
            and c["frames"] == 240
            and c["source"] == row["lq_paths"][c["part"]]
            and c["hq"] == row["hq_path"],
            "unexpected clip",
        )
        with np.load(Path("data/alignment") / (c["id"] + ".npz")) as z:
            indices = np.flatnonzero(
                (z["lq_part"] == c["part"])
                & (z["lq_pts_us"] >= c["start_us"])
                & (z["lq_pts_us"] < c["end_exclusive_us"])
            )
            for key in ("lq_pts_us", "hq_pts_us", "status"):
                require(
                    z[key][indices].tolist() == c[key] and min(c["status"]) > 0, "alignment changed"
                )
    return data["scenes"]


def gpu_name(log):
    match = re.search("Device Name: (.+)", log.read_text(errors="replace"))
    require(match is not None, "no Vulkan device")
    return match[1]


def passes_ok(names, shader):
    if not shader:
        return not any("AniMender" in n or "ArtCNN" in n for n in names)
    labels = re.findall(r"^//!DESC (.*)$", shader.read_text(), re.M)
    if "AniMender history and cut" in labels:
        # The renderer executes one grid variant and only clears history when inactive.
        labels = list(dict.fromkeys(label for label in labels if label != "AniMender clear history"))
        return [n for n in names if n.startswith("AniMender ")] == labels
    return bool(labels) and all(any(label in n for n in names) for label in labels)


@contextmanager
def capture(c, out, shader=None, upscale=False, first=0, count=240):
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "frames"
        mode = "window" if upscale else "video"
        pts = c["lq_pts_us"][first : first + count]
        require(len(pts) == count, "invalid frame range")
        log = out / "mpv.log"
        cmd = [
            "mpv",
            *OPTIONS,
            "--pause",
            "--hr-seek=yes",
            "--rebase-start-time=no",
            f"--start={pts[0] / 1e6 - 0.001:.6f}",
            "--script=scripts/mpv/p4_capture.lua",
            "--log-file=" + str(log),
            "--fullscreen" if upscale else "--video-unscaled=yes",
        ]
        if shader:
            cmd += ["--glsl-shader=" + str(shader)]
        with (out / "console.log").open("w") as f:
            subprocess.run(
                [*cmd, c["source"]],
                env=dict(os.environ, P4_CAPTURE=str(path), P4_COUNT=str(count), P4_MODE=mode),
                stdout=f,
                stderr=f,
                check=True,
                timeout=30 + count,
            )
        rows = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
        dataset.atomic(out / "frames.json", rows)
        require(
            len(rows) == count
            and all(
                abs(r["pts"] * 1e6 - t) <= 2 and r["frame"] == i
                for i, (r, t) in enumerate(zip(rows, pts), 1)
            ),
            "incorrect rendered PTS " + str(out),
        )
        w, h = (3840, 2160) if upscale else (1920, 1080)
        require(
            all((r["w"], r["h"]) == (w, h) and r["passes"] == rows[0]["passes"] for r in rows)
            and passes_ok(rows[0]["passes"], shader),
            "shader or size mismatch",
        )
        pixels = np.memmap(path.with_suffix(".raw"), mode="r", dtype="<u2").reshape(count, h, w, 4)
        yield pixels[..., :3], gpu_name(log)


@contextmanager
def hq_frames(c):
    pts = np.array(c["hq_pts_us"])
    times, indices = np.unique(pts, return_inverse=True)
    vf = f"settb=AVTB,trim=start_pts={times[0]}:end_pts={times[-1] + 1}," + rgb_filter(
        probe(c["hq"])
    )
    with tempfile.NamedTemporaryFile() as stamps, tempfile.TemporaryFile() as pixels:
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-copyts",
            "-threads",
            "3",
            "-filter_threads",
            "2",
            "-ss",
            str(max(0, times[0] / 1e6 - 1)),
            "-t",
            "16",
            "-i",
            c["hq"],
            "-map",
            "0:v:0",
            "-vf",
            vf,
            "-fps_mode",
            "passthrough",
            "-enc_time_base",
            "filter",
            "-stats_enc_pre",
            stamps.name,
            "-stats_enc_pre_fmt",
            "{pts}",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-",
        ]
        subprocess.run(cmd, stdout=pixels, check=True, timeout=120)
        actual = np.asarray(stamps.read().split(), dtype=np.int64)
        positions = np.searchsorted(actual, times)
        require(np.array_equal(actual[positions], times), "missing HQ PTS")
        frames = np.memmap(pixels, mode="r", dtype="<u2").reshape(len(actual), 1080, 1920, 3)
        yield frames, positions[indices]


def prepare(c, out):
    off = out / "input.npy"
    target = out / "target.npy"
    meta = out / "index.json"
    key = dataset.digest(
        [
            c,
            OPTIONS,
            dataset.filehash(Path("scripts/mpv/p4_capture.lua")),
            dataset.filehash(Path(__file__)),
            dataset.version(),
        ]
    )
    if meta.exists():
        record = dataset.read(meta)
        require(
            key == record["key"]
            and dataset.filehash(off) == record["input"]
            and dataset.filehash(target) == record["target"],
            "changed video cache",
        )
        return record
    with capture(c, out) as (pixels, gpu):
        left = np.lib.format.open_memmap(off, mode="w+", dtype="<u2", shape=pixels.shape)
        for i in range(len(pixels)):
            left[i] = pixels[i]
        left.flush()
    del pixels
    reg = Registration()
    fits = []
    x, y, x1, y1 = SAFE.tolist()
    right = np.lib.format.open_memmap(
        target, mode="w+", dtype="<u2", shape=(len(left), y1 - y, x1 - x, 3)
    )
    with hq_frames(c) as (raw, idx):
        for i in range(0, len(left), 2):
            a = left[i : i + 2]
            b = [raw[j] for j in idx[i : i + 2]]
            cut = cuts.classify(cuts.score(a), cuts.score(b))
            if cut or c["lq_pts_us"][i] in c["cut_candidates_us"]:
                reg.history.clear()
            fit = reg.fit(a, b, c["part"], c["lq_pts_us"][i])
            for k in range(2):
                right[i + k] = cv2.warpAffine(
                    b[k],
                    matrix(fit.params, (x, y)),
                    (x1 - x, y1 - y),
                    flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                )
            fits.append(
                {
                    "box": fit.box.tolist(),
                    "params": fit.params.tolist(),
                    "method": fit.method,
                    "cut": int(cut),
                }
            )
    right.flush()
    record = {
        "key": key,
        "input": dataset.filehash(off),
        "target": dataset.filehash(target),
        "gpu": gpu,
        "fits": fits,
        "id": c["id"],
        "category": c["category"],
    }
    dataset.atomic(meta, record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    with dataset.lock(CACHE):
        for i, c in enumerate(clips()[: args.limit], 1):
            folder = CACHE / str(i)
            info = prepare(c, folder)
            print(i, info["id"], info["gpu"], flush=True)
