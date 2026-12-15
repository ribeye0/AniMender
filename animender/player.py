"""Verify gpu-next output and collect native rendering pass timing samples."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

from . import dataset, scenes
from .export import load_model, shader
from .model import VARIANTS


def chart():
    y, x = np.indices((145, 257))
    pic = np.stack([x % 256, y * 255 // 144, ((x + y) * 2) % 256], axis=-1).astype("uint8")
    pic[32:80, ::2] = 255
    pic[33:80:2, 1::2] = 0
    pic[95:105, ::3] = [0, 255, 0]
    pic[::23, :] = [255, 0, 0]
    pic[:, 0] = [0, 0, 255]
    pic[-1] = 255
    return pic


def playback_rows(rows):
    # mpv can emit a last timer tick with cached passes after unloading the file.
    end = len(rows)
    while end and all(rows[end - 1].get(k) is None for k in ("position", "fps")):
        end -= 1
    if not end or any(r.get("position") is None or not r.get("fps") for r in rows[:end]):
        raise ValueError("missing active playback clock")
    return rows[:end]


def combined_ms(rows, warm_frames):
    # libplacebo returns chronological per-pass moving windows. Reconstruct
    # only a common contiguous prefix, never sum percentiles or unrelated frames.
    names = [p["desc"] for p in rows[-1]["passes"]]
    sequences = [[] for _ in names]
    for row in rows:
        if [p["desc"] for p in row["passes"]] != names:
            raise ValueError("render pass list changed")
        for series, p in zip(sequences, row["passes"], strict=True):
            v = p["samples"]
            if not v:
                continue
            same = min(len(v), len(series))
            while same and series[-same:] != v[:same]:
                same -= 1
            if series and not same:
                raise ValueError("GPU timing history has a gap")
            series.extend(v[same:])
    n = min(map(len, sequences))
    if n <= warm_frames or max(map(len, sequences)) - n > 3:
        raise ValueError("incomplete timings")
    times = np.array([a[warm_frames:n] for a in sequences], dtype=float) * 1e-6
    return names, times


def run(src, out, name, glsl=None, clip=None, upscale=False, fullscreen=False):
    tag = out / name
    log = tag.with_suffix(".log")
    data = tag.with_suffix(".jsonl")
    cmd = [
        "mpv",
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
        "--screenshot-format=png",
        "--screenshot-high-bit-depth=yes",
        "--script=scripts/mpv/mpv_probe.lua",
        "--log-file=" + str(log),
    ]
    if upscale or fullscreen:
        cmd += ["--fullscreen"]
    if not upscale:
        cmd += ["--video-unscaled=yes"]
    env = dict(os.environ, ANIMENDER_TIMINGS=str(data.resolve()))
    env.pop("ANIMENDER_SNAPSHOT", None)
    if glsl:
        cmd.append("--glsl-shader=" + str(glsl))
    if clip:
        # mpv starts relative to the container's start, unlike filter PTS.
        origin = float(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=start_time",
                    "-of",
                    "csv=p=0",
                    src,
                ]
            )
        )
        cmd += [
            f"--start={clip['start_us'] / 1e6 - origin:.6f}",
            "--hr-seek=yes",
            f"--frames={clip['frames']}",
        ]
    else:
        snap = tag.with_suffix(".png")
        snap.unlink(missing_ok=True)
        env["ANIMENDER_SNAPSHOT"] = str(snap.resolve())
        cmd += ["--image-display-duration=3"]
    with tag.with_suffix(".txt").open("w") as f:
        subprocess.run(cmd + [str(src)], env=env, check=True, timeout=40, stdout=f, stderr=f)
    rows = [json.loads(s) for s in data.read_text().splitlines()]
    if not rows:
        raise RuntimeError("no fresh frames: " + name)
    if clip:
        rows = playback_rows(rows)
    last = rows[-1]
    dims = last["dimensions"]
    size = [dims["w"] - dims["ml"] - dims["mr"], dims["h"] - dims["mt"] - dims["mb"]]
    passes = [p["desc"] for p in last["passes"]]
    if glsl:
        labels = re.findall(r"^//!DESC (.*)$", glsl.read_text(), re.M)
        if not labels or any(not any(label in p for p in passes) for label in labels):
            raise RuntimeError(f"missing shader passes {name}: {passes}")
    gpu = re.search("Device Name: (.+)", log.read_text(errors="replace"))
    result = dict(
        gpu=gpu[1] if gpu else None,
        context=last["context"],
        size=size,
        window=dims,
        passes=passes,
        shader_sha256=dataset.filehash(glsl) if glsl else None,
    )
    if clip:
        if fullscreen and min(dims[k] for k in ("mt", "mb", "ml", "mr")) < 0:
            raise RuntimeError("clipped output")
        if not upscale and size != [1920, 1080]:
            raise RuntimeError("native dimensions not preserved")
        if upscale and (size[0] <= 1920 * 1.3 or size[1] <= 1080 * 1.3):
            raise RuntimeError("insufficient upscale")
        fps = last["fps"]
        if (
            abs(rows[0]["position"] - clip["start_us"] / 1e6) > 0.8
            or last["position"] < clip["end_exclusive_us"] / 1e6 - 0.8
        ):
            raise RuntimeError("playback interval incomplete")
        names, times = combined_ms(rows, round(fps))
        total = times.sum(0)
        result.update(
            fps=fps,
            samples=len(total),
            warmup_frames=round(fps),
            dropped=last.get("dropped"),
            decoder_dropped=last.get("decoder_dropped"),
            p50_ms=float(np.median(total)),
            p95_ms=float(np.percentile(total, 95)),
            pass_mean_ms=times.mean(1).tolist(),
            first_observed=rows[0]["position"],
            last_observed=last["position"],
        )
    return result


def verify(out, checkpoints, clip, upscale=False, fullscreen=False):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    src = out / "chart.png"
    pixels = chart()
    cv2.imwrite(str(src), pixels[:, :, ::-1])
    x = torch.tensor(pixels, dtype=torch.float32).permute(2, 0, 1)[None] / 255
    report = dict(
        mpv=subprocess.check_output(["mpv", "--version"], text=True).splitlines()[:3],
        scene=clip["id"],
        start_us=clip["start_us"],
        checks={},
        playback={},
    )
    variants = {"off": None}
    for checkpoint in checkpoints:
        model = load_model(checkpoint)
        path = out / (model.variant + ".glsl")
        if model.variant in variants:
            raise ValueError("duplicate model variant")
        path.write_text(shader(model))
        variants[model.variant] = path
    for i, (name, path) in enumerate(variants.items()):
        tag = "chart-" + name
        rec = run(src, out, tag, path)
        pred = x
        rec["fold_max"] = 0.0
        if path:
            model = load_model(checkpoints[i - 1])
            rec["checkpoint"] = dataset.filehash(checkpoints[i - 1])
            with torch.no_grad():
                pred = model.deploy()(x)
                rec["fold_max"] = float((model(x) - pred).abs().max())
        gpu = cv2.imread(str(out / (tag + ".png")), cv2.IMREAD_UNCHANGED)
        if gpu.shape[:2] != pixels.shape[:2]:
            raise ValueError("unexpected screenshot dimensions")
        observed = gpu[:, :, 2::-1].astype(float) / np.iinfo(gpu.dtype).max
        diff = abs(observed - pred[0].permute(1, 2, 0).clamp(0, 1).numpy())
        rec.update(
            dtype=str(gpu.dtype),
            mae=float(diff.mean()),
            p99=float(np.percentile(diff, 99)),
            phases=[float(diff[y::2, x0::2].mean()) for y in range(2) for x0 in range(2)],
        )
        rec["ok"] = rec["mae"] <= 1 / 255 and rec["p99"] <= 2 / 255 and rec["fold_max"] <= 1e-5
        report["checks"][name] = rec
        print(name, rec["mae"], rec["p99"], rec["ok"], flush=True)
        dataset.atomic(out / "results.json", report)
    if upscale:
        variants["ArtCNN"] = Path(os.environ.get("ARTCNN_SHADER", "data/baselines/ArtCNN_C4F32.glsl")).expanduser()
    for name, path in variants.items():
        rec = run(clip["source"], out, "clip-" + name, path, clip, upscale, fullscreen)
        report["playback"][name] = rec
        print(name, rec["gpu"], rec["samples"], rec["p95_ms"], rec["dropped"], flush=True)
        dataset.atomic(out / "results.json", report)
    configs = {(v["gpu"], tuple(v["size"])) for v in report["playback"].values()}
    if len(configs) != 1 or not all(v["ok"] for v in report["checks"].values()):
        raise ValueError("GPU comparison failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("runs/p0/player"))
    ap.add_argument("--scenes", type=Path, default=Path("runs/p0/scenes.json"))
    ap.add_argument("--scene", type=int, default=3)
    ap.add_argument("--fullscreen", action="store_true", help="Avoid tiling crop in native mode")
    ap.add_argument("--upscale", action="store_true", help="Fullscreen comparison including ArtCNN")
    ap.add_argument("checkpoints", type=Path, nargs="*")
    args = ap.parse_args()
    config = dataset.read(args.scenes)
    if config["sha256"] != dataset.filehash(scenes.SCENES):
        ap.error("scene list changed")
    checkpoints = args.checkpoints or [Path(f"runs/{v}-pilot/best.pt") for v in VARIANTS]
    verify(
        args.output, checkpoints, config["scenes"][args.scene - 1], args.upscale, args.fullscreen
    )
