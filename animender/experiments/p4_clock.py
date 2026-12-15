"""Measure real-time Vulkan rendering on one fixed segment, with repeatable warm-up."""

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from .. import dataset
from .p4_video import ART, OPTIONS, ROOT, clips, gpu_name, passes_ok
from ..player import combined_ms
from ..qa import require

NATIVE = 24000 / 1001
MODES = {"native24": (False, NATIVE), "native30": (False, 30), "uhd24": (True, NATIVE)}
START = 900


def analyze(rows, mode, shader, warm, seconds):
    up, fps = MODES[mode]
    require(len(rows) > 2, "missing samples")
    # Shader compilation can delay the first presentation. Warm up on *played*
    # time as well as wall time, then take a continuous wall-clock measurement.
    first = next(
        i
        for i, r in enumerate(rows)
        if r["seconds"] >= warm and (r["position"] - START) / r["speed"] >= warm - 1e-6
    )
    last = next(i for i, r in enumerate(rows) if r["seconds"] - rows[first]["seconds"] >= seconds)
    a, b = rows[first], rows[last]
    elapsed = b["seconds"] - a["seconds"]
    require(
        abs((b["position"] - a["position"]) / a["speed"] - elapsed) < 0.3,
        "speed or playback clock mismatch",
    )
    require(abs((a["position"] - START) / a["speed"] - warm) < 0.8, "wrong start")
    for r in rows[: last + 1]:
        d = r["dimensions"]
        size = [d["w"] - d["ml"] - d["mr"], d["h"] - d["mt"] - d["mb"]]
        require(
            min(d[k] for k in ("mt", "mb", "ml", "mr")) >= 0
            and size == ([3840, 2160] if up else [1920, 1080]),
            "output changed",
        )
        require(
            abs(r["fps"] * r["speed"] - fps) < 0.001 and r["context"] == a["context"],
            "display rate changed",
        )
    labels, history = combined_ms(rows[first : last + 1], 0)
    _, head = combined_ms([a], 0)
    require(passes_ok(labels, shader), "missing shader passes: " + str(labels))
    times = history[:, head.shape[1] :]
    total = times.sum(0)
    drops = {k: b[k] - a[k] for k in ("dropped", "decoder_dropped")}
    require(
        all(v >= 0 for v in drops.values())
        and abs(len(total) + sum(drops.values()) - elapsed * fps) < max(6, elapsed * fps * 0.003),
        "incomplete frame history",
    )
    p50, p95 = np.percentile(total, [50, 95]).tolist()
    budget = 26.7 if fps == 30 else 33.4
    return {
        "mode": mode,
        "size": size,
        "source_fps": a["fps"],
        "speed": a["speed"],
        "fps": a["fps"] * a["speed"],
        "start": a["position"],
        "end": b["position"],
        "elapsed": elapsed,
        "warmup": (a["position"] - START) / a["speed"],
        "wall_warmup": a["seconds"],
        "passes": labels,
        "pass_mean_ms": times.mean(1).tolist(),
        "context": a["context"],
        "warm_drops": [a[k] for k in drops],
        **drops,
        "p50_ms": p50,
        "p95_ms": p95,
        "samples": len(total),
        "ok": p95 < budget and not any(drops.values()),
        "budget": budget,
    }, total


def play(src, out, mode, shader, warm=30, seconds=300):
    up, fps = MODES[mode]
    out.mkdir(parents=True, exist_ok=True)
    data = out / "clock.jsonl"
    log = out / "mpv.log"
    command = [
        "mpv",
        *OPTIONS,
        "--fullscreen",
        "--hr-seek=yes",
        "--start=" + str(START),
        "--speed=" + str(fps / NATIVE),
        f"--frames={math.ceil((warm + seconds + 3) * fps)}",
        "--script=scripts/mpv/p4_clock.lua",
        "--log-file=" + str(log),
    ]
    if not up:
        command.append("--video-unscaled=yes")
    if shader:
        command.append("--glsl-shader=" + str(shader))
    command.append(src)
    sha = dataset.filehash(shader) if shader else None
    spec = dataset.digest(
        [
            command,
            warm,
            seconds,
            sha,
            dataset.filehash(Path("scripts/mpv/p4_clock.lua")),
            dataset.filehash(Path(__file__)),
        ]
    )
    report = out / "results.json"
    if report.exists():
        rec = dataset.read(report)
        require(rec["key"] == spec and rec["timing_hash"] == dataset.filehash(data), "changed run")
        return rec
    with (out / "console.log").open("w") as f:
        subprocess.run(
            command,
            stdout=f,
            stderr=f,
            check=True,
            env=dict(os.environ, P4_CLOCK=str(data)),
            timeout=warm + seconds + 60,
        )
    rows = [json.loads(l) for l in data.read_text().splitlines()]
    result, total = analyze(rows, mode, shader, warm, seconds)
    result.update(
        key=spec,
        gpu=gpu_name(log),
        shader_sha256=sha,
        timing_hash=dataset.filehash(data),
        command=command,
    )
    np.save(out / "frame_ms.npy", total)
    dataset.atomic(report, result)
    return result


def main(pilot):
    src = clips()[2]["source"]
    base = ROOT / ("clock-pilot" if pilot else "clock")
    fast = Path("runs/p2/native/fast.glsl") if pilot else ROOT / "AniMender-Fast.glsl"
    if not pilot:
        require(
            dataset.read(ROOT / "candidate.json")["shader_sha256"] == dataset.filehash(fast),
            "wrong shader",
        )
    versions = subprocess.check_output(["mpv", "--version"], text=True).splitlines()[:3]
    rows = []
    with dataset.lock(base):
        for mode, (up, fps) in MODES.items():
            group = {"off": None, "fast": fast}
            if up:
                group["artcnn"] = ART
            for i in range(1, 2 if pilot else 4):
                order = list(group)
                for k in order[i - 1 :] + order[: i - 1]:
                    print(time.strftime("%T"), mode, i, k, flush=True)
                    out = base / mode / k / str(i)
                    row = play(
                        src, out, mode, group[k], **({"warm": 2, "seconds": 5} if pilot else {})
                    )
                    print(row["gpu"], row["p95_ms"], row["dropped"], row["samples"], flush=True)
                    rows.append(dict(row, round=i, shader=k))
                    require(len({v["gpu"] for v in rows}) == 1, "device changed")
                    dataset.atomic(
                        base / "results.json", {"pilot": pilot, "mpv": versions, "rows": rows}
                    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", action="store_true")
    main(ap.parse_args().pilot)
