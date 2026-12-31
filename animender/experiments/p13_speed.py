"""Two single-run 23.976 fps UHD screens. Never extend or repeat a failed run automatically."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from .. import dataset as d
from ..player import combined_ms
from ..sr_qa import require
from .p4_video import OPTIONS, gpu_name, passes_ok
from .p13_render import GPU, ROOT, once

LIMIT = 33.3
FPS = 24000 / 1001
DIR = Path("runs/p13.1")
SHADERS = {
    "fast": Path("GLSL/AniMender-Restore-x1.glsl"),
    "edge": Path("GLSL/AniMender-Quality-x2.glsl"),
}
PROBE = Path("scripts/mpv/p13_clock.lua")


def measure(rows, shader):
    first, last = (
        [i for i, r in enumerate(rows) if r["kind"] == name]
        for name in ("begin", "end")
    )
    require(len(first) == len(last) == 1 and first[0] < last[0], "missing boundary")
    span = rows[first[0] : last[0] + 1]
    a, b = span[0], span[-1]
    elapsed = b["seconds"] - a["seconds"]
    require(
        abs(a["seconds"] - 5) < 0.15
        and abs(elapsed - 15) < 0.15
        and abs(a["position"] - 905) < 0.35
        and abs(b["position"] - a["position"] - elapsed) < 0.3,
        "clock mismatch",
    )
    for r in span:
        dim = r["dimensions"]
        require(
            (dim["w"], dim["h"]) == (3840, 2160)
            and all(dim[k] == 0 for k in ("ml", "mt", "mr", "mb"))
            and r["speed"] == 1
            and abs(r["fps"] - FPS) < 0.001
            and r["context"] == "waylandvk",
            "invalid output",
        )
    names, history = combined_ms(span, 0)
    _, before = combined_ms([a], 0)
    times = history[:, before.shape[1] :]
    total = times.sum(0)
    hooks = [i for i, n in enumerate(names) if "AniMender" in n]
    if shader is None:
        require(
            not hooks and all(
                r.get("scale") == "bilinear" and r.get("cscale") == "ewa_lanczos"
                and r.get("shaders") == 0 for r in span
            ),
            "wrong bilinear baseline",
        )
    else:
        count = 14 if shader == SHADERS["edge"] else 8
        require(len(hooks) == count and passes_ok(names, shader), "wrong shader")
        up = any("ewa_lanczos" in name for name in names[hooks[-1] + 1 :])
        require(up == (shader == SHADERS["fast"]), "wrong scaling path")
    drops = {k: b[k] - a[k] for k in ("dropped", "decoder_dropped")}
    require(
        min(drops.values()) >= 0
        and abs(len(total) + sum(drops.values()) - elapsed * FPS) < 6
        and np.all(np.isfinite(total)),
        "incomplete history",
    )
    p50, p95, p99 = np.percentile(total, [50, 95, 99]).tolist()
    return dict(
        warm_s=a["seconds"],
        elapsed_s=elapsed,
        pts=[a["position"], b["position"]],
        warm_drops={k: a[k] for k in drops},
        **drops,
        context=a["context"],
        fps=a["fps"],
        samples=len(total),
        p50_ms=p50,
        p95_ms=p95,
        p99_ms=p99,
        max_ms=float(total.max()),
        over_budget=int((total > LIMIT).sum()),
        over_frame=int((total > 1000 / FPS).sum()),
        passes=names,
        means_ms=times.mean(1).tolist(),
        budget_ms=LIMIT,
        passed=p95 <= LIMIT and not any(drops.values()),
    ), total


def run(play):
    source_id = "aru_majo_ga_shinu_made_s01e04"
    row = next(r for r in d.rows() if r["id"] == source_id)
    src = Path(row["lq_paths"][0])
    require(row["split"] == "val" and len(row["lq_paths"]) == 1, "benchmark source")
    lock = d.read(ROOT / "lock.json")
    require(
        d.filehash(ROOT / "lock.json") == d.read(ROOT / "commitment.json")["lock"]
        and all(d.filehash(p) == lock["shaders"][k] for k, p in SHADERS.items()),
        "changed shaders",
    )
    args = [
        "mpv",
        *OPTIONS,
        "--fullscreen",
        "--hr-seek=yes",
        "--start=900",
        "--length=21",
        "--script=" + str(PROBE),
    ]
    once(
        DIR / "settings.json",
        {
            "shaders": {k: d.filehash(p) for k, p in SHADERS.items()},
            "probe": d.filehash(PROBE),
            "mpv": subprocess.check_output(
                ["mpv", "--version"], text=True
            ).splitlines()[:4],
            "options": args,
            "source": source_id,
            "sha256": d.filehash(src),
            "warm_s": 5,
            "measure_s": 15,
            "limit": LIMIT,
        },
    )
    if play:
        with (DIR / "started").open("x") as f:
            f.write("one pair only\n")
        for name, shader in SHADERS.items():
            dest = DIR / name
            dest.mkdir()
            print("start", name, flush=True)
            with (dest / "console.log").open("w") as f:
                subprocess.run(
                    [
                        *args,
                        "--glsl-shader=" + str(shader),
                        "--log-file=" + str(dest / "mpv.log"),
                        "--",
                        str(src),
                    ],
                    stdout=f,
                    stderr=f,
                    check=True,
                    timeout=30,
                    env=dict(os.environ, AM_CLOCK=str(dest / "clock.jsonl")),
                )
    results = {}
    for name, shader in SHADERS.items():
        dest = DIR / name
        file = dest / "clock.jsonl"
        device = gpu_name(dest / "mpv.log")
        require(device == GPU, "device changed")
        report, times = measure(
            [json.loads(s) for s in file.read_text().splitlines()], shader
        )
        report.update(
            gpu=device, log_sha256=d.filehash(file), shader=d.filehash(shader)
        )
        results[name] = report
        np.save(dest / "frame_ms.npy", times)
        print(name, report, flush=True)
    once(DIR / "results.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--play",
        action="store_true",
        help="run the pair once, otherwise analyze saved logs",
    )
    with d.lock(DIR):
        run(parser.parse_args().play)
