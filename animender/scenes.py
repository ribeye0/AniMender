"""Freeze and validate natural-rate, exact-PTS playback segments on the validation split."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from animender.alignment.align import alignment_key
from animender.alignment.fingerprints import cache_key, sources

from . import dataset
from .spatial import SAFE

SCENES = Path("data/manifests/val_scenes.json")
CATEGORIES = {"detail", "pan", "hold", "shadow", "motion", "subtitles"}


def inspect_clock(path, pts, end, output=None):
    first = int(pts[0])
    vf = f"settb=AVTB,trim=start_pts={first}:end_pts={end}"
    with tempfile.NamedTemporaryFile() as times:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-xerror",
            "-n",
            "-copyts",
            "-threads",
            "4",
            "-ss",
            str(max(0, first / 1e6 - 1)),
            "-t",
            str((end - first) / 1e6 + 3),
            "-i",
            path,
            "-map",
            "0:v:0",
            "-vf",
            vf,
            "-fps_mode",
            "passthrough",
            "-enc_time_base",
            "filter",
            "-stats_enc_pre",
            times.name,
            "-stats_enc_pre_fmt",
            "{pts}",
        ]
        cmd += (
            ["-c:v", "ffv1", "-threads", "4", "-f", "nut", output]
            if output
            else ["-f", "null", "-"]
        )
        subprocess.run(cmd, check=True, timeout=120)
        actual = np.asarray(times.read().split(), np.int64)
        if not np.array_equal(pts, actual):
            raise ValueError(f"{path}: expected {len(pts)} PTS, got {len(actual)}")


def load():
    rows = {r["id"]: r for r in dataset.rows() if r["split"] == "val"}
    scenes = dataset.read(SCENES)
    required = {(r["series_id"], k) for r in rows.values() for k in CATEGORIES}
    if (
        len(scenes) != len(required)
        or {(rows[s["id"]]["series_id"], s["category"]) for s in scenes} != required
    ):
        raise ValueError("Incomplete scene coverage")
    return scenes, rows


def inspect(scene, row, export=None):
    uid = row["id"]
    path = Path("data/alignment") / (uid + ".npz")
    with np.load(path) as data:
        z = dict(data)
    meta = json.loads(z["metadata"].item())
    if meta["key"] != alignment_key(row, True):
        raise ValueError("stale index")
    t = scene["start_us"]
    part = scene["part"]
    if not 8 <= scene["duration_s"] <= 12:
        raise ValueError("expected 8 to 12 seconds")
    subset = np.flatnonzero((z["lq_part"] == part) & (z["lq_pts_us"] >= t))
    pts = z["lq_pts_us"][subset]
    n = int(np.searchsorted(pts, t + scene["duration_s"] * 1000000))
    if not n or n >= len(pts) or pts[0] != t:
        raise ValueError("bad interval")
    end = int(pts[n])
    sel = subset[:n]
    inspect_clock(row["lq_paths"][part], pts[:n], end, export)
    source, limit = list(sources(row))[part + 1]
    with np.load(Path("data/alignment/cache") / (cache_key(source, limit, True) + ".npz")) as f:
        gray = f["frames"][z["lq_frame"][sel]].astype(float)
    cut = np.flatnonzero(np.abs(np.diff(gray, axis=0)).mean(axis=1) > 35) + 1
    target = z["hq_pts_us"][sel]
    good = z["status"][sel] > 0
    if not good.any():
        raise ValueError("no aligned frames")
    hpts = np.unique(target[good])
    hclock = Path("data/alignment/cache") / (cache_key(row["hq_path"], None, True) + ".npz")
    with np.load(hclock) as f:
        hp = f["pts"]
    l, r = np.searchsorted(hp, [hpts[0], hpts[-1]])
    inspect_clock(row["hq_path"], hp[l : r + 1], int(hp[r + 1]))
    return dict(
        **scene,
        end_exclusive_us=end,
        source=source,
        hq=row["hq_path"],
        index=meta["key"],
        frames=n,
        coverage=float(good.mean()),
        safe_xyxy=SAFE.tolist(),
        cut_candidates_us=pts[cut].tolist(),
        lq_pts_us=pts[:n].tolist(),
        hq_pts_us=target.tolist(),
        status=z["status"][sel].tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/p0/scenes.json"))
    parser.add_argument(
        "--export", type=int, help="Export one 1-based LQ segment as lossless FFV1/NUT"
    )
    args = parser.parse_args()
    scenes, rows = load()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.export is not None:
        if not 1 <= args.export <= len(scenes):
            parser.error("unknown scene")
        s = scenes[args.export - 1]
        inspect(s, rows[s["id"]], args.output.parent / f"scene-{args.export:02}.nut")
    else:
        result = []
        for s in scenes:
            result.append(inspect(s, rows[s["id"]]))
            print(s["id"], s["category"], result[-1]["frames"], flush=True)
        dataset.atomic(args.output, dict(sha256=dataset.filehash(SCENES), scenes=result))
