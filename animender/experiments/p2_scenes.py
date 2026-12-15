"""Compare frozen validation sequences, including subtitle pixels outside D1."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from animender.alignment.align import alignment_key

from .. import dataset, scenes
from ..color import probe, rgb_filter
from ..qa import require

# Even origins keep the packed network's native phase. Include a 32px halo.
# Chosen on LQ only. Each entry contains x, y and a fixed reference frame.
REGIONS = [
    (1336, 160, 120),
    (1168, 208, 42),
    (1112, 254, 120),
    (820, 332, 192),
    (814, 334, 192),
    (760, 824, 120),
    (824, 240, 42),
    (462, 260, 120),
    (712, 302, 120),
    (762, 320, 120),
    (728, 386, 42),
    (764, 824, 42),
]
H, W = 256, 384


def cache_clip(clip, box, target):
    x, y, _ = box
    src = clip["source"]
    pts = clip["lq_pts_us"]
    vf = (
        f"settb=AVTB,trim=start_pts={pts[0]}:end_pts={clip['end_exclusive_us']},"
        + rgb_filter(probe(src))
        + f",crop={W}:{H}:{x}:{y}"
    )
    with (
        tempfile.NamedTemporaryFile() as stamps,
        tempfile.NamedTemporaryFile(dir=target.parent) as pixels,
    ):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-xerror",
                "-copyts",
                "-threads",
                "3",
                "-filter_threads",
                "2",
                "-ss",
                str(max(0, pts[0] / 1e6 - 1)),
                "-t",
                "14",
                "-i",
                src,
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
            ],
            stdout=pixels,
            check=True,
            timeout=90,
        )
        require(
            np.array_equal(np.asarray(stamps.read().split(), dtype=np.int64), pts), "frame mismatch"
        )
        require(pixels.tell() == len(pts) * H * W * 6, "size mismatch")
        a = np.memmap(pixels, mode="r", dtype="<u2", shape=(len(pts), H, W, 3))
        np.save(target, a)


def prepare(source, out):
    frozen = dataset.read(source)
    expected, rows = scenes.load()
    require(frozen["sha256"] == dataset.filehash(scenes.SCENES), "scene manifest changed")
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for n, (ref, c, box) in enumerate(zip(expected, frozen["scenes"], REGIONS, strict=True), 1):
        row = rows[ref["id"]]
        require(
            all(ref[k] == c[k] for k in ref)
            and c["index"] == alignment_key(row, True)
            and c["source"] == row["lq_paths"][c["part"]],
            "source changed",
        )
        entry = {"id": c["id"], "category": c["category"], "region": box, "pts": c["lq_pts_us"]}
        p = out / f"{n:02}.npy"
        cache_clip(c, box, p)
        index.append(dict(entry, file=p.name, sha256=dataset.filehash(p)))
        print(n, c["category"], len(entry["pts"]), flush=True)
    dataset.atomic(out / "index.json", {"manifest": frozen["sha256"], "clips": index})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path("runs/p0/scenes.json"))
    ap.add_argument("--cache", type=Path, default=Path("runs/p2/clips"))
    args = ap.parse_args()
    prepare(args.source, args.cache)
