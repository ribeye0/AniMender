"""Create anonymous synchronized pairs. Neither filenames nor JSON contain the key."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .. import dataset as d
from ..sr_qa import require
from .p13_render import ROOT, STILLS, TITLES, VERSIONS, once

OUT = ROOT / "blind"


def locked():
    seal = d.read(ROOT / "commitment.json")
    require(
        all(
            d.filehash(ROOT / (name + ".json")) == seal[name]
            for name in ("lock", "key")
        ),
        "changed lock or randomization",
    )
    clips = d.read(ROOT / "lock.json")["clips"]
    order = d.read(ROOT / "key.json")["rows"]
    require(
        sorted(i for i, _ in order) == list(range(12))
        and all(s in ("fast", "edge") for _, s in order)
        and all(
            sum(s == "edge" and clips[i]["title"] == t for i, s in order) == 3
            for t in TITLES
        ),
        "invalid assignment",
    )
    return clips, order


def encode(arrays, folder):
    target = folder / "pair.webm"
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
        "1280x384",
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
        "3",
        "-lag-in-frames",
        "0",
        "-g",
        "12",
        str(target),
    ]
    digest = hashlib.sha256()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for j, parts in enumerate(zip(*arrays, strict=True)):
            img = np.hstack(parts)
            if j == 60:
                require(
                    cv2.imwrite(str(folder / "center.png"), img[:, :, ::-1]), "poster"
                )
            enc.stdin.write(img)
            digest.update(img)
    require(enc.returncode == 0, "VP9 encoder")
    recode = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "3",
            "-i",
            str(target),
            "-pix_fmt",
            "rgb24",
            "-c:v",
            "rawvideo",
            "-threads",
            "2",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ],
        text=True,
    )
    require(
        recode.strip().lower() == "sha256=" + digest.hexdigest(), "lossy RGB round-trip"
    )
    return digest.hexdigest()


def checked(folder):
    rec = d.read(folder / "result.json")
    for file, h in rec["files"].items():
        require(d.filehash(folder / file) == h, "changed capture")
    return rec


def build_pair(n, i, left):
    raw = ROOT / "raw" / str(i)
    dest = OUT / str(n)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "media.json"
    if path.exists():
        meta = d.read(path)
        check_media(dest, meta)
        return meta
    arrays = []
    for side, name in zip(
        "AB", [left, "edge" if left == "fast" else "fast"], strict=True
    ):
        src = raw / name
        rec = checked(src)
        require(rec["xy"] == d.read(raw / "native/result.json")["xy"], "crop mismatch")
        a = np.load(src / "pixels.npy", mmap_mode="r")
        require(a.shape == (120, 384, 640, 3) and a.dtype == np.uint8, "wrong shape")
        arrays.append(a)
        for j in STILLS:
            shutil.copyfile(src / f"{j}.png", dest / f"{side}{j}.png")
    digest = encode(arrays, dest)
    meta = {
        "rgb": digest,
        "files": {
            f.name: d.filehash(f)
            for f in sorted(dest.iterdir())
            if f.suffix in (".png", ".webm")
        },
    }
    check_media(dest, meta)
    d.atomic(path, meta)
    return meta


def check_media(folder, meta):
    require(
        set(meta["files"])
        == {"center.png", "pair.webm", *(f"{k}{t}.png" for k in "AB" for t in STILLS)},
        "incomplete pair",
    )
    for f, h in meta["files"].items():
        require(d.filehash(folder / f) == h, "modified media")


def publish():
    clips, order = locked()
    media = [build_pair(j, i, left) for j, (i, left) in enumerate(order, 1)]
    for j, (i, left) in enumerate(order, 1):
        # Independently bind every side and the three full frames to the signed-off clips.
        pixels = []
        for label, name in zip(
            "AB", [left, "edge" if left == "fast" else "fast"], strict=True
        ):
            source = ROOT / "raw" / str(i) / name
            info = d.read(source / "result.json")
            for t in STILLS:
                require(
                    info["files"][f"{t}.png"]
                    == media[j - 1]["files"][f"{label}{t}.png"],
                    "swapped full frame",
                )
            pixels.append(np.load(source / "pixels.npy", mmap_mode="r"))
        digest = hashlib.sha256()
        for pair in zip(*pixels, strict=True):
            digest.update(np.hstack(pair))
        require(media[j - 1]["rgb"] == digest.hexdigest(), "swapped video")
    metrics = {}
    for i, c in enumerate(clips):
        raw = ROOT / "raw" / str(i)
        methods = {}
        for name in VERSIONS:
            sub = raw / name
            item = checked(sub)
            rows = d.read(sub / "frames.json")
            require(
                len(rows) == 120
                and all(
                    abs(v["pts"] * 1e6 - t) <= 2
                    for t, v in zip(c["lq_pts_us"], rows, strict=True)
                ),
                "source PTS",
            )
            if name != "native":
                require(all((r["w"], r["h"]) == (3840, 2160) for r in rows), "not UHD")
                require(
                    item["xy"] == d.read(raw / "native/result.json")["xy"],
                    "different crop",
                )
                if name == "edge":
                    for row in rows:
                        names = row["passes"]
                        hooks = [
                            j for j, v in enumerate(names) if "AniMender x2 layer " in v
                        ]
                        require(
                            len(hooks) == 8
                            and all("scaling" not in v for v in names[hooks[0] :]),
                            "unintended resize",
                        )
                methods[name] = item["metrics"]
        metrics[c["id"]] = methods
    summary = d.read(ROOT / "diagnostics/summary.json")
    require(metrics.keys() == summary.keys(), "missing diagnostics")
    once(
        ROOT / "audit.json",
        {
            "clips": metrics,
            "fields": [
                "backprojection_mae",
                "bilinear_delta",
                "overshoot",
                "overshoot_fraction",
                "lower_delta",
                "static_delta",
            ],
            "native": d.filehash(ROOT / "diagnostics/summary.json"),
        },
    )
    meta = {"id": d.digest([d.read(ROOT / "commitment.json"), media]), "media": media}
    once(ROOT / "presentation.json", meta)
    template = Path(__file__).with_name("p13_dashboard.html").read_text()
    markup = template.replace("__SESSION_ID__", json.dumps(meta["id"]))
    (OUT / "index.html").write_text(markup)
    once(
        ROOT / "sealed.json",
        {
            "page": d.filehash(OUT / "index.html"),
            "audit": d.filehash(ROOT / "audit.json"),
            "presentation": d.filehash(ROOT / "presentation.json"),
        },
    )
    print("P13 ready", len(media), flush=True)


if __name__ == "__main__":
    with d.lock(OUT):
        publish()
