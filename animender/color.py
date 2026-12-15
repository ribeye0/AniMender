"""Inspect the first video stream and decode SDR YUV as full-range RGB16."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

FIELDS = (
    "width,height,pix_fmt,color_space,color_range,color_transfer,"
    "color_primaries,chroma_location,start_time,codec_name"
)


@lru_cache(maxsize=512)
def probe(path):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=" + FIELDS,
            "-of",
            "json",
            path,
        ],
        timeout=60,
    )
    return json.loads(raw)["streams"][0]


def inventory(rows):
    paths = sorted({p for row in rows for p in [row["hq_path"], *row["lq_paths"]]})
    with ThreadPoolExecutor(4) as pool:
        return dict(zip(paths, pool.map(probe, paths)))


DEFAULTS = {
    "color_space": "bt709",
    "color_range": "tv",
    "color_primaries": "bt709",
    "color_transfer": "bt709",
    "chroma_location": "left",
}


def resolve(stream):
    if (stream["width"], stream["height"]) not in (
        (640, 360),
        (960, 540),
        (1280, 720),
        (1920, 1080),
    ):
        raise ValueError("Unsupported SDR dimensions")
    if stream["pix_fmt"] not in ("yuv420p", "yuv420p10le"):
        raise ValueError("Unexpected pixel format: " + stream["pix_fmt"])
    missing = [k for k in DEFAULTS if stream.get(k) in (None, "unknown", "unspecified")]
    tags = {k: v if k in missing else stream[k] for k, v in DEFAULTS.items()}
    if tags["color_transfer"] != "bt709" or tags["color_primaries"] != "bt709":
        raise ValueError(f"Unsupported transfer or primaries: {tags}")
    if (
        tags["color_space"] not in ("bt709", "bt470bg", "smpte170m")
        or tags["color_range"] not in ("tv", "pc")
        or tags["chroma_location"]
        not in ("left", "center", "topleft", "top", "bottomleft", "bottom")
    ):
        raise ValueError(f"Unsupported SDR metadata: {tags}")
    return dict(**tags, assumed=missing)


def rgb_filter(stream):
    tags = resolve(stream)
    levels = {"tv": "limited", "pc": "full"}[tags["color_range"]]
    # Convert gamma-coded Y'CbCr to R'G'B' without tone or histogram mapping.
    return (
        f"zscale=matrixin={tags['color_space']}:rangein={levels}:"
        f"chromalin={tags['chroma_location']}:range=full:filter=bicubic:dither=none,"
        "format=gbrp16le,format=rgb48le"
    )


def audit(rows, streams):
    report = {}
    for side in ("lq", "hq"):
        paths = [
            p
            for row in rows
            for p in (row["lq_paths"] if side == "lq" else [row["hq_path"]])
        ]
        metadata = {
            p: {"original": streams[p], "effective": resolve(streams[p])} for p in paths
        }
        assumed = {
            k: sum(k in m["effective"]["assumed"] for m in metadata.values())
            for k in DEFAULTS
        }
        report[side] = {"count": len(paths), "assumed": assumed, "sources": metadata}
    return report


if __name__ == "__main__":
    rows = json.loads(Path("data/manifests/pairs.json").read_text())["pairs"]
    result = audit(rows, inventory(rows))
    target = Path("data/qa/color.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for key, value in result.items():
        print(key, value["count"], value["assumed"])
