"""Fix held-out scene coverage and inspect PTS before rendering the selected shader."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import cv2

from .. import dataset as d
from .p4_video import prepare
from .p5_lock import CATEGORIES, MANIFEST, ROOT, TITLES, locked, once, rows
from ..qa import require
from ..scenes import inspect

FROZEN = ROOT / "scenes.json"


def validate(items, test):
    expected = [(title, cat) for title in TITLES for cat in CATEGORIES]
    require(
        len(items) == 12
        and [(test[c["id"]]["series_id"], c["category"]) for c in items] == expected,
        "wrong coverage",
    )
    for i, c in enumerate(items):
        x, y, k = c["region"]
        require(
            c["duration_s"] == 10
            and c["part"] == 0
            and c["description"]
            and all(type(v) is int for v in (x, y, k))
            and x % 2 == y % 2 == 0
            and 0 <= x <= 1536
            and 0 <= y <= 824
            and 0 <= k < 240,
            "bad region",
        )
        require(
            all(
                p["id"] != c["id"] or abs(p["start_us"] - c["start_us"]) >= 10010000
                for p in items[:i]
            ),
            "overlap",
        )


def scenes():
    frozen = d.read(FROZEN)
    items = d.read(MANIFEST)
    test = {r["id"]: r for r in rows()}
    validate(items, test)
    require(
        frozen["lock"] == d.digest(locked())
        and frozen["manifest"] == d.filehash(MANIFEST)
        and len(frozen["scenes"]) == 12,
        "stale scenes",
    )
    for scene, item in zip(frozen["scenes"], items, strict=True):
        require(
            all(scene[k] == v for k, v in item.items())
            and scene["frames"] == 240
            and len(scene["status"]) == 240
            and min(scene["status"]) > 0
            and scene["source"] == test[item["id"]]["lq_paths"][0]
            and scene["hq"] == test[item["id"]]["hq_path"],
            "stale scene record",
        )
    return frozen["scenes"]


def freeze():
    with d.lock(ROOT):
        if not FROZEN.exists():
            lock = d.digest(locked())
            test = {r["id"]: r for r in rows()}
            items = d.read(MANIFEST)
            validate(items, test)
            with ThreadPoolExecutor(3) as pool:
                details = list(pool.map(lambda c: inspect(c, test[c["id"]]), items))
            require(
                all(c["frames"] == 240 and c["coverage"] == 1 for c in details), "unusable clip"
            )
            once(FROZEN, dict(lock=lock, manifest=d.filehash(MANIFEST), scenes=details))
        print("locked", d.filehash(FROZEN), len(scenes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    freeze()
    if args.prepare:
        cv2.setNumThreads(2)
        with d.lock(ROOT / "video"):
            for i, c in enumerate(scenes(), 1):
                info = prepare(c, ROOT / "video" / str(i))
                print(i, info["id"], info["gpu"], flush=True)
