"""Apply reviewed D1 crop changes in a private shard, preserving both timestamps."""

import time
from pathlib import Path

import cv2
import numpy as np

from . import dataset
from .decode import paired
from .prepare import SIDE, select
from .qa import require
from .spatial import matrix

RULES = Path("data/manifests/d1_crops.json")


def check_position(rec, rule, field):
    pts = [int(rec[k][0]) for k in ("lq_pts_us", "hq_pts_us")]
    require(pts == rule["pts"] and rec["xy"].tolist() == rule[field], "stale crop review")
    xy = np.array(rule["to"])
    box = rec["safe_box"]
    require(
        xy.shape == (2,)
        and np.issubdtype(xy.dtype, np.integer)
        and np.all(xy >= box[:2])
        and np.all(xy + SIDE <= box[2:]),
        "unsafe crop review",
    )


def verify_crops(folder, uid, meta, rules):
    require(meta.get("crop_review", []) == rules, "crop review changed")
    if rules:
        records = np.load(folder / (uid + ".npy"), mmap_mode="r")
        for rule in rules:
            check_position(records[rule["index"]], rule, "to")


def recrop(folder, row, cfg, rules):
    if not rules:
        return
    start = time.monotonic()
    uid = row["id"]
    path = folder / (uid + ".npy")
    meta = dataset.read(path.with_suffix(".json"))
    with np.load(Path("data/alignment") / (uid + ".npz")) as f:
        z = dict(f)
    starts = select(z, cfg["samples"], cfg["seed"], uid, cfg["burst"])[0]
    a = np.load(path, mmap_mode="r+")
    for rule in rules:
        index = rule["index"]
        require(0 <= index < len(a), "crop index out of bounds")
        rec = a[index]
        check_position(rec, rule, "from")
        x, y = rule["to"]
        mat = matrix(np.r_[rec["hq_shift"], rec["hq_scale"]], (x, y))
        ((_, lq, hq),) = paired(row, z, starts[[index]], 1)
        for i in range(2):
            rec["rgb"][0, i] = lq[i][y : y + SIDE, x : x + SIDE]
            rec["rgb"][1, i] = cv2.warpAffine(
                hq[i], mat, (SIDE, SIDE), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
            )
        rec["xy"] = x, y
    a.flush()
    meta.update(
        crop_review=rules,
        sha256=dataset.filehash(path),
        recrop_s=round(time.monotonic() - start, 3),
    )
    dataset.atomic(path.with_suffix(".json"), meta)
    verify_crops(folder, uid, meta, rules)
