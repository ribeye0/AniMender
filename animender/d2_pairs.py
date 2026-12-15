"""Exclude reviewed D2-only bad pairs without modifying P0–P3 source indices."""

from pathlib import Path

import cv2
import numpy as np

from . import cuts, dataset
from .decode import paired
from .prepare import SIDE, candidates, select
from .qa import require
from .spatial import Registration, matrix

RULES = Path("data/manifests/d2_pairs.json")


def substitute(z, starts, rules):
    """Nearest wholly direct pair within the same part and between adjacent draws."""
    result = starts.copy()
    used = set()
    options = candidates(z)
    options = options[(z["status"][options] == 1) & (z["status"][options + 1] == 1)]
    for rule in rules:
        j = rule["index"]
        require(0 <= j < len(starts) and j not in used, "bad replacement index")
        used.add(j)
        i = starts[j]
        lp, hp = z["lq_pts_us"], z["hq_pts_us"]
        require([lp[i], hp[i]] == rule["pts"], "stale D2 pair review")
        mask = (z["lq_part"][options] == z["lq_part"][i]) & (abs(lp[options] - lp[i]) <= 2_000_000)
        mask &= abs(options - i) > 1
        if j:
            mask &= options > result[j - 1] + 1
        if j + 1 < len(starts):
            mask &= options < result[j + 1] - 1
        choices = options[mask]
        require(len(choices) > 0, "no replacement pair")
        best = choices[np.argmin(abs(lp[choices] - lp[i]))]
        require([lp[best], hp[best]] == rule["replacement"], "replacement differs from review")
        result[j] = best
    return result


def effective(folder, uid, z, starts):
    rules = dataset.read(folder / (uid + ".json")).get("pair_review", [])
    if rules:
        require(rules == dataset.read(RULES)[uid], "review metadata changed")
        return substitute(z, starts, rules)
    return starts


def apply(folder, row, cfg, rules):
    if not rules:
        return
    require(row["split"] == "train" and cfg["samples"] == 256, "D2 training only")
    uid = row["id"]
    path = folder / (uid + ".npy")
    meta = dataset.read(path.with_suffix(".json"))
    require(not meta.get("pair_review"), "already reviewed")
    with np.load(Path("data/alignment") / (uid + ".npz")) as f:
        z = dict(f)
    starts = select(z, cfg["samples"], cfg["seed"], uid, cfg["burst"])[0]
    revised = substitute(z, starts, rules)
    records = np.load(path, mmap_mode="r+")
    for rule in rules:
        j = rule["index"]
        rec = records[j]
        require(
            j not in {r["index"] for r in meta.get("crop_review", [])}
            and rec["lq_pts_us"][0] == rule["pts"][0],
            "conflicting review",
        )
        ((i, lq, hq),) = paired(row, z, revised[[j]], 1)
        for field in ("lq_pts_us", "hq_pts_us", "status", "score"):
            rec[field] = z[field][i : i + 2]
        rec["cut_score"] = cuts.score(lq), cuts.score(hq)
        rec["cut"] = cuts.classify(*rec["cut_score"])
        require(rec["cut"] == 0, "review replacement crosses a cut")
        fit = Registration().fit(lq, hq, rec["lq_part"], rec["lq_pts_us"][0])
        rec["hq_shift"], rec["hq_scale"] = fit.params[:2], fit.params[2]
        rec["response"], rec["method"] = fit.response, fit.method
        rec["residual"] = fit.before, fit.after
        rec["safe_box"] = fit.box
        x, y = np.clip(rec["xy"], fit.box[:2], fit.box[2:] - SIDE)
        rec["xy"] = x, y
        for k in (0, 1):
            rec["rgb"][0, k] = lq[k][y : y + SIDE, x : x + SIDE]
            rec["rgb"][1, k] = cv2.warpAffine(
                hq[k],
                matrix(fit.params, (x, y)),
                (SIDE, SIDE),
                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            )
    records.flush()
    dataset.atomic(
        path.with_suffix(".json"), meta | {"pair_review": rules, "sha256": dataset.filehash(path)}
    )
