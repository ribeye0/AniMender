"""Audit both sides of each timeline, including discarded runs and shot boundaries."""

import argparse
import numpy as np
from . import dataset
from .alignment.fingerprints import cache_key, sources, ambiguous_pts
from .sr_data import direct, ORDER
from .sr_sources import BASE, TIMING, index, catalog
from .sr_qa import selection_for, require


def ranges(mask):
    return (
        np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
        .reshape(-1, 2)
        .tolist()
    )


def audit(row):
    z = index(row)
    status = z["status"]
    ok = status == 1
    require(np.isin(status, [0, 1, 2]).all() and ok.any(), "direct match missing")
    fp = []
    for p, limit in sources(row):
        with np.load(
            TIMING / "cache" / (cache_key(p, limit, True) + ".npz")
        ) as archive:
            fp.append((archive["pts"], archive["frames"]))
    (hq, right), *parts = fp
    offset = 0
    for k, (t, _) in enumerate(parts):
        section = slice(offset, offset + len(t))
        require(
            (z["lq_pts_us"][section] == t).all()
            and (z["lq_frame"][section] == np.arange(len(t))).all()
            and (z["lq_part"][section] == k).all()
            and not status[section][ambiguous_pts(t)].any(),
            "local PTS",
        )
        offset += len(t)
    require(offset == len(status), "part length")
    hh = z["hq_frame"][status > 0]
    require(
        hh.min() >= 0
        and hh.max() < len(hq)
        and (np.diff(hh) >= 0).all()
        and not ambiguous_pts(hq)[hh].any()
        and (z["hq_pts_us"][status > 0] == hq[hh]).all(),
        "HQ PTS",
    )
    chosen = direct(z)
    require(len(chosen) > 0, "no direct pairs")
    ii = np.array(list(chosen.values()))
    require(ok[ii].all() and ok[ii + 1].all(), "inferred match")
    left = np.concatenate([f for t, f in parts])
    # Direct correspondences checked against independent source thumbnails.
    ii = np.flatnonzero(ok)
    ids = z["hq_frame"][ii]
    diff = np.empty(len(ii))
    for k in range(0, len(ii), 1024):
        s = slice(k, k + 1024)
        diff[s] = np.abs(left[ii[s]].astype(np.int16) - right[ids[s]]).mean(1)
    cuts = np.flatnonzero(np.abs(np.diff(right.astype(np.int16), axis=0)).mean(1) > 23)
    near = np.flatnonzero(np.isin(ids, cuts) | np.isin(ids, cuts + 1))
    steps = np.diff(ids)
    return dict(
        id=row["id"],
        split=row["split"],
        sha256=dataset.filehash(TIMING / (row["id"] + ".npz")),
        frames=len(status),
        direct=len(ii),
        inferred=int((status == 2).sum()),
        unresolved=int((status == 0).sum()),
        pairs=len(chosen),
        repeated=int(sum(steps == 0)),
        skipped=int(sum(steps > 1)),
        discarded=ranges(~ok),
        parts=[len(t) for t, _ in parts],
        cut_samples=len(near),
        direct_limits=ii[[0, -1]].tolist(),
        hq_limits=ids[[0, -1]].tolist(),
        first_last_mae=diff[[0, -1]].tolist(),
        cut_mae=float(diff[near].mean()) if len(near) else None,
        p99=float(np.quantile(diff, 0.99)),
        largest=int(ii[diff.argmax()]),
        worst=float(diff.max()),
        worst_direct=ii[diff > 25].tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=ORDER + ["all"], default="pilot")
    stage = p.parse_args().stage
    rows = catalog()
    ids = selection_for(rows)["stages"].get(stage, list(rows))
    summaries = [audit(r) for uid in ids for r in rows[uid].values()]
    dataset.atomic(BASE / ("timing-" + stage + ".json"), summaries)
    print(
        len(summaries),
        {
            k: sum(r[k] for r in summaries)
            for k in ("direct", "inferred", "unresolved", "pairs", "cut_samples")
        },
    )
