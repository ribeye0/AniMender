"""P9 source integrity, validation windows, and time-index plans."""

import json
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

from . import dataset
from .alignment.fingerprints import cache_key
from .alignment.align import alignment_key
from .color import resolve

BASE = Path("data/patches/p9")
MAN = Path("data/manifests")
TIMING = BASE / "timing"
SIZES = (360, 540, 720, 1080)


def catalog():
    """Check the entire split graph before exposing development rows."""
    m = dataset.read(MAN / "p9_pairs.json")
    inv = dataset.read(MAN / "p9_inventory.json")
    if dataset.filehash(MAN / "pairs.json") != m["v1_manifest_sha256"]:
        raise ValueError("V1 manifest mismatch")
    old = {r["id"]: r for r in dataset.rows()}
    groups, seen, hqs, episodes = {}, set(), {}, defaultdict(dict)
    for r in m["pairs"] + m["held"]:
        uid, size, split = r["source_id"], r["resolution"], r["split"]
        family = m["split_group_aliases"].get(r["series_id"], r["series_id"])
        if (
            split not in ("train", "val", "test")
            or family != r["split_group"]
            or groups.setdefault(family, split) != split
            or uid in old
            and (old[uid]["split"] != split or old[uid]["hq_path"] != r["hq_path"])
            or size not in SIZES
            or size in episodes[uid]
            or r["id"] != f"{uid}_{size}p"
            or Path(uid).name != uid
            or hqs.setdefault(r["hq_path"], uid) != uid
        ):
            raise ValueError("inconsistent source or split " + uid)
        if any(
            x["hq_path"] != r["hq_path"] or x["split_group"] != family
            for x in episodes[uid].values()
        ):
            raise ValueError("source changed across scales")
        episodes[uid][size] = r
        for path in [r["hq_path"], *r["lq_paths"]]:
            hq = path == r["hq_path"]
            meta = inv["hq" if hq else "lq"][path]
            st = Path(path).stat()
            identity = (st.st_dev, st.st_ino)
            if (
                not hq
                and identity in seen
                or meta["height"] != (1080 if hq else size)
                or (st.st_size, st.st_mtime_ns) != (meta["bytes"], meta["mtime_ns"])
            ):
                raise ValueError("source mismatch " + uid)
            if not hq:
                seen.add(identity)
    if not set(old) <= episodes.keys() or any(
        set(g) != set(SIZES) for g in episodes.values()
    ):
        raise ValueError("missing source")
    if any(r["status"] != "pending_alignment" for r in m["pairs"]) or any(
        r["status"] != "hold" for r in m["held"]
    ):
        raise ValueError("held version in job list")
    return {
        i: {s: r for s, r in g.items() if r["status"] != "hold"}
        for i, g in episodes.items()
        if g[1080]["split"] != "test"
    }


def plan_stages(rows):
    stages = {}
    for tag, name in [("pilot", "pilot"), ("screen", "screen")]:
        sub = dataset.read(MAN / f"p9_{name}_540p.json")["pairs"]
        if any(rows.get(r["source_id"], {}).get(540) != r for r in sub):
            raise ValueError("bad subset " + tag)
        stages[tag] = [r["source_id"] for r in sub]
    stages["full"] = [i for i, v in rows.items() if 540 in v]
    stages["multi"] = [i for i, v in rows.items() if len(v) == 4]
    if not set(stages["pilot"]) <= set(stages["screen"]) <= set(stages["full"]):
        raise ValueError("non-nested split")
    for ids in stages.values():
        if len(ids) != len(set(ids)) or {rows[i][540]["split"] for i in ids} != {
            "train",
            "val",
        }:
            raise ValueError("bad membership")
    return stages


def index(row, root=TIMING):
    with np.load(root / (row["id"] + ".npz")) as z:
        meta = json.loads(z["metadata"].item())
        if meta["key"] != alignment_key(row, True) or meta["split"] != row["split"]:
            raise ValueError("stale alignment " + row["id"])
        return {k: z[k] for k in z.files if k != "metadata"}


def thumb_path(path, root=TIMING):
    return root / "cache" / (cache_key(path, None, True) + ".npz")


def signature(frames):
    """Contrast-normalized 9x8 descriptors of safe-area thumbnails."""
    a = frames.reshape(-1, 8, 2, 9, 4).mean((2, 4), dtype=np.float32).reshape(-1, 72)
    a -= a.mean(1, keepdims=True)
    return a / np.maximum(1, np.linalg.norm(a, axis=1, keepdims=True))


def scenes(rows):
    old = {r["id"]: r for r in dataset.rows()}
    fixed = defaultdict(list)
    for r in dataset.read(MAN / "val_scenes.json"):
        fixed[r["id"]].append(r)
    picks = []
    reserved = []
    for uid, versions in sorted(rows.items()):
        r = versions[1080]
        if r["split"] != "val":
            continue
        z = index(old[uid], Path("data/alignment"))
        with np.load(thumb_path(r["hq_path"], Path("data/alignment"))) as q:
            frames = q["frames"]
        t = z["lq_pts_us"]
        valid = z["status"] == 1
        if len(r["lq_paths"]) != 1:
            raise ValueError("split validation episode")
        stop = t[-1]
        # Separate books of windows. Reserve unseen portions away from V1 demos.
        jobs = [("development", 2)]
        if r["episode"] in (1, 3, 5, 7, 9, 11):
            jobs.append(("blind", 5))
        occupied = [(p["start_us"], p["start_us"] + 10000000) for p in fixed[uid]]
        for kind, length in jobs:
            choices = []
            for a in range(0, len(t), 24):
                b = np.searchsorted(t, t[a] + length * 1000000)
                if (
                    t[a] < 60e6
                    or t[a] > stop - 60e6
                    or not valid[a:b].all()
                    or b - a < length * 22
                ):
                    continue
                if any(t[a] < y + 10e6 and t[b - 1] > x - 10e6 for x, y in occupied):
                    continue
                ids = z["hq_frame"][a:b]
                if np.min(np.diff(ids)) < 0 or np.max(np.diff(ids)) > 2:
                    continue
                f = frames[ids].astype(np.float32)
                motion = np.abs(np.diff(f, axis=0)).mean(1)
                if motion.max() > 35 or f.std(1).min() < 8:
                    continue
                if (
                    kind == "blind"
                    and reserved
                    and (signature(f[::8]) @ np.concatenate(reserved).T).max() > 0.985
                ):
                    continue
                goal = [1.0, 3.0, 6.0, 0.5, 2.0, 4.0][(r["episode"] // 2) % 6]
                score = f.std(1).mean() / 80 - abs(
                    np.log((motion.mean() + 0.15) / goal)
                )
                choices.append((float(score), a, b))
            if not choices:
                raise ValueError("no safe scene " + uid)
            _, a, b = max(choices)
            ids = z["hq_frame"][a:b]
            reserved.append(signature(frames[ids[::4]]))
            picks.append(
                dict(
                    id=uid,
                    kind=kind,
                    part=0,
                    start_us=int(t[a]),
                    duration_s=length,
                    first_hq=int(ids[0]),
                    last_hq=int(ids[-1]),
                    frames=int(b - a),
                    hq_pts_us=int(z["hq_pts_us"][a]),
                    baseline=kind == "development" and r["episode"] == 2,
                )
            )
            occupied.append((t[a], t[b - 1]))
    # Reject shared content in the two books regardless of selection order.
    for i, x in enumerate(reserved):
        for j, y in enumerate(reserved[:i]):
            if picks[i]["kind"] != picks[j]["kind"] and (x @ y.T).max() > 0.992:
                raise ValueError("overlapping validation content")
    return dict(clips=picks, descriptors=np.concatenate(reserved).tolist())


def prepare():
    BASE.mkdir(parents=True, exist_ok=True)
    rows = catalog()
    stages = plan_stages(rows)
    inv = dataset.read(MAN / "p9_inventory.json")
    colors = {
        k: {
            p: resolve(inv[k][p])
            for p in sorted(
                {
                    p
                    for g in rows.values()
                    for r in g.values()
                    for p in ([r["hq_path"]] if k == "hq" else r["lq_paths"])
                }
            )
        }
        for k in ("hq", "lq")
    }
    dataset.atomic(BASE / "colors.json", colors)
    book = scenes(rows)
    data = dict(
        book=book,
        stages=stages,
        colors=dataset.filehash(BASE / "colors.json"),
        sources={
            f: dataset.filehash(MAN / f)
            for f in (
                "p9_pairs.json",
                "p9_inventory.json",
                "p9_pilot_540p.json",
                "p9_screen_540p.json",
            )
        },
    )
    dest = BASE / "selection.json"
    if dest.exists() and dataset.read(dest) != data:
        raise ValueError("selection is already frozen")
    dataset.atomic(dest, data)
    print(
        dataset.filehash(dest),
        Counter(x["kind"] for x in book["clips"]),
        {k: len(v) for k, v in stages.items()},
    )


if __name__ == "__main__":
    prepare()
