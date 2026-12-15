"""Incremental multi-resolution shards. Only verified, direct temporal pairs qualify."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, os, shutil, tempfile, time
import numpy as np
import cv2
from . import dataset
from .sr_sources import BASE, TIMING, SIZES, signature, index, thumb_path
from .sr_geometry import SIDES, extract
from .decode import decode
from .prepare import candidates

COUNTS = {
    "pilot": (256, 32),
    "screen": (512, 64),
    "full": (1024, 128),
    "multi": (128, 32),
}
ORDER = list(COUNTS)


def check_space(folder, needed=0):
    if shutil.disk_usage(folder).free < 80 * 2**30 + needed:
        raise ValueError("P9 storage reserve reached")


def native_dtype(sizes):
    return np.dtype(
        [("hq", "<u2", (2, 192, 192, 3))]
        + [("p" + str(s), "<u2", (2, SIDES[s], SIDES[s], 3)) for s in sorted(sizes)]
    )


def direct(z):
    """Map each consecutive HQ pair to its highest confidence direct observation."""
    ii = candidates(z)
    ii = ii[(z["status"][ii] == 1) & (z["status"][ii + 1] == 1)]
    confidence = np.minimum(z["score"][ii], z["score"][ii + 1])
    return {
        int(z["hq_frame"][i]): int(i) for i in ii[np.argsort(confidence, kind="stable")]
    }


def eligibility(uid, views, selection, prior):
    rr = next(iter(views.values()))
    zs = {s: index(r) for s, r in views.items()}
    lookup = {s: direct(z) for s, z in zs.items()}
    ids = np.array(
        sorted(set.intersection(*(set(v) for v in lookup.values()))), dtype=int
    )
    with np.load(thumb_path(rr["hq_path"])) as data:
        t, f = data["pts"], data["frames"]
    if not len(ids):
        raise ValueError("no shared direct pairs " + uid)
    for s, z in zs.items():
        where = np.array([lookup[s][i] for i in ids])
        for j in [0, 1]:
            if not np.array_equal(t[ids + j], z["hq_pts_us"][where + j]):
                raise ValueError("HQ index changed")
    # Detect cuts independently of the training patch and protect surrounding frames.
    delta = np.abs(np.diff(f.astype(np.int16), axis=0)).mean(1)
    shot = np.r_[0, np.cumsum(delta > 23)]
    safe = (delta[ids] < 17) & (f[ids].std(1) > 6) & (f[ids + 1].std(1) > 6)
    ids = ids[safe]
    for clip in selection["book"]["clips"]:
        if clip["id"] == uid:
            a, b = clip["first_hq"], clip["last_hq"]
            ids = ids[(shot[ids] < shot[a]) | (shot[ids] > shot[b])]
    # Exclude visually repeated scenes from both evaluation books across all titles.
    bank = np.asarray(selection["book"]["descriptors"], np.float32)
    sim = signature(f[ids])
    keep = np.ones(len(ids), bool)
    for k in range(0, len(ids), 1024):
        keep[k : k + 1024] = (sim[k : k + 1024] @ bank.T).max(1) < 0.984
    ids = ids[keep]
    # Quantized luminance fingerprint catches holds, including copies within a shot.
    features = signature(f)
    keys = np.packbits(features > 0, axis=1)
    used = {keys[i].tobytes() for i in prior}
    rng = np.random.default_rng(int(hashlib.sha256(uid.encode()).hexdigest()[:12], 16))
    pools = defaultdict(list)
    for i in rng.permutation(ids):
        key = keys[i].tobytes()
        if key in used:
            continue
        used.add(key)
        pools[int(shot[i])].append(int(i))
    # Round-robin over shots. Previously selected shots go to the back.
    counts = Counter(shot[i] for i in prior)
    items = sorted(
        (j + counts[k], rng.random(), i)
        for k, values in pools.items()
        for j, i in enumerate(values)
    )
    return [x[2] for x in items], shot, t, zs, lookup


def windows(ordered, t, zs, lookup, cap=8):
    buf = []
    for i in sorted(ordered):
        if buf:
            a = buf[0]
            if (
                len(buf) >= cap
                or t[i] - t[a] > 4_000_000
                or any(
                    z["lq_part"][m[i]] != z["lq_part"][m[a]]
                    or z["lq_pts_us"][m[i]] - z["lq_pts_us"][m[a]] > 4_000_000
                    for s, z in zs.items()
                    for m in [lookup[s]]
                )
            ):
                yield buf
                buf = []
        buf.append(i)
    if buf:
        yield buf


def describe(h, shot, t, zs, lookup):
    record = dict(h=h, shot=int(shot[h]), pts=t[h : h + 2].tolist(), streams={})
    for s, z in zs.items():
        i = lookup[s][h]
        record["streams"][s] = dict(
            part=int(z["lq_part"][i]),
            pts=z["lq_pts_us"][i : i + 2].tolist(),
            frames=z["lq_frame"][i : i + 2].tolist(),
            confidence=z["score"][i : i + 2].tolist(),
        )
    return record


def fetch(records, views, pool):
    jobs = {
        0: pool.submit(
            decode,
            next(iter(views.values()))["hq_path"],
            [x for r in records for x in r["pts"]],
        )
    }
    for s, row in views.items():
        items = [r["streams"][s] for r in records]
        if len({a["part"] for a in items}) != 1:
            raise ValueError("mixed segments")
        jobs[s] = pool.submit(
            decode,
            row["lq_paths"][items[0]["part"]],
            [t for a in items for t in a["pts"]],
        )
    frames = {s: j.result() for s, j in jobs.items()}
    for j, r in enumerate(records):
        yield r, {s: a[2 * j : 2 * j + 2] for s, a in frames.items()}


def extract_one(record, frames, uid):
    seed = int(hashlib.sha256(f"{uid}/{record['h']}/42".encode()).hexdigest()[:16], 16)
    return extract(frames, np.random.default_rng(seed))


def preceding(stage, uid, selection):
    if stage == "multi":
        return []
    return [x for x in ORDER[: ORDER.index(stage)] if uid in selection["stages"][x]]


def folder(stage):
    return BASE / "shards" / stage


def source_version():
    return {
        p: dataset.filehash(Path(__file__).with_name(p + ".py"))
        for p in ("sr_data", "sr_geometry", "sr_sources", "color", "decode", "prepare")
    }


def load_records(stage, uid):
    path = folder(stage) / (uid + ".json")
    return dataset.read(path)["records"]


def commit(path, array, n):
    """Publish exact length, no uninitialized tail, and never duplicate the cache."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            np.save(tmp, array[:n], allow_pickle=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            name.unlink(missing_ok=True)
            raise
    name.replace(path)


def build(uid, rows, stage, selection):
    cv2.setNumThreads(1)
    if uid not in selection["stages"][stage]:
        raise ValueError("unplanned source")
    views = rows[uid] if stage == "multi" else {540: rows[uid][540]}
    if set(views) != (set(SIZES) if stage == "multi" else {540}):
        raise ValueError("incomplete views")
    split = views[540]["split"]
    if split not in ("train", "val"):
        raise ValueError("test leakage")
    d = folder(stage)
    d.mkdir(parents=True, exist_ok=True)
    path = d / (uid + ".npy")
    meta = d / (uid + ".json")
    previous = [
        r for tag in preceding(stage, uid, selection) for r in load_records(tag, uid)
    ]
    quota = COUNTS[stage][int(split == "val")] - len(previous)
    dtype = native_dtype(views)
    key = dataset.digest(
        dict(
            views=views,
            code=source_version(),
            stage=stage,
            quota=quota,
            selection=dataset.filehash(BASE / "selection.json"),
            prior=dataset.digest(previous),
            timing=[
                dataset.filehash(TIMING / (r["id"] + ".npz")) for r in views.values()
            ],
        )
    )
    if meta.exists():
        result = dataset.read(meta)
        if result["key"] != key or dataset.filehash(path) != result["sha256"]:
            raise ValueError("stale or corrupt shard " + uid)
        return result["metrics"]
    if (d / "seal.json").exists():
        raise ValueError("sealed stage")
    check_space(d, quota * dtype.itemsize * 2)
    start = time.monotonic()
    ordered, shot, t, zs, lookup = eligibility(
        uid, views, selection, [r["h"] for r in previous]
    )
    buf = np.empty(quota, dtype)
    records = []
    reject = 0
    seen = {r["fingerprint"] for r in previous}
    # Pick diverse shots first. Sort within passes to amortize seeks.
    with ThreadPoolExecutor(len(views) + 1) as pool:
        pos = 0
        while len(records) < quota and pos < len(ordered) and pos < quota * 3:
            subset = ordered[pos : pos + quota - len(records)]
            pos += len(subset)
            for window in windows(subset, t, zs, lookup):
                rr = [describe(h, shot, t, zs, lookup) for h in window]
                for r, frames in fetch(rr, views, pool):
                    item = extract_one(r, frames, uid)
                    if not item:
                        reject += 1
                        continue
                    crops, info = item
                    keypic = hashlib.sha256(crops["hq"].tobytes()).hexdigest()
                    if keypic in seen:
                        reject += 1
                        continue
                    seen.add(keypic)
                    for k, p in crops.items():
                        buf[k][len(records)] = p
                    records.append(dict(r, **info, fingerprint=keypic))
    if not records:
        raise ValueError("no eligible patches " + uid)
    commit(path, buf, len(records))
    metrics = dict(
        id=uid,
        split=split,
        n=len(records),
        prior=len(previous),
        quota=quota,
        shots=len({r["shot"] for r in previous + records}),
        rejected=reject,
        candidates=len(ordered),
        elapsed=round(time.monotonic() - start, 2),
        bytes=path.stat().st_size,
    )
    dataset.atomic(
        meta,
        dict(key=key, metrics=metrics, sha256=dataset.filehash(path), records=records),
    )
    return metrics
