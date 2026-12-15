"""P9 integrity gate and portable, read-only shard inventory."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib, math
from pathlib import Path

import numpy as np
from . import dataset
from .alignment.fingerprints import cache_key, sources
from .sr_geometry import SIDES, project
from .sr_sources import BASE, MAN, TIMING, index, signature, thumb_path, plan_stages
from .sr_data import (
    COUNTS,
    ORDER,
    native_dtype,
    preceding,
    folder,
    fetch,
    extract_one,
    describe,
    direct,
    source_version,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def selection_for(rows):
    x = dataset.read(BASE / "selection.json")
    require(x["stages"] == plan_stages(rows), "membership changed")
    for f, h in x["sources"].items():
        require(dataset.filehash(MAN / f) == h, "source manifest changed")
    require(
        dataset.filehash(BASE / "colors.json") == x["colors"], "color audit changed"
    )
    return x


def checked_file(path, n, dtype, expected):
    require(
        not path.is_symlink() and dataset.filehash(path) == expected,
        "corrupt shard " + str(path),
    )
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    require(
        data.dtype == dtype
        and data.shape == (n,)
        and data.offset + data.nbytes == path.stat().st_size,
        "shape or size mismatch",
    )
    return data


def restore(row):
    return dict(row, streams={int(s): v for s, v in row["streams"].items()})


def safety_mask(hh, f, bank, views, lookup):
    """Screen both frames, including full-frame flashes invisible in a small crop."""
    unsafe = (signature(f[hh + 1]) @ bank.T).max(1) >= 0.984
    for s, r in views.items():
        positions = np.array([lookup[s][i] for i in hh])
        start = 0
        for p, limit in list(sources(r))[1:]:
            with np.load(
                TIMING / "cache" / (cache_key(p, limit, True) + ".npz")
            ) as cache:
                frames = cache["frames"]
            ix = np.flatnonzero(
                (positions >= start) & (positions < start + len(frames))
            )
            for k in [0, 1]:
                pixels = frames[positions[ix] - start + k].astype(np.int16)
                unsafe[ix] |= np.abs(pixels - f[hh[ix] + k]).mean(1) > 25
            start += len(frames)
    return unsafe


def check_episode(stage, uid, versions, selection):
    """Audit all positions against the independently loaded timing index and replay one."""
    views = versions if stage == "multi" else {540: versions[540]}
    dtype = native_dtype(views)
    ref = views[540]
    zs = {s: index(r) for s, r in views.items()}
    lookup = {s: direct(z) for s, z in zs.items()}
    with np.load(thumb_path(ref["hq_path"])) as data:
        t = data["pts"]
        f = data["frames"]
    cuts = np.r_[0, np.cumsum(np.abs(np.diff(f.astype(np.int16), axis=0)).mean(1) > 23)]
    bank = np.asarray(selection["book"]["descriptors"], np.float32)
    spans = [
        (cuts[c["first_hq"]], cuts[c["last_hq"]])
        for c in selection["book"]["clips"]
        if c["id"] == uid
    ]
    prior = []
    files = []
    metrics = []
    traces = []
    for tag in preceding(stage, uid, selection) + [stage]:
        d = folder(tag)
        meta = dataset.read(d / (uid + ".json"))
        n = meta["metrics"]["n"]
        limit = COUNTS[tag][int(ref["split"] == "val")] - len(prior)
        key = dataset.digest(
            dict(
                views=views,
                code=source_version(),
                stage=tag,
                quota=limit,
                selection=dataset.filehash(BASE / "selection.json"),
                prior=dataset.digest(prior),
                timing=[
                    dataset.filehash(TIMING / (r["id"] + ".npz"))
                    for r in views.values()
                ],
            )
        )
        require(
            key == meta["key"] and meta["metrics"]["split"] == ref["split"],
            "shard provenance changed",
        )
        require(0 < n <= limit and len(meta["records"]) == n, "record count")
        buf = checked_file(d / (uid + ".npy"), n, dtype, meta["sha256"])
        hh = np.array([x["h"] for x in meta["records"]])
        sig = signature(f[hh])
        unsafe = safety_mask(hh, f, bank, views, lookup)
        require((sig @ bank.T).max() < 0.984, "reserved image")
        for lo, hi in spans:
            require(not np.any((cuts[hh] >= lo) & (cuts[hh] <= hi)), "reserved shot")
        for j, entry in enumerate(meta["records"]):
            r = restore(entry)
            source = describe(r["h"], cuts, t, zs, lookup)
            require(
                all(r[k] == v for k, v in source.items()),
                "incorrect PTS, part, frame, or confidence",
            )
            require(
                hashlib.sha256(buf["hq"][j].tobytes()).hexdigest() == r["fingerprint"],
                "target pixels",
            )
            require(cuts[r["h"]] == cuts[r["h"] + 1], "cut")
            x, y = r["xy"]
            x0, y0, x1, y1 = r["valid_box"]
            require(
                x0 <= x <= x1 and y0 <= y <= y1 and x % 6 == y % 6 == 0, "unsafe grid"
            )
            anchor = r["fits"]["1080" if 1080 in views else "540"]
            center = project(np.array([x, y]) + 95.5, anchor)
            for s in views:
                m = r["views"][str(s)]
                fit = r["fits"][str(s)]
                loc = (center - project([959.5, 539.5], fit)) / fit["scale"] + [
                    960,
                    540,
                ]
                expected = np.rint(loc * s / 1080 - SIDES[s] / 2)
                require(
                    np.array_equal(expected, [m["x"], m["y"]]), "wrong crop coordinates"
                )
                require(
                    m["mae"] <= 0.045
                    and m["local"] <= 0.24
                    and max(m["change"]) <= 0.125
                    and abs(m["change"][0] - m["change"][1]) <= 0.025
                    and fit["after"] <= fit["before"]
                    and max(abs(fit["dx"]), abs(fit["dy"])) <= 8
                    and abs(fit["scale"] - 1) <= 0.01,
                    "invalid crop",
                )
            traces.append(
                (
                    tag,
                    j,
                    r["fingerprint"],
                    np.packbits(sig[j] > 0).tobytes().hex(),
                    r["shot"],
                    r["pts"][0],
                    bool(unsafe[j]),
                )
            )
        if tag == stage:
            j = int(key[:8], 16) % n
            with ThreadPoolExecutor(5) as pool:
                r, frames = next(fetch([restore(meta["records"][j])], views, pool))
                crops, _ = extract_one(r, frames, uid)
                require(
                    all(np.array_equal(crops[k], buf[k][j]) for k in dtype.names),
                    "replay mismatch",
                )
        files.append(
            dict(
                id=uid,
                stage=tag,
                split=ref["split"],
                family=ref["split_group"],
                n=n,
                sha256=meta["sha256"],
                metadata=dataset.filehash(d / (uid + ".json")),
            )
        )
        prior.extend(meta["records"])
        metrics.append(meta["metrics"])
    require(len({r["h"] for r in prior}) == len(prior), "repeated index")
    return (
        files,
        traces,
        dict(
            uid=uid,
            split=ref["split"],
            family=ref["split_group"],
            n=len(prior),
            shots=len({x["shot"] for x in prior}),
            duration_s=round(float(t[-1] - t[0]) / 1e6, 2),
            matched_s=round(
                len(set.intersection(*(set(v) for v in lookup.values())))
                * float(np.median(np.diff(t)))
                / 1e6,
                2,
            ),
            rejected=sum(m["rejected"] for m in metrics),
            mae=float(np.mean([r["views"]["540"]["mae"] for r in prior])),
            residual=[
                float(np.mean([r["fits"]["540"][k] for r in prior]))
                for k in ("before", "after")
            ],
            bytes=sum(m["bytes"] for m in metrics),
        ),
    )


def seal(stage, rows, selection, preview=False):
    ids = selection["stages"][stage]
    if preview:
        require(stage == "multi", "preview stage")
        ids = [u for u in ids if u in selection["stages"]["pilot"]]
    stats = []
    files = []
    seen = {}
    traces = {}
    root = folder(stage)
    actual = {p.stem for p in root.glob("*.npy")}
    require(
        set(ids) <= actual if preview else actual == set(ids),
        "incomplete or unexpected shards",
    )
    for uid in sorted(ids):
        episode, trace, stat = check_episode(stage, uid, rows[uid], selection)
        files.extend(episode)
        stats.append(stat)
        traces[uid] = trace
        for tag, j, pixel, sig, shot, t, blocked in trace:
            for key in (pixel, sig):
                prior = seen.setdefault(key, (uid, tag, j))
                if rows[prior[0]][540]["split"] != stat["split"] and key == pixel:
                    raise ValueError("identical crop across splits")
    # A descriptor collision does not prove identity. Conservatively exclude it across splits.
    cross = set()
    for uid, trace in traces.items():
        for tag, j, pixel, sig, shot, t, blocked in trace:
            if rows[seen[sig][0]][540]["split"] != rows[uid][540]["split"]:
                cross.add(sig)
    dropped = defaultdict(list)
    for uid, trace in traces.items():
        for tag, j, pixel, sig, shot, t, blocked in trace:
            if (
                blocked
                or sig in cross
                or any(seen[k] != (uid, tag, j) for k in (pixel, sig))
            ):
                dropped[uid, tag].append(j)
    counts = Counter()
    for entry in files:
        entry["excluded"] = dropped[entry["id"], entry["stage"]]
        counts[entry["id"]] += entry["n"] - len(entry["excluded"])
    for stat in stats:
        stat["kept"] = counts[stat["uid"]]
        require(stat["kept"] > 0, "empty episode")
    families = Counter(s["family"] for s in stats if s["split"] == "train")
    norm = sum(map(math.sqrt, families.values()))
    result = dict(
        stage=stage,
        version=1,
        files=files,
        stats=stats,
        selection=dataset.filehash(BASE / "selection.json"),
        series_weights={k: math.sqrt(n) / norm for k, n in families.items()},
        cross_collisions=len(cross),
        kept=sum(counts.values()),
        excluded=sum(map(len, dropped.values())),
    )
    if preview:
        result["scope"] = "pilot"
    result["digest"] = dataset.digest(result)
    dest = root / ("preview.json" if preview else "seal.json")
    if dest.exists():
        require(dataset.read(dest) == result, "existing seal changed")
    else:
        dataset.atomic(dest, result)
    return result


def portable(root, stage, expected, preview=False):
    """Verify against an external trusted hash. Only relative paths enter the seal."""
    require(stage in ORDER and (not preview or stage == "multi"), "invalid stage")
    doc = dataset.read(
        Path(root) / stage / ("preview.json" if preview else "seal.json")
    )
    require((doc.get("scope") == "pilot") == preview, "wrong scope")
    checksum = doc.pop("digest")
    require(
        stage in ORDER
        and checksum == expected == dataset.digest(doc)
        and doc["stage"] == stage,
        "bad seal",
    )
    sizes = (360, 540, 720, 1080) if stage == "multi" else (540,)
    groups = {}
    for item in doc["files"]:
        uid = item["id"]
        tag = item["stage"]
        require(
            uid not in ("", ".", "..")
            and Path(uid).name == uid
            and tag in ORDER
            and item["split"] in ("train", "val"),
            "bad key",
        )
        require(
            groups.setdefault(item["family"], item["split"]) == item["split"],
            "split leak",
        )
        p = Path(root) / tag / (uid + ".npy")
        require(
            dataset.filehash(p.with_suffix(".json")) == item["metadata"],
            "metadata digest",
        )
        checked_file(p, item["n"], native_dtype(sizes), item["sha256"])
    return doc
