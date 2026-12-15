"""Versioned patch builds. The QA seal is published only after every shard passes."""

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from animender.alignment.align import alignment_key

from .color import probe, resolve

MANIFEST = Path("data/manifests/pairs.json")
SCHEMA = 2


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def filehash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def atomic(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        try:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
            Path(f.name).replace(path)
        finally:
            Path(f.name).unlink(missing_ok=True)


@contextmanager
def lock(folder, shared=False):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".build.lock").open("a") as f:
        fcntl.flock(f, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        yield


def rows():
    data = read(MANIFEST)["pairs"]
    series = {}
    if not data or len({r["id"] for r in data}) != len(data):
        raise ValueError("empty or duplicate manifest")
    seen = set()
    for r in data:
        if series.setdefault(r["series_id"], r["split"]) != r["split"]:
            raise ValueError("series crosses splits")
        for p in [r["hq_path"], *r["lq_paths"]]:
            key = Path(p).resolve()
            if key in seen:
                raise ValueError(f"reused source {key}")
            seen.add(key)
    return data


def version():
    code = {
        p: filehash(Path("animender") / (p + ".py"))
        for p in ("prepare", "decode", "color", "spatial", "dataset", "cuts")
    }
    for name in ["align", "fingerprints", "temporal"]:
        code["alignment/" + name] = filehash(Path("animender/alignment") / (name + ".py"))
    return dict(
        schema=SCHEMA,
        manifest=filehash(MANIFEST),
        code=code,
        ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        cv=cv2.__version__,
        numpy=np.__version__,
        python=sys.version.split()[0],
    )


def spec(row, config):
    uid = row["id"]
    path = Path("data/alignment") / (uid + ".npz")
    with np.load(path) as f:
        key = json.loads(f["metadata"].item())["key"]
    if key not in {alignment_key(row, c) for c in [True, False]}:
        raise ValueError(f"stale sources {uid}")
    return dict(
        id=uid,
        split=row["split"],
        config=config,
        key=key,
        index_sha256=filehash(path),
        count=config["samples"] * (len(row["lq_paths"]) if config["per_part"] else 1),
    )


def shard_info(folder, row, config):
    path = folder / (row["id"] + ".npy")
    meta = read(path.with_suffix(".json"))
    if meta["spec"] != spec(row, config) or meta["sha256"] != filehash(path):
        raise ValueError(f"shard mismatch {path}")
    a = np.load(path, mmap_mode="r")
    if a.shape != (meta["spec"]["count"],) or path.stat().st_size != a.offset + a.nbytes:
        raise ValueError(f"invalid length {path}")
    return meta


def inventory(folder, subset, partial=False):
    plan = read(folder / "plan.json")
    if plan["version"] != version():
        raise ValueError("source code, manifest or environment changed")
    expected = {r["id"] for r in subset}
    actual = {p.stem for p in folder.glob("*.npy")}
    if actual != expected:
        raise ValueError(f"missing={expected - actual}, unexpected={actual - expected}")
    configs = plan["configs"]
    if set(configs) != {r["split"] for r in subset}:
        raise ValueError("unexpected splits")
    info = {}
    for row in subset:
        entry = shard_info(folder, row, configs[row["split"]])
        info[row["id"]] = dict(sha256=entry["sha256"], spec=entry["spec"])
    return dict(plan=plan, shards=info, partial=partial)


def require_seal(folder, splits, partial=False):
    approved = read(folder / "approved.json")
    subset = [
        r for r in rows() if r["split"] in splits and (not partial or r["id"] in approved["ids"])
    ]
    if set(splits) != {r["split"] for r in subset}:
        raise ValueError("missing requested split")
    inv = inventory(folder, subset, partial)
    if (
        approved["dataset"] != digest(inv)
        or approved["partial"] != partial
        or set(approved["ids"]) != set(inv["shards"])
    ):
        raise ValueError("not approved for this selection")
    return approved["dataset"]


def build_all(subset, folder, config, builder, retries=1):
    with lock(folder):
        plan_file = folder / "plan.json"
        if not plan_file.exists() and any(folder.glob("*.npy")):
            raise ValueError("unversioned output, choose a new directory")
        current = version()
        plan = read(plan_file) if plan_file.exists() else dict(version=current, configs={})
        if plan["version"] != current:
            raise ValueError("version changed, choose a new directory")
        for row in subset:
            if plan["configs"].setdefault(row["split"], config) != config:
                raise ValueError("configuration changed, choose a new directory")
        if not plan_file.exists() or plan != read(plan_file):
            (folder / "approved.json").unlink(missing_ok=True)
            atomic(plan_file, plan)
        splits = sorted({row["split"] for row in subset})
        progress = dict(
            splits=splits,
            total=len(subset),
            complete=[],
            failed={},
            reused=[],
            current=None,
            seconds=0,
            eta_s=None,
        )
        start = time.monotonic()

        def update():
            progress["seconds"] = round(time.monotonic() - start, 3)
            n = len(progress["complete"]) + len(progress["failed"])
            progress["eta_s"] = round(progress["seconds"] * (len(subset) - n) / n, 1) if n else None
            atomic(folder / "progress.json", progress)
            atomic(folder / ("progress-" + "-".join(splits) + ".json"), progress)

        for row in subset:
            uid = row["id"]
            progress["current"] = uid
            update()
            path = folder / (uid + ".npy")
            meta_path = path.with_suffix(".json")
            try:
                shard_info(folder, row, config)
            except (ValueError, KeyError, FileNotFoundError, EOFError):
                (folder / "approved.json").unlink(missing_ok=True)
                t = time.monotonic()
                for attempt in range(retries + 1):
                    try:
                        source = spec(row, config)
                        colors = [resolve(probe(p)) for p in [*row["lq_paths"], row["hq_path"]]]
                        builder(row, folder, **config)
                        if spec(row, config) != source:
                            raise ValueError("input changed during build")
                        atomic(
                            meta_path,
                            dict(
                                spec=source,
                                sha256=filehash(path),
                                color=colors,
                                seconds=round(time.monotonic() - t, 3),
                                attempts=attempt + 1,
                            ),
                        )
                        shard_info(folder, row, config)
                        break
                    except Exception as exc:
                        if attempt == retries:
                            progress["failed"][uid] = str(exc)
                            print(uid, exc, file=sys.stderr, flush=True)
            else:
                progress["reused"].append(uid)
            if uid not in progress["failed"]:
                progress["complete"].append(uid)
            progress["current"] = None
            update()
        if version() != current:
            (folder / "approved.json").unlink(missing_ok=True)
            raise ValueError("version changed during build")
        if progress["failed"]:
            raise RuntimeError(f"see {folder}/progress.json")
        return progress
