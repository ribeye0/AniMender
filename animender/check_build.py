"""Fault-inject a temporary copy of an approved train/val smoke dataset."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from . import dataset
from .patch_qa import approve
from .prepare import build


def check(source):
    splits = ["train", "val"]
    key = dataset.require_seal(source, splits)
    rows = [r for r in dataset.rows() if r["split"] in splits]
    selected = [r for r in rows if r["split"] == "train" and len(r["lq_paths"]) == 1][:3]
    configs = dataset.read(source / "plan.json")["configs"]
    results = {}

    def reject(name, fn):
        try:
            fn()
        except (ValueError, FileNotFoundError) as e:
            results[name] = str(e)
        else:
            raise AssertionError("accepted " + name)

    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / "qa"
        shutil.copytree(source, folder)
        cfg = configs["train"]

        def validate():
            dataset.require_seal(folder, splits)

        def file(i):
            return folder / (selected[i]["id"] + ".npy")

        extra = folder / (next(r["id"] for r in dataset.rows() if r["split"] == "test") + ".npy")
        shutil.copyfile(file(0), extra)
        reject("test_contamination", validate)
        extra.unlink()
        reject("seed", lambda: dataset.build_all(selected, folder, dict(cfg, seed=123), build))
        table = dataset.read(folder / "plan.json")
        dataset.atomic(folder / "plan.json", dict(table, version={}))
        reject("stale_version", validate)
        dataset.atomic(folder / "plan.json", table)
        reject("quota", lambda: approve(folder, Path(tmp) / "q", splits, profile="d1"))
        # Reuse a complete copy after the failed QA invalidated its approval.
        shutil.copyfile(source / "approved.json", folder / "approved.json")
        file(1).unlink()
        reject("missing", validate)
        shutil.copyfile(source / file(1).name, file(1))
        with file(1).open("r+b") as f:
            f.truncate(128)
        reject("truncated", validate)
        file(2).unlink()
        untouched = file(0).stat().st_mtime_ns

        def interrupt(row, *a, **kw):
            if row == selected[2]:
                raise KeyboardInterrupt()
            build(row, *a, **kw)

        try:
            dataset.build_all(selected, folder, cfg, interrupt)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("interrupt not reached")
        reject("not_approved", validate)
        tries = []

        def transient(row, *a, **kw):
            tries.append(row["id"])
            if len(tries) == 1:
                raise RuntimeError("transient decode")
            build(row, *a, **kw)

        stats = dataset.build_all(selected, folder, cfg, transient, retries=1)
        if len(stats["reused"]) != 2 or len(tries) != 2 or untouched != file(0).stat().st_mtime_ns:
            raise AssertionError("wrong retry or reuse count")
        approve(folder, Path(tmp) / "q", splits)
        if dataset.require_seal(folder, splits) != key:
            raise AssertionError("rebuilt data differs")
        results.update(reused=stats["reused"], tries=tries, identical_after_rebuild=key)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patches", type=Path, default=Path("data/qa/p0-smoke"))
    ap.add_argument("--output", type=Path, default=Path("runs/p0/recovery.json"))
    args = ap.parse_args()
    cv2.setNumThreads(2)
    result = check(args.patches)
    dataset.atomic(args.output, result)
    print(result)
