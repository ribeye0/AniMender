"""Build D1 or D2 with bounded episode parallelism, using the P0 shard format and checks."""

import argparse
import fcntl
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path

import cv2

from . import d1_crops, d2_pairs, dataset
from .patch_qa import PROFILES, approve, verify
from .prepare import build
from .temporal_review import check_reviews

PILOT = {
    "train": [
        "oregairu_s01e01",
        "re_zero_shin_henshuu_ban_s01e02",
        "fate_hf3_movie",
        "prisma_illya_s04e11",
    ],
    "val": ["aru_majo_ga_shinu_made_s01e01", "katsute_mahou_shoujo_s01e01"],
}
CONFIGS = {
    s: {"samples": n, "burst": b, "seed": 42, "batch_size": 8, "per_part": False}
    for s, (n, b) in PROFILES["d1"].items()
}


D2_CONFIGS = {s: dict(CONFIGS[s], samples=n, burst=b) for s, (n, b) in PROFILES["d2"].items()}
D2_RULES = Path("data/manifests/d2_crops.json")


def d2_source(rows, folder):
    key = dataset.require_seal(folder, ["train", "val"])
    selection = dataset.read(Path("runs/p3/selected.json"))
    if (
        selection["stage"] != "P3"
        or selection["dataset"] != key
        or dataset.read(folder / "approved.json")["profile"] != "d1"
    ):
        raise ValueError("D1 differs from P3")
    times = {
        r["id"]: dataset.shard_info(folder, r, CONFIGS["val"])["seconds"]
        for r in rows
        if r["split"] == "val"
    }
    return times, {r["id"]: times.get(r["id"], 60.0) for r in rows}


def measure(rows, folder):
    dataset.require_seal(folder, ["train", "val"], partial=True)
    by_id = {r["id"]: r for r in rows}
    times = {
        uid: dataset.shard_info(folder, by_id[uid], CONFIGS[split])["seconds"]
        for split, ids in PILOT.items()
        for uid in ids
    }

    def estimate(row):
        if row["split"] == "val":
            return times[next(i for i in PILOT["val"] if by_id[i]["series_id"] == row["series_id"])]
        if row["id"] in times:
            return times[row["id"]]
        if len(row["lq_paths"]) > 1:
            return times[PILOT["train"][1]]
        if row["series_id"] == "prisma_illya":
            return times[PILOT["train"][3]]
        return times[PILOT["train"][0]]

    return times, {r["id"]: estimate(r) for r in rows}


def one(row, folder, pilot, version, configs=CONFIGS, rules_path=d1_crops.RULES):
    cv2.setNumThreads(2)
    uid = row["id"]
    cfg = configs[row["split"]]
    # Each worker owns one isolated temporary build. Publish only validated outputs.
    with tempfile.TemporaryDirectory(prefix=".building-", dir=folder) as tmp:
        work = Path(tmp)
        if pilot:
            dataset.shard_info(pilot, row, cfg)
            for suffix in (".json", ".npy"):
                shutil.copyfile(pilot / (uid + suffix), work / (uid + suffix))
        else:
            dataset.build_all([row], work, cfg, build, retries=1)
            if dataset.read(work / "plan.json")["version"] != version:
                raise ValueError("worker version mismatch")
        d1_crops.recrop(work, row, cfg, dataset.read(rules_path).get(uid, []))
        if rules_path == D2_RULES:
            d2_pairs.apply(work, row, cfg, dataset.read(d2_pairs.RULES).get(uid, []))
        meta = dataset.shard_info(work, row, cfg)
        verify(row, work, cfg)
        for suffix in (".npy", ".json"):
            (work / (uid + suffix)).replace(folder / (uid + suffix))
        return meta["seconds"]


def run(folder, pilot, output, workers, profile="d1"):
    # Prevent temporal review or re-alignment from changing indices mid-build.
    with Path("data/alignment/.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        check_reviews()
        build_dataset(folder, pilot, output, workers, profile)


def build_dataset(folder, pilot, output, workers, profile="d1"):
    configs, rules_path, estimate = (
        (D2_CONFIGS, D2_RULES, d2_source) if profile == "d2" else (CONFIGS, d1_crops.RULES, measure)
    )
    if folder.resolve() == pilot.resolve():
        raise ValueError("source and target must be separate")
    rows = [r for r in dataset.rows() if r["split"] in configs]
    if [sum(r["split"] == s for r in rows) for s in configs] != [162, 24]:
        raise ValueError("unexpected dataset split sizes")
    output.mkdir(parents=True, exist_ok=True)
    with dataset.lock(pilot, shared=True), dataset.lock(folder):
        times, cost = estimate(rows, pilot)
        if workers < 1:
            raise ValueError("positive workers required")
        plan = {"version": dataset.version(), "configs": configs}
        target = folder / "plan.json"
        if target.exists():
            if dataset.read(target) != plan:
                raise ValueError("incompatible dataset; choose a new directory")
        elif any(folder.glob("*.npy")):
            raise ValueError("unversioned dataset")
        else:
            dataset.atomic(target, plan)
        extra = {p.stem for p in folder.glob("*.npy")} - set(cost)
        if extra:
            raise ValueError(f"unexpected shards {extra}")
        progress = {
            "started": datetime.now(UTC).isoformat(),
            "total": len(rows),
            "workers": workers,
            "pilot_s": times,
            "serial_estimate_s": sum(cost.values()),
            "completed": {},
            "reused": [],
            "failed": {},
        }
        rules = dataset.read(rules_path)
        pairs = dataset.read(d2_pairs.RULES) if profile == "d2" else {}
        reviewed = set(rules) | set(pairs)
        if not reviewed <= set(cost) or (profile == "d2" and reviewed & set(times)):
            raise ValueError("unknown crop review")
        pending = []
        recrop_only = set()
        for row in rows:
            uid = row["id"]
            try:
                meta = dataset.shard_info(folder, row, configs[row["split"]])
                if uid in reviewed and not meta.get("crop_review") and not meta.get("pair_review"):
                    recrop_only.add(uid)
                d1_crops.verify_crops(folder, uid, meta, rules.get(uid, []))
                if pairs.get(uid, []) != meta.get("pair_review", []):
                    raise ValueError("D2 pair review changed")
            except (FileNotFoundError, ValueError, EOFError, KeyError):
                pending.append(row)
            else:
                progress["reused"].append(uid)
                progress["completed"][uid] = meta["seconds"]
        if pending:
            (folder / "approved.json").unlink(missing_ok=True)
        progress["from_pilot"] = [r["id"] for r in pending if r["id"] in times]
        progress["recrop_only"] = sorted(recrop_only)
        pending.sort(key=lambda r: (r["id"] not in times, r["split"] == "train"))
        todo = {r["id"]: cost[r["id"]] for r in pending if r["id"] not in times}
        initial = sum(todo.values())
        start = time.monotonic()

        def update():
            elapsed = time.monotonic() - start
            remaining = sum(todo.values())
            progress.update(
                elapsed_s=round(elapsed, 2),
                remaining=len(rows) - len(progress["completed"]) - len(progress["failed"]),
                eta_s=round(elapsed * remaining / (initial - remaining))
                if initial > remaining
                else None,
            )
            dataset.atomic(folder / "progress.json", progress)

        update()
        print("pilot seconds", times, "serial estimate", initial, flush=True)
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            jobs = {
                pool.submit(
                    one,
                    r,
                    folder,
                    folder if r["id"] in recrop_only else pilot if r["id"] in times else None,
                    plan["version"],
                    configs,
                    rules_path,
                ): r["id"]
                for r in pending
            }
            for future in as_completed(jobs):
                uid = jobs[future]
                try:
                    progress["completed"][uid] = future.result()
                except Exception as exc:  # noqa: BLE001 - record worker failures and finish other episodes
                    progress["failed"][uid] = repr(exc)
                    print(uid, repr(exc), flush=True)
                todo.pop(uid, None)
                update()
                print(len(progress["completed"]), uid, progress["eta_s"], flush=True)
        if dataset.read(rules_path) != rules:
            raise RuntimeError("crop rules changed during build")
        if profile == "d2":
            if dataset.read(d2_pairs.RULES) != pairs:
                raise RuntimeError("pair rules changed during build")
            for uid in times:
                if dataset.filehash(folder / (uid + ".npy")) != dataset.filehash(
                    pilot / (uid + ".npy")
                ):
                    raise ValueError("validation differs from D1 " + uid)
        if progress["failed"]:
            raise RuntimeError(f"see {folder}/progress.json")
    print(approve(folder, output, ["train", "val"], profile=profile), flush=True)
    with dataset.lock(folder, shared=True):
        key = dataset.require_seal(folder, ["train", "val"])
        dataset.atomic(
            output / "build.json",
            {
                "dataset": key,
                "progress": progress,
                "including_qa_s": round(time.monotonic() - start, 2),
            },
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("data/qa/v1-d1"))
    ap.add_argument("--folder", type=Path, default=Path("data/patches/v1-d1"))
    ap.add_argument("--pilot", type=Path, default=Path("data/qa/p1-pilot"))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("positive workers required")
    run(args.folder, args.pilot, args.output, args.workers)
