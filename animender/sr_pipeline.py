"""Build and verify independent P9 stages on the local, frozen source catalog."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json

from . import dataset
from .alignment.align import process
from .sr_sources import BASE, TIMING, catalog
from .sr_data import ORDER, COUNTS, build, folder, check_space, native_dtype, preceding
from .sr_qa import selection_for, portable, seal, require


def align_one(row):
    check_space(TIMING, 100 * 2**20)
    result = process(row, TIMING, True)
    return {
        k: result[k]
        for k in ("id", "split", "matched", "coverage", "inferred", "unresolved", "key")
    }


def align(rows, selection, stage, jobs):
    ids = selection["stages"][stage] if stage else list(rows)

    def rank(r):
        uid = r["source_id"]
        return (
            next(
                (i for i, t in enumerate(ORDER) if uid in selection["stages"][t]),
                len(ORDER),
            ),
            (540, 1080, 720, 360).index(r["resolution"]),
            r["split"] != "val",
            r["hq_duration_s"],
        )

    targets = sorted((r for uid in ids for r in rows[uid].values()), key=rank)
    with dataset.lock(TIMING), ProcessPoolExecutor(jobs) as pool:
        for result in pool.map(align_one, targets):
            print(json.dumps(result), flush=True)


def verify_prior(stage, selection):
    if stage == "pilot":
        return
    prev = "pilot" if stage in ("screen", "multi") else "screen"
    doc = dataset.read(folder(prev) / "seal.json")
    require(
        doc["selection"] == dataset.filehash(BASE / "selection.json"),
        "different selection",
    )
    require(
        {x["uid"] for x in doc["stats"]} == set(selection["stages"][prev]),
        "wrong prior membership",
    )
    portable(folder(prev).parent, prev, doc["digest"])


def budget(stage, ids, rows, selection, jobs):
    """Upper bound for outstanding pixels, metadata and concurrent temporary files."""
    dtype = native_dtype((360, 540, 720, 1080) if stage == "multi" else (540,))
    pending = []
    for uid in ids:
        done = 0
        for tag in preceding(stage, uid, selection) + [stage]:
            path = folder(tag) / (uid + ".json")
            if path.exists():
                n = dataset.read(path)["metrics"]["n"]
                if tag == stage:
                    done = COUNTS[stage][int(rows[uid][540]["split"] == "val")]
                else:
                    done += n
        pending.append(
            max(0, COUNTS[stage][int(rows[uid][540]["split"] == "val")] - done)
        )
    estimate = (
        sum(pending) * (dtype.itemsize + 16384)
        + sum(sorted(pending, reverse=True)[:jobs]) * dtype.itemsize
    )
    check_space(BASE, estimate)
    return estimate


def run(stage, rows, selection, jobs, subset=False):
    verify_prior(stage, selection)
    ids = selection["stages"][stage]
    if subset:
        require(stage == "multi", "preview only applies to four-view data")
        ids = [i for i in ids if i in selection["stages"]["pilot"]]
    require(
        all(
            (TIMING / (row["id"] + ".npz")).exists()
            for uid in ids
            for s, row in rows[uid].items()
            if stage == "multi" or s == 540
        ),
        "align this stage first",
    )
    with dataset.lock(folder(stage)):
        print(
            "Outstanding stage bytes",
            budget(stage, ids, rows, selection, jobs),
            flush=True,
        )
        with ProcessPoolExecutor(jobs) as pool:
            work = [pool.submit(build, uid, rows, stage, selection) for uid in ids]
            for f in as_completed(work):
                print(json.dumps(f.result()), flush=True)
        doc = seal(stage, rows, selection, preview=subset)
        portable(folder(stage).parent, stage, doc["digest"], preview=subset)
        if subset:
            dataset.atomic(BASE / "multi-preview.json", doc["stats"])
        budget(stage, ids, rows, selection, jobs)
        print(stage, doc["digest"], doc["kept"], doc["excluded"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["align", "build", "verify", "preview"])
    parser.add_argument("--stage", choices=ORDER)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--root", type=Path, default=BASE / "shards")
    parser.add_argument("--digest")
    parser.add_argument(
        "--preview", action="store_true", help="verify the four-view pilot only"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    if args.action == "verify":
        if not args.digest or not args.stage:
            parser.error("specify stage and trusted digest")
        print(
            portable(args.root, args.stage, args.digest, preview=args.preview)["kept"]
        )
        return
    rows = catalog()
    sel = selection_for(rows)
    if args.action == "align":
        align(rows, sel, args.stage, args.jobs)
    elif args.action == "preview":
        if args.stage:
            parser.error(
                "preview automatically selects the pilot four-view intersection"
            )
        run("multi", rows, sel, args.jobs, True)
    elif args.stage:
        run(args.stage, rows, sel, args.jobs)
    else:
        parser.error("specify a build stage")


if __name__ == "__main__":
    main()
