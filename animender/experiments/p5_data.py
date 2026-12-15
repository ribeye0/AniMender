"""Build isolated test shards without training-only crop or timing substitutions."""

import fcntl
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import cv2

from .. import d1_qa, patch_qa, prepare
from .. import dataset as d
from .p5_lock import CONFIG, DATA, QA, ROOT, locked, once, rows
from ..qa import require
from ..temporal_review import check_reviews


def build(row):
    cv2.setNumThreads(2)
    uid = row["id"]
    cfg = CONFIG["test"]
    if (DATA / (uid + ".json")).exists():
        d.shard_info(DATA, row, cfg)
        return uid
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        folder = Path(tmp)
        d.build_all([row], folder, cfg, prepare.build)
        patch_qa.verify(row, folder, cfg)
        for ext in (".npy", ".json"):
            (folder / (uid + ext)).replace(DATA / (uid + ext))
    return uid


def run():
    spec = locked()
    check_reviews()
    test = rows()
    with d.lock(DATA):
        once(DATA / "plan.json", dict(version=spec["spec"]["version"], configs=CONFIG))
        with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as pool:
            for i, f in enumerate(as_completed([pool.submit(build, r) for r in test]), 1):
                print(i, f.result(), flush=True)
    summary = patch_qa.approve(DATA, QA, ["test"], profile="test")
    print(summary)
    with d.lock(DATA, shared=True):
        key = d.require_seal(DATA, ["test"])
        seen, episodes, samples = {}, [], []
        for row in test:
            ep, items = d1_qa.audit(row, DATA, seen, CONFIG)
            samples.extend(items)
            episodes.append(ep)
        result = d1_qa.stats(episodes, samples, CONFIG)
        require(
            result["test"]["samples"] == 1600 and result["test"]["episodes"] == 25, "wrong quota"
        )
        d1_qa.preview(DATA, QA / "review", d1_qa.queue(samples), "test")
        once(
            QA / "audit.json",
            dict(
                dataset=key,
                summary=result,
                episodes=episodes,
                samples=json.loads(json.dumps(samples)),
            ),
        )
        once(ROOT / "inventory.json", d.inventory(DATA, test))
        print(key, result)


if __name__ == "__main__":
    with d.lock(QA), Path("data/alignment/.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        run()
