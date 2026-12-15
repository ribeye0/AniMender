"""One sealed evaluation through the original test entry point. Never re-run to change a score."""

import math
import subprocess
import sys

from .. import dataset as d
from .p5_lock import DATA, QA, ROOT, SELECTION, TITLES, locked, once, rows
from .p5_scenes import FROZEN, scenes
from ..qa import require

SCORE = ROOT / "score"
REPORT = SCORE / "0-ema-step-020000.json"
REVIEW = QA / "reviewed.json"


def evidence():
    spec = locked()
    require(len(scenes()) == 12, "missing scenes")
    with d.lock(DATA, shared=True):
        approved = d.read(DATA / "approved.json")
        key = d.require_seal(DATA, ["test"])
        inv = d.read(ROOT / "inventory.json")
        audit = d.read(QA / "audit.json")
        require(
            d.digest(inv) == audit["dataset"] == key
            and approved["profile"] == "test"
            and inv["plan"]["configs"] == spec["spec"]["config"]
            and len(audit["samples"]) == approved["summary"]["samples"] == 1600
            and len(approved["ids"]) == 25,
            "bad QA",
        )
    return dict(
        dataset=key,
        lock=d.digest(spec),
        scenes=d.filehash(FROZEN),
        audit=d.filehash(QA / "audit.json"),
    )


def check_report(report, evidence, selected, test):
    require(
        report["dataset"] == evidence["dataset"]
        and report["split"] == "test"
        and report["checkpoint"] == selected["checkpoints"][0],
        "different test",
    )
    ep = report["episodes"]
    require(
        set(ep) == {r["id"] for r in test}
        and all(v["n"] == 64 for v in ep.values())
        and set(report["series"]) == set(TITLES)
        and report["overall"]["n"] == 1600
        and sum(v["n"] for v in report["by_cut"].values()) == 1600,
        "incomplete test",
    )
    for k, row in [*report["series"].items(), (None, report["overall"])]:
        group = [ep[r["id"]] for r in test if k is None or r["series_id"] == k]
        require(row["n"] == len(group) * 64, "wrong title quota")
        for field in ("psnr", "lq_psnr"):
            recomputed = -10 * math.log10(sum(10 ** (-e[field] / 10) for e in group) / len(group))
            require(abs(row[field] - recomputed) < 1e-8, "inconsistent PSNR")
        require(abs(row["gain_db"] - (row["psnr"] - row["lq_psnr"])) < 1e-9, "gain mismatch")
    require(
        abs(report["macro_psnr"] - sum(v["psnr"] for v in report["series"].values()) / 2) < 1e-9,
        "macro mismatch",
    )


def scored():
    info = evidence()
    review = d.read(REVIEW)
    require(
        review["evidence"] == info and review["ok"] is True and review["notes"].strip(),
        "review missing",
    )
    require(
        d.read(SCORE / "started.json") == dict(**info, review=d.filehash(REVIEW)), "different run"
    )
    result = d.read(REPORT)
    check_report(result, info, d.read(SELECTION), rows())
    audit = d.read(QA / "audit.json")["summary"]["test"]
    require(
        result["direct"]["n"] == 1600 - audit["inferred"]
        and result["overall"]["motion_n"] == audit["cuts"]["0"],
        "incorrect subsets",
    )
    require(
        d.read(SCORE / "done.json")
        == {"json": d.filehash(REPORT), "csv": d.filehash(REPORT.with_suffix(".csv"))},
        "score changed",
    )
    return result


def run():
    info = evidence()
    review = d.read(REVIEW)
    require(
        review["evidence"] == info and review["ok"] is True and review["notes"].strip(),
        "not reviewed",
    )
    if (SCORE / "done.json").exists():
        return scored()
    require(
        not (SCORE / "started.json").exists() and not REPORT.exists(),
        "existing attempt, inspect before proceeding",
    )
    selected = d.read(SELECTION)
    once(SCORE / "started.json", dict(**info, review=d.filehash(REVIEW)))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "animender.evaluate",
            "--patches",
            str(DATA),
            "--split",
            "test",
            "--selection",
            str(SELECTION),
            "--output",
            str(SCORE),
            selected["checkpoint"],
        ],
        check=True,
    )
    once(
        SCORE / "done.json",
        dict(json=d.filehash(REPORT), csv=d.filehash(REPORT.with_suffix(".csv"))),
    )
    return scored()


if __name__ == "__main__":
    with d.lock(SCORE):
        report = run()
        print("macro", report["macro_psnr"])
        for k, v in report["series"].items():
            print(k, v["psnr"], v["gain_db"])
