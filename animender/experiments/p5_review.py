"""Decode one completed P5 ballot against the original presentation, without rerunning inference."""

import argparse
import hashlib
import json
from pathlib import Path

from .. import dataset as d
from .p5_lock import CATEGORIES, ROOT, TITLES, once
from ..qa import require

FOLDER = ROOT / "reviews" / "round-1"
BALLOT = FOLDER / "original.json"
METHODS = ("fast", "artcnn", "off")
OPTIONS = (*METHODS, "平手", "無法判斷")


def tally(ballot, clips, order):
    require(
        ballot["scenes"] == clips
        and ballot["id"] == d.digest([clips, order])
        and ballot.get("order", order) == order
        and len(ballot["votes"]) == len(clips) == len(order) == 12,
        "mismatched presentation or incomplete review",
    )
    counts = {t: dict.fromkeys(OPTIONS, 0) for t in TITLES}
    rows = []
    for i, (scene, columns, vote) in enumerate(zip(clips, order, ballot["votes"], strict=True)):
        title = list(TITLES)[i // 6]
        choice = vote["vote"]
        require(
            scene["id"].startswith(title + "_")
            and scene["category"] == CATEGORIES[i % 6]
            and sorted(columns) == sorted(METHODS)
            and choice in ("A", "B", "C", "平手", "無法判斷")
            and isinstance(vote["notes"], str),
            f"invalid clip or vote {i + 1}",
        )
        pick = columns["ABC".index(choice)] if choice in "ABC" else choice
        counts[title][pick] += 1
        rows.append(
            dict(
                number=i + 1,
                title=title,
                scene=scene["id"],
                category=scene["category"],
                choice=choice,
                pick=pick,
                notes=vote["notes"],
            )
        )
    winners = [
        m
        for m in METHODS
        if all(all(c[m] > c[other] for other in METHODS if other != m) for c in counts.values())
    ]
    return dict(
        id=ballot["id"],
        revealed=ballot["revealed"],
        counts=counts,
        total={k: sum(c[k] for c in counts.values()) for k in OPTIONS},
        preference=next(iter(winners), None),
        rows=rows,
    )


def verify(raw):
    lock = ROOT / "lock.json"
    require(
        d.filehash(lock) == d.read(ROOT / "decision.json")["evidence"][str(lock)], "lock changed"
    )
    clips = d.read(ROOT / "blind/clips.json")
    report = tally(json.loads(raw), clips, d.read(lock)["order"])
    for i, clip in enumerate(clips, 1):
        require(d.filehash(ROOT / f"blind/{i}.webm") == clip["media"], f"changed video {i}")
    report["sha256"] = hashlib.sha256(raw).hexdigest()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ballot", type=Path, nargs="?", default=BALLOT)
    raw = parser.parse_args().ballot.read_bytes()
    report = verify(raw)
    with d.lock(FOLDER):
        if BALLOT.exists():
            require(BALLOT.read_bytes() == raw, "first ballot already archived")
        else:
            BALLOT.write_bytes(raw)
        once(FOLDER / "summary.json", report)
    print(report["counts"], report["total"], report["preference"])
