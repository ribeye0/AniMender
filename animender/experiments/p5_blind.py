"""Use independent 4K renders and the P4 lossless comparison format on the locked test scenes."""

import argparse
import json
from pathlib import Path

from .. import dataset as d
from .p4_blind import LABELS, NAMES, combine, source
from .p4_video import ART
from .p5_lock import ROOT, TITLES, locked, once
from .p5_scenes import scenes
from ..qa import require

OUT = ROOT / "blind"


def render(stage):
    spec = locked()
    selected = spec["spec"]["model"]
    order = spec["order"]
    clips = scenes()
    regions = [c["region"] for c in clips]
    shaders = dict(off=None, artcnn=ART, fast=Path(selected["shader"]))
    if stage == "final":
        from .p5_score import scored

        scored()
    records = []
    if (OUT / "clips.json").exists():
        records = d.read(OUT / "clips.json")
        require(
            len(records) == len(clips)
            and all(
                r["media"] == d.filehash(OUT / f"{i}.webm")
                and (r["id"], r["category"]) == (c["id"], c["category"])
                for i, (r, c) in enumerate(zip(records, clips, strict=True), 1)
            ),
            "stale 4K clips",
        )
        clips = []
    for i, c in enumerate(clips, 1):
        folder = OUT / "raw" / str(i)
        for name in NAMES[:2] if stage == "references" else NAMES:
            rec = source(i, c, name, shaders[name], folder, regions)
            require(rec["gpu"] == selected["gpu"], "different GPU")
            print(i, c["id"], name, flush=True)
        if stage == "final":
            item = combine(i, c, folder, order[i - 1], regions, OUT)
            records.append(item)
    if stage == "final":
        once(OUT / "clips.json", records)
        template = (
            Path("animender/experiments/p4_blind.html")
            .read_text()
            .replace("P4", "P5")
            .replace("驗證作品", "獨立測試作品")
        )
        meta = dict(
            scenes=records,
            order=order,
            labels=LABELS,
            titles=list(TITLES.values()),
            id=d.digest([records, order]),
        )
        (OUT / "index.html").write_text(
            template.replace("__DATA__", json.dumps(meta).replace("<", "\\u003c"))
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["references", "final"])
    with d.lock(OUT):
        render(parser.parse_args().stage)
