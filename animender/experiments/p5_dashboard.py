"""Standalone, offline test report. Never run inference while preparing the report."""

import json
from pathlib import Path

from .. import dataset as d
from .p5_accept import NATIVE, blind_evidence, decide
from .p5_lock import ROOT, TITLES, locked
from .p5_review import BALLOT, verify
from .p5_scenes import scenes
from .p5_score import REPORT


def build():
    decision = decide()
    clips = scenes()
    blind_evidence(locked(), clips)
    package = ROOT / (decision["release"] + ".zip")
    released = decision["status"] == "accepted_x1"
    if released:
        require_hash = package.with_suffix(".zip.sha256").read_text().split()[0]
        if d.filehash(package) != require_hash:
            raise ValueError("ZIP changed")
    review = verify(BALLOT.read_bytes()) if BALLOT.is_file() else None
    details = dict(
        review=review and review["counts"],
        titles=TITLES,
        score=d.read(REPORT),
        native=d.read(NATIVE / "results.json"),
        released=released,
        clips=[{k: c[k] for k in ("description", "start_us", "id", "category")} for c in clips],
    )
    html = Path(__file__).with_suffix(".html").read_text()
    (ROOT / "index.html").write_text(
        html.replace("__DATA__", json.dumps(details, allow_nan=False).replace("<", "\\u003c"))
    )


if __name__ == "__main__":
    build()
