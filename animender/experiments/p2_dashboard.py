"""Render a local interactive report from verified P2 artifacts."""

import argparse
import json
from pathlib import Path

from .. import dataset


def render(root):
    seed = dataset.read(root / "seed-42/comparison.json")
    player = dataset.read(root / "native/results.json")
    clips = dataset.read(root / "clips/index.json")
    selection = dataset.read(root / "selected.json") if (root / "selected.json").exists() else None
    meta = {
        "curves": {},
        "gpu": {},
        "selected": selection and selection["model"],
        "clips": [[c["id"], c["region"][2]] for c in clips["clips"]],
        "repeat": {},
    }
    for name, run in seed["runs"].items():
        bench = run["benchmark"]
        check = player["checks"][name]
        perf = player["playback"][name]
        if check["checkpoint"] != bench["sha256"]:
            raise ValueError("mpv checkpoint mismatch")
        meta["curves"][name] = [
            {"step": e["step"], "values": [e["gain_db"], *e["gains"]]} for e in run["checkpoints"]
        ]
        meta["gpu"][name] = [perf["p95_ms"], perf["dropped"], bench["step"], bench["macro_psnr"]]
    if selection:
        meta["repeat"] = {k: v["macro_psnr"] for k, v in selection.get("replication", {}).items()}
    html = Path(__file__).with_suffix(".html").read_text()
    (root / "index.html").write_text(
        html.replace("__DATA__", json.dumps(meta).replace("<", "\\u003c"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/p2"))
    render(parser.parse_args().root)
