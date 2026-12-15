"""Publish a local loss comparison with matched scene and checkpoint selectors."""

import json
from pathlib import Path

from .. import dataset
from .p3 import ROOT
from ..qa import require


def render(root):
    results = {}
    scenes = None
    for seed in (42, 43):
        folder = root / f"seed-{seed}"
        comparison = dataset.read(folder / "comparison.json")
        extra = dataset.read(folder / "diagnostics.json")
        clips = dataset.read(folder / "review/review.json")
        runs = {}
        for branch, run in comparison["runs"].items():
            item = run["benchmark"]
            review = clips["runs"][branch]
            require(
                item["sha256"]
                == extra[branch]["sha256"]
                == review["sha256"]
                == dataset.filehash(Path(item["path"])),
                "mixed artifacts",
            )
            info = [[v["id"], v["category"], v["reference"]] for v in review["clips"]]
            if scenes is None:
                scenes = info
            require(info == scenes, "inconsistent scenes")
            runs[branch] = {
                "steps": [
                    dict(
                        step=v["step"],
                        psnr=v["macro_psnr"],
                        **{
                            k: v["overall"][k]
                            for k in ("ssim", "edge_mae", "chroma_mae", "delta_mae", "shift_mae")
                        },
                    )
                    for v in run.get("checkpoints", [item])
                ],
                "best": run.get("top", item)["step"],
                "diagnostics": extra[branch]["overall"],
            }
        results[str(seed)] = {"runs": runs, "contrasts": comparison["contrasts"]}
    choice = dataset.read(root / "selected.json")
    data = {"scenes": scenes, "results": results, "choice": choice["decision"]["summary"]}
    template = Path(__file__).with_suffix(".html").read_text()
    (root / "index.html").write_text(
        template.replace("__DATA__", json.dumps(data).replace("<", "\\u003c"))
    )


if __name__ == "__main__":
    render(ROOT)
