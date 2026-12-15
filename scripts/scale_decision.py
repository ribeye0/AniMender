"""Apply the per-title P12 PSNR gate to final EMA results. 4K review remains separate."""

import argparse
import math
from itertools import pairwise
from pathlib import Path

from animender import dataset
from animender.sr_qa import require
from animender.sr_scale import CONFIRM, SCREEN, VARIANT
from animender.sr_train import fixed_json


def contrast(base, candidate):
    require(
        set(base["titles"]) == set(candidate["titles"]) and len(base["titles"]) == 2,
        "titles",
    )
    for level in ("episodes", "titles"):
        for key in ("pairs", "family"):
            require(
                {k: v.get(key) for k, v in base[level].items()}
                == {k: v.get(key) for k, v in candidate[level].items()},
                "population mismatch",
            )
    deltas = {
        k: candidate["titles"][k]["psnr"] - v["psnr"] for k, v in base["titles"].items()
    }
    require(all(math.isfinite(d) for d in deltas.values()), "nonfinite score")
    episodes = [
        candidate["episodes"][k]["psnr"] - v["psnr"]
        for k, v in base["episodes"].items()
    ]
    return {
        "titles_db": deltas,
        "mean_db": sum(deltas.values()) / len(deltas),
        "better": sum(x > 0 for x in episodes),
        "worse": sum(x < 0 for x in episodes),
        "passes_title_gate": all(x > 0 for x in deltas.values()),
    }


def check(root):
    cfg = dataset.read(root / "experiment.json")
    steps = cfg["recipe"]["steps"]
    require(steps in (SCREEN, CONFIRM), "unexpected schedule")
    results = dataset.read(root / "proxy.json")
    arms = cfg["arms"]
    for arm in arms:
        folder = root / arm / VARIANT
        final = dataset.read(folder / "final.json")
        require(
            final["metrics"] == results[arm]
            and len(final["metrics"]["episodes"]) == 24
            and dataset.filehash(folder / f"ema-step-{steps:06}.pt")
            == final["checkpoint"],
            "unexpected end step",
        )
    comparisons = []
    for a, b in pairwise(arms):
        comparisons.append(
            {"control": a, "candidate": b, **contrast(results[a], results[b])}
        )
    report = {"steps": steps, "seed": cfg["recipe"]["seed"], "comparisons": comparisons}
    fixed_json(root / "title-gate.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(check(parser.parse_args().out))
