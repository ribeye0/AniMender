"""Pin the P4 release candidate and test inputs before constructing any test shard."""

import secrets
import subprocess
from collections import Counter
from pathlib import Path

import torch

from .. import dataset as d
from .p4_blind import NAMES
from .p4_video import ART, OPTIONS
from ..qa import require

ROOT = Path("runs/p5")
P4 = Path("runs/p4")
DATA = Path("data/patches/v1-test")
QA = Path("data/qa/v1-test")
MANIFEST = Path("data/manifests/test_scenes.json")
SELECTION = P4 / "selected.json"
P4_HASH = "15e0e0a5ba13a4331c32f2658616729705edf43b44d125b57741bc74e1f50019"
CONFIG = {"test": dict(samples=64, burst=1, seed=42, batch_size=8, per_part=False)}
TITLES = {"majo_no_tabitabi": "魔女之旅", "engage_kiss": "契約之吻"}
CATEGORIES = ["detail", "hold", "motion", "pan", "shadow", "subtitles"]


def once(path, value):
    if path.exists():
        require(d.read(path) == value, "locked record changed: " + str(path))
    else:
        d.atomic(path, value)


def rows():
    all_rows = d.rows()
    test = [r for r in all_rows if r["split"] == "test"]
    require(
        Counter(r["split"] for r in all_rows) == {"train": 162, "val": 24, "test": 25}
        and Counter(r["series_id"] for r in test) == {"majo_no_tabitabi": 12, "engage_kiss": 13}
        and all(len(r["lq_paths"]) == 1 for r in test),
        "wrong split",
    )
    return test


def snapshot():
    require(d.filehash(SELECTION) == P4_HASH, "unexpected selection")
    s = d.read(SELECTION)
    require(
        s["status"] == "ready_for_p5"
        and all(s["gates"].values())
        and s["checkpoints"] == [d.filehash(Path(s["checkpoint"]))]
        and s["shader_sha256"] == d.filehash(Path(s["shader"])),
        "P4 artifacts changed",
    )
    for name, sha in s["reports"].items():
        require(d.filehash(P4 / name) == sha, "changed P4 evidence")
    clock = d.read(P4 / "clock/results.json")
    art = d.filehash(ART)
    require(
        len(clock["rows"]) == 21
        and all(
            r["gpu"] == s["gpu"]
            and r["shader_sha256"]
            == {"artcnn": art, "off": None, "fast": s["shader_sha256"]}[r["shader"]]
            and r["ok"]
            for r in clock["rows"]
        ),
        "playback gate",
    )
    require(
        subprocess.check_output(["mpv", "--version"], text=True).splitlines()[:3] == clock["mpv"],
        "mpv version",
    )
    files = [
        Path("animender/experiments" if k.startswith(("p4_", "p5_")) else "animender") / (k + ".py")
        for k in (
            "train",
            "model",
            "losses",
            "evaluate",
            "export",
            "scenes",
            "patch_qa",
            "d1_qa",
            "d1_sampling",
            "p4_video",
            "p4_native",
            "p4_blind",
            "p5_lock",
        )
    ]
    files += [
        Path("scripts/mpv/p4_capture.lua"),
        Path("animender/experiments/p4_blind.html"),
    ]
    return dict(
        stage="P5",
        selection=P4_HASH,
        checkpoints=s["checkpoints"],
        model=s,
        config=CONFIG,
        tools={str(f): d.filehash(f) for f in files},
        version=d.version(),
        torch=str(torch.__version__),
        mpv=clock["mpv"],
        options=OPTIONS,
        artcnn=art,
        inputs=[d.spec(r, CONFIG["test"]) for r in rows()],
    )


def locked():
    spec = d.read(ROOT / "lock.json")
    require(
        snapshot() == spec["spec"]
        and len(spec["order"]) == 12
        and all(sorted(r) == sorted(NAMES) for r in spec["order"]),
        "P5 lock mismatch",
    )
    return spec


if __name__ == "__main__":
    with d.lock(ROOT):
        if not (ROOT / "lock.json").exists():
            require(
                not any(DATA.glob("*.npy")) and not (ROOT / "score").exists(), "test already opened"
            )
            d.atomic(
                ROOT / "lock.json",
                dict(
                    spec=snapshot(),
                    order=[secrets.SystemRandom().sample(NAMES, 3) for _ in range(12)],
                ),
            )
        print("P5", d.digest(locked()))
