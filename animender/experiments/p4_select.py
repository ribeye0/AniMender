"""Select the visual candidate and reconcile full-frame, speed and validation evidence."""

import argparse
import json
from pathlib import Path

import numpy as np

from .. import dataset
from .p4 import P3, provenance, temporal_gate
from .p4_clock import analyze
from .p4_video import ART, ROOT
from .p4_video import clips as validation_clips
from ..qa import require

SHADER = ROOT / "AniMender-Fast.glsl"


def write_once(path, value):
    if path.exists():
        require(dataset.read(path) == value, "different locked record " + str(path))
    else:
        dataset.atomic(path, value)


def candidate():
    comparison = dataset.read(ROOT / "comparison.json")
    review = dataset.read(ROOT / "visual.json")
    require(
        comparison["dataset"] == provenance() and comparison["p3"] == dataset.filehash(P3),
        "source mismatch",
    )
    clips = dataset.read(ROOT / "review/review.json")
    diagnostics = dataset.read(ROOT / "diagnostics.json")
    require(
        review["comparison"] == dataset.filehash(ROOT / "comparison.json")
        and review["clips"] == dataset.filehash(ROOT / "review/review.json"),
        "stale review",
    )
    entries = {name: run["benchmark"] for name, run in comparison["runs"].items()}
    for name, row in entries.items():
        record = clips["runs"][name]
        require(
            row["sha256"]
            == record["sha256"]
            == diagnostics[name]["sha256"]
            == dataset.filehash(Path(row["path"]))
            and len(record["clips"]) == 12
            and all(c["frames"] == 240 for c in record["clips"]),
            "incomplete review",
        )
    passed = temporal_gate(entries["base"], entries["control"], entries["T"])
    require(comparison["temporal_gate"] == passed, "inconsistent gate")
    name = "T" if passed and review["T"]["ok"] else "base"
    row = entries[name]
    require(review[name]["ok"] and row["speed_ok"], "no eligible candidate")
    src = Path(row["screen"])
    code = src / "fast.glsl"
    check = dataset.read(src / "results.json")["checks"]["fast"]
    require(
        dataset.filehash(code) == check["shader_sha256"]
        and check["checkpoint"] == row["sha256"]
        and check["ok"],
        "shader mismatch",
    )
    if not SHADER.exists():
        SHADER.write_bytes(code.read_bytes())
    require(dataset.filehash(SHADER) == check["shader_sha256"], "existing shader changed")
    item = {
        **row,
        "shader": str(SHADER),
        "shader_sha256": dataset.filehash(SHADER),
        "dataset": comparison["dataset"],
        "visual": review,
    }
    write_once(ROOT / "candidate.json", item)
    print(name, item["path"], item["macro_psnr"], flush=True)
    return item


def check_native(native, scenes):
    """Recalculate title metrics and gates from the individual full-frame reports."""
    rows = native["clips"]
    require(len(rows) == len(scenes) == 12, "wrong native scene count")
    titles = {}
    for i, (r, c) in enumerate(zip(rows, scenes, strict=True), 1):
        require(
            r == dataset.read(ROOT / "native" / str(i) / "check.json")
            and r["id"] == c["id"]
            and r["category"] == c["category"]
            and r["frames"] == c["frames"] == 240,
            "changed native clip",
        )
        ok = r["fold_max"] <= 1e-5
        sub = r["subtitle_errors"]
        require((sub is not None) == (r["category"] == "subtitles"), "missing subtitle check")
        for stats, area in ((r["errors"], 1920 * 1080), (sub, 320 * 192)):
            if stats is None:
                continue
            require(stats["n"] == 240 * area * 3, "wrong error coverage")
            passed = stats["mae"] <= 1 / 255 and stats["p99_upper"] <= 2 / 255
            require(passed == stats["ok"], "wrong error gate")
            ok = ok and passed
        require(ok == r["ok"], "wrong clip gate")
        titles.setdefault(r["id"].split("_s01e")[0], []).append(r)
    require(len(titles) == 2 and all(len(v) == 6 for v in titles.values()), "wrong titles")
    scores = {
        name: {
            k: -10 * np.log10(np.mean([r[k + "_mse"] for r in group])) for k in ("raw", "output")
        }
        for name, group in titles.items()
    }
    require(
        scores.keys() == native["titles"].keys()
        and all(
            abs(score - native["titles"][title][key]) < 1e-10
            for title, values in scores.items()
            for key, score in values.items()
        )
        and all(r["ok"] for r in rows) == native["ok"],
        "native replay mismatch",
    )


def finish(item):
    native = dataset.read(ROOT / "native/results.json")
    timing = dataset.read(ROOT / "clock/results.json")
    scenes = validation_clips()
    require(native["candidate"] == item, "different native candidate")
    check_native(native, scenes)
    require(not timing["pilot"] and len(timing["rows"]) == 21, "wrong timing count")
    keys = {
        (m, s, i)
        for m in ("native24", "native30", "uhd24")
        for s in (("off", "fast", "artcnn") if m == "uhd24" else ("off", "fast"))
        for i in (1, 2, 3)
    }
    require(
        {(r["mode"], r["shader"], r["round"]) for r in timing["rows"]} == keys, "missing trials"
    )
    devices = {r["gpu"] for r in native["clips"]}
    for row in timing["rows"]:
        devices.add(row["gpu"])
        mode, which = row["mode"], row["shader"]
        sh = {"fast": SHADER, "artcnn": ART, "off": None}[which]
        out = ROOT / "clock" / mode / which / str(row["round"])
        raw = out / "clock.jsonl"
        require(
            dataset.filehash(raw) == row["timing_hash"]
            and row["shader_sha256"] == (dataset.filehash(sh) if sh else None),
            "stale timing",
        )
        rec, values = analyze(
            [json.loads(l) for l in raw.read_text().splitlines()], mode, sh, 30, 300
        )
        require(
            rec.items() <= row.items() and np.array_equal(np.load(out / "frame_ms.npy"), values),
            "timing replay mismatch",
        )
    blind = ROOT / "blind"
    media = dataset.read(blind / "clips.json")
    order = dataset.read(blind / "order.json")
    require(
        len(order) == 12 and all(sorted(v) == ["artcnn", "fast", "off"] for v in order),
        "invalid order",
    )
    require(len(media) == 12 and (blind / "index.html").exists(), "incomplete 4K review")
    for i, m in enumerate(media, 1):
        scene = scenes[i - 1]
        require(m["id"] == scene["id"] and m["category"] == scene["category"], "wrong 4K scene")
        require(dataset.filehash(blind / f"{i}.webm") == m["media"], "changed 4K clip")
        for tag, shader in (("fast", SHADER), ("artcnn", ART), ("off", None)):
            rec = dataset.read(blind / "raw" / str(i) / (tag + ".json"))
            devices.add(rec["gpu"])
            require(
                rec["spec"]["shader"] == (dataset.filehash(shader) if shader else None)
                and rec["spec"]["clip"] == dataset.digest(scene),
                "wrong 4K render",
            )
    require(len(devices) == 1, "GPU changed")
    gates = {
        "numerical": native["ok"],
        "safe_region": all(t["output"] > t["raw"] for t in native["titles"].values()),
        "native_playback": all(
            r["ok"] for r in timing["rows"] if r["mode"] != "uhd24" and r["shader"] == "fast"
        ),
    }
    decision = {
        "stage": "P4",
        "model": "fast",
        "dataset": item["dataset"],
        "checkpoint": item["path"],
        "checkpoints": [item["sha256"]],
        "shader": item["shader"],
        "shader_sha256": item["shader_sha256"],
        "gpu": next(iter(devices)),
        "gates": gates,
        "status": "ready_for_p5" if all(gates.values()) else "hold",
        "reports": {
            k: dataset.filehash(ROOT / k)
            for k in (
                "candidate.json",
                "native/results.json",
                "clock/results.json",
                "blind/clips.json",
                "blind/order.json",
            )
        },
    }
    dataset.atomic(ROOT / "decision.json", decision)
    if decision["status"] == "ready_for_p5":
        write_once(ROOT / "selected.json", decision)
    print(decision["status"], gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    with dataset.lock(ROOT):
        item = candidate()
        if args.final:
            finish(item)
