"""Train Fast on approved D2, audit the four milestones, and isolate temporal fine-tuning."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from .. import d2_pairs, dataset, player
from ..d1 import D2_CONFIGS, D2_RULES
from ..d2 import D1, FOLDER, OUTPUT
from .p2 import checkpoint
from .p2_select import speed_ok
from .p3_metrics import assess
from .p4_video import ROOT, clips
from ..qa import require

STEPS = (5000, 10000, 15000, 20000)
P3 = Path("runs/p3/selected.json")
BASE = {"edge": 0.1, "ssim": 0.1, "frequency": 0.0, "chroma": 0.0, "temporal": 0.0}
T = BASE | {"temporal": 0.05}


def provenance():
    prior = dataset.read(P3)
    require(
        prior["stage"] == "P3"
        and prior["decision"]["branch"] == "T"
        and prior["p4"] == {"base": "fast", "train_from_scratch": True, "fine_tune_weights": T},
        "unexpected P3 selection",
    )
    with dataset.lock(FOLDER, shared=True), dataset.lock(D1, shared=True):
        key = dataset.require_seal(FOLDER, ["train", "val"])
        require(dataset.require_seal(D1, ["train", "val"]) == prior["dataset"], "D1 changed")
        approved = dataset.read(FOLDER / "approved.json")
        require(
            approved["profile"] == "d2"
            and approved["summary"]["samples"] == 42240
            and dataset.read(FOLDER / "plan.json")["configs"] == D2_CONFIGS,
            "wrong D2 configuration",
        )
        pairs = dataset.read(d2_pairs.RULES)
        crops = dataset.read(D2_RULES)
        train_ids = {r["id"] for r in dataset.rows() if r["split"] == "train"}
        require((set(pairs) | set(crops)) <= train_ids, "review on non-training shard")
        for uid in train_ids:
            meta = dataset.read(FOLDER / (uid + ".json"))
            require(
                meta.get("crop_review", []) == crops.get(uid, [])
                and meta.get("pair_review", []) == pairs.get(uid, []),
                "review changes pending " + uid,
            )
        for r in dataset.rows():
            if r["split"] == "val":
                name = r["id"] + ".npy"
                require(
                    dataset.filehash(FOLDER / name) == dataset.filehash(D1 / name),
                    "validation set changed",
                )
        audit = dataset.read(OUTPUT / "audit.json")
        context = dataset.read(OUTPUT / "context/context.json")
        review = dataset.read(OUTPUT / "reviewed.json")
        require(
            audit["dataset"] == context["dataset"] == review["dataset"] == key
            and not audit["partial"]
            and review["rules"] == dataset.filehash(D2_RULES)
            and review["pairs"] == dataset.filehash(d2_pairs.RULES)
            and review["ok"] is True,
            "D2 review missing",
        )
    return key


def expected(key, name, init):
    base = name == "base"
    return {
        "variant": "fast",
        "seed": 42,
        "dataset": key,
        "steps": 20000 if base else 2000,
        "interval": 1000 if base else 500,
        "full_interval": 5000 if base else 500,
        "batch": 32 if base else 16,
        "micro": 16 if base else 4,
        "frames": 1 if base else 2,
        "lr": 2e-4 if base else 5e-5,
        "weights": T if name == "T" else BASE,
        "bf16": True,
        "partial": False,
        "smoke": False,
        "deterministic": False,
        "init": init,
    }


def train_until(key, name, end, initial=None):
    folder = ROOT / name
    cfg = expected(key, name, initial and initial["sha256"])
    last = folder / "last.pt"
    args = [
        sys.executable,
        "-u",
        "-m",
        "animender.train",
        "--output",
        str(folder),
        "--patches",
        str(FOLDER),
    ]
    for opt in (
        "variant",
        "seed",
        "steps",
        "interval",
        "full_interval",
        "batch",
        "micro",
        "frames",
        "lr",
    ):
        args += ["--" + opt.replace("_", "-"), str(cfg[opt])]
    args += ["--temporal", str(cfg["weights"]["temporal"]), "--stop-at", str(end)]
    if last.exists():
        record = torch.load(last, map_location="cpu", weights_only=True)
        require(cfg.items() <= record["config"].items(), "resume mismatch")
        if record["step"] >= end:
            return
        args.append("--resume")
    elif initial:
        require(dataset.filehash(Path(initial["path"])) == initial["sha256"], "initial EMA changed")
        args += ["--init-ema", initial["path"]]
    subprocess.run(args, check=True)


def trace(folder, cfg):
    h = hashlib.sha256()
    events = []
    for i, l in enumerate((folder / "steps.jsonl").read_text().splitlines(), 1):
        v = json.loads(l)
        draws = v.pop("trace")
        require(
            v["step"] == i
            and len(draws) == cfg["batch"]
            and ("macro_psnr" in v) == (i % cfg["full_interval"] == 0)
            and ("quick_psnr" in v) == (i % cfg["interval"] == 0),
            "invalid step trace",
        )
        h.update(json.dumps(draws).encode())
        require(
            np.isfinite([v["grad_norm"], *v["loss"].values()]).all() and v["seconds"] > 0,
            "bad gradients",
        )
        events.append(v)
    require(len(events) == cfg["steps"], "incomplete run")
    return {
        "draws": h.hexdigest(),
        "seconds": sum(v["seconds"] for v in events),
        "peak_mib": max(v["peak_mib"] for v in events),
        "clipped": sum(v["grad_norm"] > 1 for v in events),
        "mean_wait": float(np.mean([v["data_wait_s"] for v in events])),
        "median_s": float(np.median([v["seconds"] for v in events[100:]])),
        "first_loss": float(np.mean([v["loss"]["total"] for v in events[:500]])),
        "last_loss": float(np.mean([v["loss"]["total"] for v in events[-500:]])),
        "validation": [v["macro_psnr"] for v in events if "macro_psnr" in v],
    }


def screen(pt, tag, entry, clip):
    out = ROOT / "screen" / tag
    if (
        not (out / "results.json").exists()
        or "fast" not in dataset.read(out / "results.json")["playback"]
    ):
        player.verify(out, [pt], clip, fullscreen=True)
    doc = dataset.read(out / "results.json")
    play = doc["playback"]["fast"]
    require(
        doc["scene"] == clip["id"]
        and doc["start_us"] == clip["start_us"]
        and doc["checks"]["fast"]["checkpoint"] == entry["sha256"]
        and doc["checks"]["fast"]["shader_sha256"]
        == play["shader_sha256"]
        == dataset.filehash(out / "fast.glsl")
        and doc["playback"]["off"]["gpu"] == play["gpu"]
        and all(v["ok"] for v in doc["checks"].values()),
        "invalid screen",
    )
    entry.update(
        screen=str(out), p95=play["p95_ms"], speed_ok=speed_ok(play), dropped=play["dropped"]
    )
    print(tag, entry["macro_psnr"], entry["gains"], entry["p95"], entry["speed_ok"], flush=True)


def run_group(name, key, episodes, clip, initial=None):
    folder = ROOT / name
    pts = []
    base = name == "base"
    for step in STEPS if base else (500, 1000, 1500, 2000):
        train_until(key, name, step if base else 2000, initial)
        cfg = dataset.read(folder / "config.json")
        require(
            expected(key, name, initial and initial["sha256"]).items() <= cfg.items(), "wrong run"
        )
        pt = folder / f"ema-step-{step:06}.pt"
        row = checkpoint(pt, cfg, step, episodes)
        if base or step == 2000:
            screen(pt, name + "-" + str(step), row, clip)
        pts.append(row)
    summary = trace(folder, cfg)
    require(summary["validation"] == [v["macro_psnr"] for v in pts], "scores changed")
    eligible = [v for v in pts if v.get("speed_ok") and min(v["gains"]) > 0]
    if base:
        require(eligible, "no qualified base model")
    best = max(eligible, key=lambda e: e["macro_psnr"]) if base else pts[-1]
    report = {
        "config": cfg,
        "summary": summary,
        "checkpoints": pts,
        "benchmark": dict(best, variant=name),
    }
    dataset.atomic(folder / "report.json", report)
    return report


def temporal_gate(base, control, t):
    return (
        t["speed_ok"]
        and min(t["gains"]) > 0
        and t["overall"]["delta_mae"] < control["overall"]["delta_mae"]
        and t["macro_psnr"] >= max(control["macro_psnr"], base["macro_psnr"])
    )


def main():
    key = provenance()
    episodes = {r["id"] for r in dataset.rows() if r["split"] == "val"}
    clip = clips()[2]
    runs = {"base": run_group("base", key, episodes, clip)}
    for name in ("control", "T"):
        runs[name] = run_group(name, key, episodes, clip, runs["base"]["benchmark"])
    require(
        runs["control"]["summary"]["draws"] == runs["T"]["summary"]["draws"]
        and runs["control"]["config"] | {"weights": T} == runs["T"]["config"],
        "unpaired fine-tune",
    )
    ok = temporal_gate(*(runs[k]["benchmark"] for k in ("base", "control", "T")))
    dataset.atomic(
        ROOT / "comparison.json",
        {"dataset": key, "runs": runs, "temporal_gate": ok, "p3": dataset.filehash(P3)},
    )
    with (ROOT / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        fields = ["ssim", "chroma_mae", "edge_mae", "delta_mae", "shift_mae"]
        writer.writerow(
            ["run", "step", "macro_psnr", "aru_majo", "katsute", *fields, "p95_ms", "sha256"]
        )
        for k, run in runs.items():
            for row in run["checkpoints"]:
                writer.writerow(
                    [
                        k,
                        row["step"],
                        row["macro_psnr"],
                        *row["scores"],
                        *[row["overall"][f] for f in fields],
                        row.get("p95"),
                        row["sha256"],
                    ]
                )
    assess(ROOT, Path("runs/p2/clips"), patches=FOLDER, stage="P4")
    print("Temporal gate", ok, flush=True)


if __name__ == "__main__":
    with dataset.lock(ROOT):
        main()
