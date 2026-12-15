"""Launch the P3 loss ablations from one verified, immutable P2 EMA."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from .. import dataset
from ..export import load_model
from ..losses import RestoreLoss, Weights
from ..qa import require
from ..train import Patches, to_device

BRANCHES = {
    "control": (0, 0, 0),
    "E4": (0.05, 0, 0),
    "E5": (0.05, 0.05, 0),
    "E6": (0.05, 0.05, 0.05),
    "C": (0, 0.05, 0),
    "T": (0, 0, 0.05),
    "FT": (0.05, 0, 0.05),
    "CT": (0, 0.05, 0.05),
}
PRIMARY = ("control", "E4", "E5", "E6", "C", "T")
PATCHES = Path("data/patches/v1-d1")
ROOT = Path("runs/p3")
LOCK = Path("runs/p2/selected.json")


def inputs():
    lock = dataset.read(LOCK)
    pt = Path(lock["checkpoint"])
    require(
        lock["stage"] == "P2"
        and lock["model"] == "fast"
        and lock["decision"]["status"] == "chosen"
        and lock["checkpoints"] == [dataset.filehash(pt)],
        "P2 selection mismatch",
    )
    with dataset.lock(PATCHES, shared=True):
        key = dataset.require_seal(PATCHES, ["train", "val"])
    cfg = torch.load(pt, map_location="cpu", weights_only=True)
    require(
        cfg["config"]["variant"] == "fast"
        and cfg["step"] == 4000
        and lock["dataset"] == key == cfg["config"]["dataset"]
        and dataset.read(PATCHES / "approved.json")["profile"] == "d1",
        "wrong EMA or dataset",
    )
    vgg = Path(torch.hub.get_dir()) / "checkpoints/vgg19-dcbb9e9d.pth"
    sha = dataset.filehash(vgg)
    require(
        sha == "dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44",
        "VGG weights changed",
    )
    return {"dataset": key, "init": lock["checkpoints"][0], "path": str(pt), "vgg19": sha}


def probe(source):
    torch.manual_seed(42)
    model = load_model(Path(source["path"])).cuda()
    loss = RestoreLoss(Weights(frequency=0.05, chroma=0.05, temporal=0.05)).cuda()
    require(
        not loss.fdl.net.training and not any(p.requires_grad for p in loss.fdl.net.parameters()),
        "VGG not frozen",
    )
    data = Patches(PATCHES, "train")
    cases = []
    for step in range(1, 5):
        rng = np.random.default_rng([42, step])
        trace = []
        x, y = to_device([data.sample(rng, 2, trace)], "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x.flatten(0, 1)).reshape_as(x)
        total, terms = loss(pred, y, torch.tensor([not trace[0][-1]], device="cuda"))
        item = {"draw": trace[0], "total": total.item(), "terms": {}}
        for k, t in terms.items():
            grad = torch.autograd.grad(t, pred, retain_graph=True)[0]
            norm = float(grad.norm())
            require(np.isfinite(norm), "nonfinite gradient")
            item["terms"][k] = {
                "value": t.item(),
                "grad_norm": norm,
                "weighted": norm * getattr(loss.weights, k, 1),
            }
        total.backward()
        require(all(p.grad is None for p in loss.fdl.net.parameters()), "VGG parameter gradient")
        require(all(torch.isfinite(p.grad).all() for p in model.parameters()), "model gradient")
        model.zero_grad(set_to_none=True)
        cases.append(item)
    require(any(v["terms"]["frequency"]["grad_norm"] > 0 for v in cases), "missing FDL signal")
    dataset.atomic(ROOT / "probe.json", {"source": source, "cases": cases})
    print("gradient probe passed", flush=True)


def validate_config(config, source, branch, seed, steps, micro):
    warm = steps == 100
    interval = 100 if warm else 500
    require(
        steps in (100, 2000)
        and config["interval"] == config["full_interval"] == interval
        and config["smoke"] == warm
        and not config["partial"]
        and config["bf16"]
        and config["weights"]["edge"] == config["weights"]["ssim"] == 0.1,
        "wrong validation or loss settings",
    )
    require(
        config["dataset"] == source["dataset"]
        and config["init"] == source["init"]
        and config["variant"] == "fast"
        and config["seed"] == seed
        and config["frames"] == 2
        and config["batch"] == 16
        and config["micro"] == micro
        and config["lr"] == 5e-5
        and config["steps"] == steps
        and tuple(config["weights"][k] for k in ("frequency", "chroma", "temporal"))
        == BRANCHES[branch],
        "incompatible run",
    )


def summarize(folder, source, branch, seed, steps, micro):
    config = dataset.read(folder / "config.json")
    validate_config(config, source, branch, seed, steps, micro)
    logs = [json.loads(l) for l in (folder / "steps.jsonl").read_text().splitlines()]
    require(
        len(logs) == steps
        and all(v["step"] == i and len(v["trace"]) == 16 for i, v in enumerate(logs, 1)),
        "incomplete log",
    )
    keys = {"pixel", "edge", "ssim", "total"} | {k for k, v in config["weights"].items() if v}
    for event in logs:
        require(
            set(event["loss"]) == keys
            and event["seconds"] > 0
            and event["peak_mib"] > 0
            and ("macro_psnr" in event) == (event["step"] % config["full_interval"] == 0)
            and all(len(draw) == 6 for draw in event["trace"]),
            "bad step data",
        )
        weighted = sum(
            value * config["weights"].get(k, 1.0)
            for k, value in event["loss"].items()
            if k != "total"
        )
        require(
            np.isclose(weighted, event["loss"]["total"], rtol=2e-6, atol=1e-9),
            "loss weights mismatch",
        )
    times = [v["seconds"] for v in logs[10:]]
    losses = {k: float(np.mean([v["loss"][k] for v in logs])) for k in logs[0]["loss"]}
    norms = [v["grad_norm"] for v in logs]
    require(
        np.isfinite(norms).all() and min(norms) > 0 and all(np.isfinite(list(losses.values()))),
        "invalid training stats",
    )
    result = {
        "steps": steps,
        "trace": hashlib.sha256(json.dumps([v["trace"] for v in logs]).encode()).hexdigest(),
        "validation": [v["macro_psnr"] for v in logs if "macro_psnr" in v],
        "mean_losses": losses,
        "mean_s": float(np.mean(times)),
        "median_s": float(np.median(times)),
        "peak_mib": max(v["peak_mib"] for v in logs),
        "max_grad": max(norms),
        "clipped": sum(v > 1 for v in norms),
        "total_s": sum(v["seconds"] for v in logs),
    }
    dataset.atomic(folder / "summary.json", result)
    print(branch, result, flush=True)
    return result


def run(source, branch, seed, warm, micro):
    folder = ROOT / ("warmup" if warm else f"seed-{seed}") / branch
    f, c, t = BRANCHES[branch]
    steps = 100 if warm else 2000
    interval = 100 if warm else 500
    args = [
        sys.executable,
        "-u",
        "-m",
        "animender.train",
        "--variant",
        "fast",
        "--patches",
        str(PATCHES),
        "--output",
        str(folder),
        "--steps",
        str(steps),
        "--interval",
        str(interval),
        "--full-interval",
        str(interval),
        "--seed",
        str(seed),
        "--batch",
        "16",
        "--micro",
        str(micro),
        "--lr",
        "5e-5",
        "--frames",
        "2",
        "--fdl",
        str(f),
        "--chroma",
        str(c),
        "--temporal",
        str(t),
    ]
    if warm:
        args += ["--smoke"]
    if (folder / "last.pt").exists():
        require(
            dataset.read(folder / "config.json")["init"] == source["init"], "resume source mismatch"
        )
        args += ["--resume"]
    else:
        args += ["--init-ema", source["path"]]
    print("Starting", folder, flush=True)
    subprocess.run(args, check=True)
    return summarize(folder, source, branch, seed, steps, micro)


def check_warmups(source, models):
    draws = set()
    for name in dict.fromkeys((*PRIMARY, *models)):
        folder = ROOT / "warmup" / name
        info = summarize(folder, source, name, 42, 100, 1)
        draws.add(info["trace"])
    require(len(draws) == 1, "warmup draws differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--micro", type=int, default=1)
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    models = args.models or PRIMARY
    require(set(models) <= set(BRANCHES) and len(set(models)) == len(models), "bad branch list")
    require(
        not args.warmup or (args.seed == 42 and args.micro == 1), "warmups use seed 42, micro 1"
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    with dataset.lock(ROOT):
        source = inputs()
        if args.warmup:
            probe(source)
            torch.cuda.empty_cache()
        else:
            require(dataset.read(ROOT / "probe.json")["source"] == source, "repeat probe")
            check_warmups(source, models)
        traces = set()
        for m in models:
            info = run(source, m, args.seed, args.warmup, args.micro)
            traces.add(info["trace"])
            require(len(traces) == 1, "sampling mismatch")


if __name__ == "__main__":
    main()
