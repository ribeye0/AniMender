"""P15 matched-budget SR-A and deployed SR-B quality and export checks."""

import argparse
from pathlib import Path

import torch

from animender import dataset, sr_channels
from animender.sr_evaluate import score
from animender.sr_guard import Guard, guarded_shader
from animender.sr_qa import require
from animender.sr_resize_eval import canvases
from animender.sr_sampling import Inventory
from animender.sr_scale import check_budget, checked, CONFIRM, INTERVAL
from animender.sr_scale_data import validation
from animender.sr_sources import BASE
from .review_guard import LONG, OUT, SMALL, checkpoint, diagnostics, gpu, precision
from .verify_guard import verify

ROOT = Path("runs/p15")
FAST = ROOT / "small/sr-a"
SHIPPED = Path("GLSL/AniMender-Quality-x2.glsl")


def verify_quality_export(model, shipped):
    """Match the original reference or the exact shipping deployment target."""
    reference = guarded_shader(model).encode("ascii")
    if shipped == reference:
        return
    for compact in (False, True):
        if shipped == sr_channels.from_ema(reference, "Quality-x2", compact=compact):
            return
    raise ValueError("Quality shader drift")


def controls():
    a, b = [dataset.read(p / "experiment.json") for p in (ROOT, LONG)]
    check_budget(a, b)
    require(a["variant"] == "sr-a" and
            a["quality_control"] == dataset.filehash(LONG / "experiment.json"),
            "wrong treatment")
    for root, config, name in ((ROOT, a, "sr-a"), (LONG, b, "sr-b")):
        for ext, key in (("npy", "trace"), ("json", "mapping")):
            require(dataset.filehash(root / ("small." + ext)) == config["orders"]["small"][key],
                    "changed draws")
        for step in range(INTERVAL, CONFIRM + 1, INTERVAL):
            checked(root / "small" / name, dict(config, arm="small", variant=name), step)
    nets = {"sr-a": Guard(checkpoint(FAST)), "sr-b": Guard(checkpoint(SMALL))}
    verify_quality_export(nets["sr-b"], SHIPPED.read_bytes())
    require(all(net.model.variant == key for key, net in nets.items()), "wrong head")
    return nets


@torch.inference_mode()
def proxy(inv, nets):
    val = validation(inv)
    ref = dataset.read(OUT / "proxy.json")["edge"]
    pairs = {k: r["pairs"] for k, r in ref["episodes"].items()}
    require(len(pairs) == 24 and sum(pairs.values()) == 2825, "validation population")
    result = {name: score(m, val) for name, m in {
        "bilinear": "bilinear", "bicubic": "bicubic", **nets
    }.items()}
    for item in result.values():
        require({k: r["pairs"] for k, r in item["episodes"].items()} == pairs,
                "validation drift")
    for k, r in ref["episodes"].items():
        require(abs(result["sr-b"]["episodes"][k]["psnr"] - r["psnr"]) < 1e-4,
                "reference drift")
    dataset.atomic(ROOT / "guarded.json", result)
    print({k: v["macro"] for k, v in result.items()}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("proxy", "clips", "vulkan"))
    stage = p.parse_args().stage
    precision()
    nets = controls()
    if stage == "vulkan":
        verify(ROOT, FAST, {"AniMender-Fast-x2": nets["sr-a"]})
        return
    deployed = {key: gpu(net) for key, net in nets.items()}
    if stage == "proxy":
        inv = Inventory(BASE / "shards", "full",
                        dataset.read(LONG / "experiment.json")["seals"]["full"])
        proxy(inv, deployed)
    else:
        diagnostics(ROOT / "review", deployed, [("sr-b", OUT, "edge")])
        dataset.atomic(ROOT / "synthetic.json", canvases(ROOT, deployed))


if __name__ == "__main__":
    main()
