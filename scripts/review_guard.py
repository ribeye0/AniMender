"""Offline SR-B engineering diagnostics on the frozen development book."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from animender import dataset
from animender.export import load_model
from animender.sr_evaluate import luma
from animender.sr_qa import require
from animender.sr_review import contact, stats, up, upper
from animender.sr_sources import BASE

from .scale_border import split

P11 = Path("runs/p11")
LONG = Path("runs/p12.4/seed42")
SMALL = LONG / "small/sr-b"
OUT = Path("runs/p12.5")


def checkpoint(folder=SMALL, step=40000):
    path = folder / f"ema-step-{step:06}.pt"
    info = (
        "final.json"
        if step == 40000 or folder == P11 / "sr-b"
        else f"full-{step:06}.json"
    )
    require(
        dataset.filehash(path) == dataset.read(folder / info)["checkpoint"],
        "unverified EMA",
    )
    return load_model(path)


def gpu(m):
    return m.deploy().to("cuda", memory_format=torch.channels_last).eval()


def clips():
    path = P11 / "native/manifest.json"
    book = dataset.read(path)
    selection = BASE / "selection.json"
    require(
        dataset.filehash(path)
        == dataset.read(LONG / "review/diagnostics.json")["manifest"]
        and dataset.filehash(selection) == book["selection"],
        "wrong book",
    )
    dev = {
        c["id"]: c
        for c in dataset.read(selection)["book"]["clips"]
        if c["kind"] == "development"
    }
    require(
        len(book["clips"]) == 24 and {c["id"] for c in book["clips"]} == set(dev),
        "unexpected clips",
    )
    for c in book["clips"]:
        uid = c["id"]
        p = path.parent / (uid + ".npy")
        require(dataset.filehash(p) == c["sha256"], "changed pixels")
        frames = np.load(p, mmap_mode="r", allow_pickle=False)
        require(
            len(frames) == dev[uid]["frames"] and c["pts"][0] == dev[uid]["start_us"],
            "unexpected span",
        )
        yield c, frames


def tensor(frame):
    return (
        torch.from_numpy(np.array(frame)).cuda().float().permute(2, 0, 1)[None] / 65535
    )


def base(x):
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


@torch.inference_mode()
def probe():
    """Use the middle sample and its two adjacent frames. Bin by current LR contrast."""
    models = {"p11": gpu(checkpoint(P11 / "sr-b", 5000))}
    for step in range(5000, 40001, 5000):
        models[str(step)] = gpu(checkpoint(SMALL, step))
    records = {}
    for c, frames in clips():
        i = c["samples"][1]
        xs = [tensor(f) for f in frames[i - 1 : i + 2]]
        require(len(xs) == 3, "missing adjacent frames")
        counts = []
        for a, b in itertools.pairwise(xs):
            y = luma(b)
            span = (upper(y) + upper(-y)) * 255
            still = upper((b - a).abs().amax(1, keepdim=True)) <= 2 / 255
            counts.append(
                [
                    up((still & (span > lo) & (span <= hi)).float())
                    for lo, hi in [(-1, 4), (4, 12), (12, 32), (32, 256)]
                ]
            )
        rows = {}
        for name, m in models.items():
            err = [luma(m(x).clamp(0, 1)) - luma(base(x)) for x in xs]
            diff = [(a - b).abs() for a, b in itertools.pairwise(err)]
            if not records:
                require(
                    torch.equal(err[0], luma(m(xs[0]).clamp(0, 1)) - luma(base(xs[0]))),
                    "unstable repeated input",
                )
            sums = (
                torch.stack(
                    [
                        torch.stack([(d * mask).sum() for mask in bins])
                        for d, bins in zip(diff, counts)
                    ]
                )
                .double()
                .sum(0)
            )
            n = (
                torch.stack(
                    [torch.stack([mask.sum() for mask in bins]) for bins in counts]
                )
                .double()
                .sum(0)
            )
            rows[name] = (sums / n.sum()).tolist()
        records[c["id"]] = {
            "weight": c["weight"],
            "contributions": rows,
            "pixels": n.tolist(),
        }
        print(c["id"], flush=True)
    macro = {
        k: np.sum(
            [np.array(r["contributions"][k]) * r["weight"] for r in records.values()], 0
        ).tolist()
        for k in models
    }
    dataset.atomic(OUT / "probe.json", {"macro": macro, "clips": records})
    for k, v in macro.items():
        print(k, sum(v), v)


def models():
    from animender.sr_guard import MODES, Guard

    net = checkpoint()
    return {mode: Guard(net, mode=mode) for mode in MODES}


def precision():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


@torch.inference_mode()
def proxy(inv=None):
    from animender.sr_evaluate import score
    from animender.sr_resize_eval import canvases
    from animender.sr_sampling import Inventory
    from animender.sr_scale_data import validation

    precision()
    if inv is None:
        inv = Inventory(
            BASE / "shards",
            "full",
            dataset.read(LONG / "experiment.json")["seals"]["full"],
        )
    val = validation(inv)
    nets = {k: gpu(m) for k, m in models().items()}
    scores = {k: score(m, val) for k, m in nets.items()}
    ref = dataset.read(LONG / "proxy.json")["small"]
    require(
        sum(r["pairs"] for r in ref["episodes"].values()) == 2825
        and all(
            {k: r["pairs"] for k, r in s["episodes"].items()}
            == {k: r["pairs"] for k, r in ref["episodes"].items()}
            for s in scores.values()
        ),
        "unexpected pairs",
    )
    require(
        abs(scores["halo"]["macro"]["psnr"] - ref["macro"]["psnr"]) < 1e-4,
        "unexpected center drift",
    )
    dataset.atomic(OUT / "proxy.json", scores)
    print({k: s["macro"] for k, s in scores.items()})
    del val
    dataset.atomic(OUT / "synthetic.json", canvases(OUT, nets))


@torch.inference_mode()
def review():
    precision()
    dest = OUT / "review"
    dest.mkdir(exist_ok=True)
    nets = {
        "p11": gpu(checkpoint(P11 / "sr-b", 5000)),
        "small": gpu(checkpoint()),
        "halo": gpu(models()["halo"]),
    }
    references = [("p11", P11, "sr-b"), ("small", LONG, "small")]
    diagnostics(dest, nets, references, post=("rgb", "luma", "edge"))


@torch.inference_mode()
def diagnostics(dest, nets, references, post=()):
    """Compare matched 4K clips against archived per-clip measurements."""
    from animender.sr_guard import attenuate

    dest.mkdir(exist_ok=True, parents=True)
    baselines = {
        key: (dataset.read(root / "review/diagnostics.json")["clips"], label)
        for key, root, label in references
    }
    names = [
        "backprojection_mae",
        "bilinear_delta",
        "overshoot",
        "overshoot_fraction",
        "lower_delta",
        "static_delta",
        "inside",
        "border",
    ]
    report = {}
    for c, frames in clips():
        uid = c["id"]
        rows = {k: [] for k in [*nets, *post]}
        prev = {}
        for i, frame in enumerate(frames):
            x = tensor(frame)
            b = base(x)
            y = luma(x)
            low, high = -up(upper(-y)), up(upper(y))
            raw = {k: m(x) for k, m in nets.items()}
            for mode in post:
                raw[mode] = attenuate(x, raw["halo"], b, mode)
            for k, value in raw.items():
                out = value.clamp(0, 1)
                a, prev[k] = stats(x, out, b, prev.get(k))
                q = luma(out)
                exceed = split(torch.maximum(low - q, q - high) > 4 / 255, 32)
                rows[k].append(torch.cat([a, exceed[1:]]))
            if i == c["samples"][1]:
                # Show a fixed top left crop alongside the preselected detail regions.
                for k, v in raw.items():
                    contact(
                        dest, uid, k, v.clamp(0, 1), dict(c["boxes"], corner=(0, 0))
                    )
        summary = {}
        timeline = {}
        for k, v in rows.items():
            a = torch.stack(v).double().cpu().numpy()
            require(np.isfinite(a).all() and a[:, 6].sum() > 0, "invalid diagnostics")
            values = [
                *a[:, :5].mean(0),
                a[:, 5].sum() / a[:, 6].sum(),
                *a[:, 7:].mean(0),
            ]
            summary[k] = dict(zip(names, values, strict=True))
            timeline[k] = [
                {
                    "pts_us": t,
                    "border": float(r[8]),
                    "static_delta": float(r[5] / r[6]) if r[6] else None,
                }
                for t, r in zip(c["pts"], a, strict=True)
            ]
        for k, (book, label) in baselines.items():
            ref = book[uid][label]
            require(
                all(abs(summary[k][m] - ref[m]) < 1e-7 for m in ref), "baseline drift"
            )
        dataset.atomic(dest / (uid + ".frames.json"), timeline)
        report[uid] = summary
        print(uid, {k: s["static_delta"] for k, s in summary.items()}, flush=True)
    book = dataset.read(P11 / "native/manifest.json")
    macro = {
        k: {
            m: sum(c["weight"] * report[c["id"]][k][m] for c in book["clips"])
            for m in names
        }
        for k in rows
    }
    dataset.atomic(
        dest / "diagnostics.json",
        {
            "frames": sum(len(c["pts"]) for c in book["clips"]),
            "manifest": dataset.filehash(P11 / "native/manifest.json"),
            "macro": macro,
            "clips": report,
        },
    )
    print(macro)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["probe", "proxy", "review"])
    OUT.mkdir(exist_ok=True, parents=True)
    precision()
    {"probe": probe, "proxy": proxy, "review": review}[p.parse_args().mode]()
