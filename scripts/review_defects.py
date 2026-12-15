"""P12.2 motion/texture checks, full-resolution clips, synthetic charts and Vulkan."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from animender import dataset
from animender.export import load_model
from animender.sr_defects import ARMS, REFERENCE, ROOT, VARIANT
from animender.sr_evaluate import center, luma, span
from animender.sr_qa import require
from animender.sr_resize_eval import canvases
from animender.sr_review import assess
from animender.sr_sampling import Inventory
from animender.sr_sources import BASE
from animender.sr_train import validation_data

from .verify_screen import run


def side_effects(pred, target):
    """Moving-area change error plus absolute high-pass mismatch in smooth areas."""
    a, b = luma(center(pred)), luma(center(target))
    motion = (b[1::2] - b[::2]).abs() >= 12 / 255
    flat = span(b) <= 4 / 255
    delta = ((a[1::2] - a[::2]) - (b[1::2] - b[::2])).abs()

    def detail(x):
        return x[..., 1:-1, 1:-1] - F.avg_pool2d(x, 3, stride=1)

    mismatch = (detail(a) - detail(b)).abs()
    return torch.stack(
        [
            (delta * motion).double().sum(),
            motion.sum(),
            (mismatch * flat).double().sum(),
            flat.sum(),
        ]
    )


@torch.inference_mode()
def extra(root, folders):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    models = {
        k: load_model(f / "ema-step-005000.pt")
        .deploy()
        .to("cuda", memory_format=torch.channels_last)
        for k, f in folders.items()
    }
    digest = dataset.read(root / "experiment.json")["real_seal"]
    val = validation_data(Inventory(BASE / "shards", "screen", digest))
    scores = {}
    for name, model in models.items():
        counts = defaultdict(Counter)
        for (family, _), (src, target) in val.items():
            for i in range(0, len(src), 16):
                pred = model(src[i : i + 16].flatten(0, 1)).clamp(0, 1)
                values = side_effects(pred, target[i : i + 16].flatten(0, 1))
                counts[family].update(
                    dict(
                        zip(
                            ("motion", "moving", "texture", "flat"),
                            values.tolist(),
                            strict=True,
                        )
                    )
                )
        scores[name] = {
            k: {
                "motion": v["motion"] / v["moving"],
                "texture": v["texture"] / v["flat"],
                "moving": int(v["moving"]),
                "flat": int(v["flat"]),
            }
            for k, v in counts.items()
        }
    dataset.atomic(root / "side_effects.json", scores)
    dataset.atomic(root / "synthetic.json", canvases(root, models))


def windows(rows, arm, key, n=5):
    """Find the largest increase sustained at every point of one consecutive window."""
    values = []
    for i in range(len(rows[arm]) - n + 1):
        window = []
        for a, b in zip(rows[arm][i : i + n], rows["p11"][i : i + n], strict=True):
            require(a["pts_us"] == b["pts_us"], "timestamp mismatch")
            if a[key] is not None and b[key] is not None:
                window.append(a[key] - b[key])
        if len(window) == n:
            values.append((min(window), -i))
    if not values:
        return None
    change, index = max(values)
    return {
        "delta": change,
        "start_us": rows[arm][-index]["pts_us"],
        "end_us": rows[arm][-index + n - 1]["pts_us"],
    }


def review(root, reference, folders):
    assess(root, reference=reference, candidates=folders, per_frame=True)
    doc = dataset.read(root / "review/diagnostics.json")
    old = dataset.read(reference / "review/diagnostics.json")
    require(
        doc["frames"] == old["frames"] == 1152 and doc["manifest"] == old["manifest"],
        "different scenes",
    )
    checks = {}
    for uid, metrics in doc["clips"].items():
        require(metrics["p11"] == old["clips"][uid]["sr-b"], "P11 replay mismatch")
        rows = dataset.read(root / "review" / (uid + ".frames.json"))
        checks[uid] = {
            a: {k: windows(rows, a, k) for k in ("overshoot_fraction", "static_delta")}
            for a in ARMS
        }
    dataset.atomic(root / "windows.json", checks)


def main(root, reference, action):
    require(
        dataset.filehash(reference / "native/manifest.json")
        == dataset.read(reference / "review/diagnostics.json")["manifest"],
        "changed input",
    )
    folders = {
        "p11": reference / VARIANT,
        **{arm: root / arm / VARIANT for arm in ARMS},
    }
    for k, folder in folders.items():
        doc = dataset.read(folder / "final.json")
        require(
            doc["metrics"] == dataset.read(root / "proxy.json")[k]
            and doc["checkpoint"] == dataset.filehash(folder / "ema-step-005000.pt"),
            "changed candidate",
        )
    if action == "vulkan":
        run(root, reference=reference, candidates={k: folders[k] for k in ARMS})
    elif action == "extra":
        extra(root, folders)
    else:
        review(root, reference, folders)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["clips", "vulkan", "extra"])
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    main(args.out, args.reference, args.action)
