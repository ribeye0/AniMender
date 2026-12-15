"""Compare only preselected final EMA models on locked P12 development data."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from animender import dataset
from animender.export import load_model
from animender.sr_evaluate import center, score
from animender.sr_qa import require
from animender.sr_resize_eval import canvases
from animender.sr_review import assess
from animender.sr_sampling import Inventory
from animender.sr_scale import VARIANT, lowpass
from animender.sr_scale_data import validation
from animender.sr_sources import BASE, catalog, signature, thumb_path

from .review_defects import side_effects, windows
from .verify_screen import run


def cross_check(seals):
    """Keep transfer validation disjoint from both training sets, including coarse matches."""
    sources = catalog()
    by_episode = defaultdict(list)
    for stage, h in seals.items():
        doc = dataset.read(BASE / "shards" / stage / "seal.json")
        require(h == doc.pop("digest") == dataset.digest(doc), "wrong scale seal")
        for part in doc["files"]:
            by_episode[part["id"]].append((stage, part))
    groups = defaultdict(dict)
    for uid, entries in by_episode.items():
        with np.load(thumb_path(sources[uid][540]["hq_path"])) as z:
            frames = z["frames"]
        for stage, part in entries:
            path = BASE / "shards" / part["stage"] / (uid + ".json")
            require(dataset.filehash(path) == part["metadata"], "changed crop index")
            items = dataset.read(path)["records"]
            keep = np.delete(np.arange(len(items)), part["excluded"])
            h = [items[j]["h"] for j in keep]
            keys = np.packbits(signature(frames[h]) > 0, axis=1)
            for j, key in zip(keep, keys, strict=True):
                groups[stage, part["split"]][key.tobytes()] = (
                    uid,
                    part["stage"],
                    int(j),
                )
    found = {}
    for train in seals:
        for val in seals:
            a, b = groups[train, "train"], groups[val, "val"]
            found[train + "-" + val] = [
                [list(a[k]), list(b[k])] for k in sorted(a.keys() & b.keys())
            ]
            require(
                not found[train + "-" + val] or (train, val) == ("full", "multi"),
                "validation conflict",
            )
    return found


@torch.inference_mode()
def transfer(models, aux, excluded):
    """Matched 1080p projection only. This is not a native 4K quality score."""
    counts = {k: defaultdict(Counter) for k in models}
    removed = 0
    for family, eps in aux.tree["val"].items():
        for shots in eps.values():
            records = [
                aux.buffers[key][j]
                for values in shots.values()
                for key, j in values
                if (key[1], key[0], j) not in excluded
            ]
            removed += sum(map(len, shots.values())) - len(records)
            require(len(records) > 0, "no transfer samples")
            for i in range(0, len(records), 8):

                def read(field, records=records, i=i):
                    raw = np.stack([v[field] for v in records[i : i + 8]])
                    return (
                        torch.from_numpy(raw)
                        .cuda()
                        .float()
                        .flatten(0, 1)
                        .permute(0, 3, 1, 2)
                        / 65535
                    )

                src, target = read("p1080"), center(read("hq"))
                for name, model in models.items():
                    q = center(lowpass(model(src).clamp(0, 1)))
                    counts[name][family].update(
                        {
                            "mae": float((q - target).abs().mean()) * len(q),
                            "frames": len(q),
                        }
                    )
    require(removed == len(excluded), "unexpected transfer exclusions")
    return {
        k: {
            f: {"frames": a["frames"], "mae": a["mae"] / a["frames"]}
            for f, a in groups.items()
        }
        for k, groups in counts.items()
    }


@torch.inference_mode()
def extra(root, reference, cfg, folders, step):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    models = {
        k: load_model(p / f"ema-step-{step:06}.pt")
        .deploy()
        .to("cuda", memory_format=torch.channels_last)
        for k, p in folders.items()
    }
    models["p11"] = (
        load_model(reference / VARIANT / "ema-step-005000.pt")
        .deploy()
        .to("cuda", memory_format=torch.channels_last)
    )
    dataset.atomic(root / "synthetic.json", canvases(root, models))
    aux = Inventory(BASE / "shards", "multi", cfg["seals"]["multi"])
    matches = cross_check(cfg["seals"])
    dataset.atomic(root / "cross-check.json", matches)
    excluded = {tuple(b) for _, b in matches["full-multi"]}
    dataset.atomic(root / "transfer.json", transfer(models, aux, excluded))
    val = validation(Inventory(BASE / "shards", "full", cfg["seals"]["full"]))
    reports = dataset.read(root / "proxy.json")
    results = {}
    for name, model in models.items():
        # Recheck P11 on the enlarged population too. Use the same layout as training validation.
        require(
            score(model.to(memory_format=torch.contiguous_format), val)
            == reports[name],
            "full validation drift",
        )
        totals = defaultdict(Counter)
        for (family, _), (src, target) in val.items():
            for i in range(0, len(src), 16):
                pred = model(src[i : i + 16].flatten(0, 1)).clamp(0, 1)
                vals = side_effects(pred, target[i : i + 16].flatten(0, 1))
                totals[family].update(
                    dict(
                        zip(
                            ("change", "moving", "detail", "flat"),
                            vals.tolist(),
                            strict=True,
                        )
                    )
                )
        results[name] = {
            f: {"motion": c["change"] / c["moving"], "texture": c["detail"] / c["flat"]}
            for f, c in totals.items()
        }
    dataset.atomic(root / "side_effects.json", results)


def clips(root, reference, folders, step):
    assess(root, reference=reference, candidates=folders, per_frame=True, step=step)
    doc = dataset.read(root / "review/diagnostics.json")
    prior = dataset.read(reference / "review/diagnostics.json")
    require(
        doc["frames"] == prior["frames"] == 1152
        and doc["manifest"] == prior["manifest"],
        "different scenes",
    )
    timeline = {}
    for uid in doc["clips"]:
        rows = dataset.read(root / "review" / (uid + ".frames.json"))
        timeline[uid] = {}
        for a, b in zip(folders, list(folders)[1:], strict=False):
            timeline[uid][b] = {
                k: windows({"p11": rows[a], b: rows[b]}, b, k)
                for k in ("overshoot_fraction", "static_delta")
            }
    dataset.atomic(root / "windows.json", timeline)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["extra", "clips", "vulkan"])
    p.add_argument("--reference", type=Path, default=Path("runs/p11"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root = args.out
    cfg = dataset.read(root / "experiment.json")
    step = cfg["recipe"]["steps"]
    folders = {k: root / k / VARIANT for k in cfg["arms"]}
    require(
        dataset.filehash(args.reference / "experiment.json") == cfg["reference"],
        "reference drift",
    )
    for k, folder in folders.items():
        doc = dataset.read(folder / "final.json")
        require(
            doc["metrics"] == dataset.read(root / "proxy.json")[k]
            and doc["checkpoint"]
            == dataset.filehash(folder / f"ema-step-{step:06}.pt"),
            "changed candidate",
        )
    if args.action == "clips":
        clips(root, args.reference, folders, step)
    elif args.action == "extra":
        extra(root, args.reference, cfg, folders, step)
    else:
        run(root, reference=args.reference, candidates=folders, step=step)


if __name__ == "__main__":
    main()
