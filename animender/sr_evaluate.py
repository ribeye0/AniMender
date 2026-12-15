"""P11 proxy validation on both frames. Aggregate squared errors before converting to dB."""

from collections import Counter, defaultdict
import math
import torch
from torch.nn import functional as F

from .evaluate import measures
from .losses import chroma
from .sr_qa import require


def center(x):
    if x.shape[-2:] != (192, 192):
        raise ValueError("P11 expects a 192-square target")
    return x[..., 36:156, 36:156]


def luma(x):
    return x[:, 0:1] * 0.2126 + x[:, 1:2] * 0.7152 + x[:, 2:3] * 0.0722


def span(x):
    return F.max_pool2d(x, 3, 1) + F.max_pool2d(-x, 3, 1)


def totals(pred, target):
    """One pair per row. Line and flat masks depend only on the reference."""
    require(pred.shape == target.shape and len(pred) % 2 == 0, "pair length")
    x, y = center(pred.float()).clamp(0, 1), center(target.float())
    pair = lambda a: a.reshape(-1, 2, *a.shape[1:])
    general = measures(pair(x), pair(y))
    lum = luma(y)
    contrast = span(lum)
    edge = contrast >= 12 / 255
    flat = contrast <= 4 / 255
    static = (
        F.max_pool2d((y[1::2] - y[::2]).abs().amax(1, keepdim=True), 3, 1) <= 2 / 255
    )
    result = dict(mse=general["mse"], ssim=general["ssim"])
    for name, err, mask in (
        ("line_mae", (x - y).abs(), edge),
        ("flat_chroma", (chroma(x) - chroma(y)).abs(), flat),
        ("static_delta", ((x[1::2] - x[::2]) - (y[1::2] - y[::2])).abs(), static),
    ):
        err = err[..., 1:-1, 1:-1].mean(1, keepdim=True)
        result[name] = (err * mask).reshape(len(x) // 2, -1).sum(1)
        result[name + "_count"] = mask.reshape(len(x) // 2, -1).sum(1)
    return result


def summarize(counts):
    n = counts["pairs"]
    require(n > 0, "no observations")
    mse = counts["mse"] / n
    result = dict(
        pairs=n,
        mse=mse,
        psnr=-10 * math.log10(max(1e-12, mse)),
        ssim=counts["ssim"] / n,
    )
    for key in ("line_mae", "flat_chroma", "static_delta"):
        denom = counts[key + "_count"]
        result[key] = counts[key] / denom if denom else None
        result[key + "_count"] = int(denom)
    return result


def groups(items):
    titles = defaultdict(Counter)
    episodes = {}
    for (family, uid), counts in items.items():
        titles[family].update(counts)
        episodes[uid] = dict(family=family, **summarize(counts))
    by_title = {k: summarize(v) for k, v in titles.items()}
    macro = {}
    for metric in ("psnr", "ssim", "line_mae", "flat_chroma", "static_delta"):
        v = [r[metric] for r in by_title.values()]
        macro[metric] = sum(v) / len(v) if None not in v else None
    return dict(titles=by_title, episodes=episodes, macro=macro)


@torch.inference_mode()
def score(method, validation, quick=False):
    result = defaultdict(Counter)
    for key, (src, target) in validation.items():
        n = min(len(src), 16) if quick else len(src)
        for i in range(0, n, 16):
            x = src[i : i + 16].flatten(0, 1)
            y = target[i : i + 16].flatten(0, 1)
            if isinstance(method, str):
                pred = F.interpolate(
                    x, scale_factor=2, mode=method, align_corners=False
                )
            else:
                pred = method(x)
            values = totals(pred, y)
            a = torch.stack([t.double().sum() for t in values.values()])
            if not torch.isfinite(a).all():
                raise FloatingPointError("validation")
            result[key].update(dict(zip(values, a.tolist(), strict=True)))
            result[key]["pairs"] += len(x) // 2
    return groups(result)


def compare(all_scores):
    required = {"bilinear", "bicubic", "sr-a", "sr-b", "sr-c"}
    require(set(all_scores) == required, "incomplete results")
    base = all_scores["bicubic"]
    out = {}
    for name, value in all_scores.items():
        for group in ("episodes", "titles"):
            require(
                {k: r["pairs"] for k, r in value[group].items()}
                == {k: r["pairs"] for k, r in base[group].items()},
                "different evaluation sets",
            )
        delta = {
            k: r["psnr"] - base["titles"][k]["psnr"] for k, r in value["titles"].items()
        }
        episode_delta = {
            k: r["psnr"] - base["episodes"][k]["psnr"]
            for k, r in value["episodes"].items()
        }
        out[name] = dict(
            macro=value["macro"],
            delta_db=delta,
            episode_delta_db=episode_delta,
            regressions=sum(d < 0 for d in episode_delta.values()),
            beats_bicubic=all(d > 0 for d in delta.values()),
        )
    return out
