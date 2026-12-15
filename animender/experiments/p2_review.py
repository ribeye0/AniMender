"""Screen temporal corrections and render before/after samples for fixed P2 scenes."""

import argparse
from html import escape
from pathlib import Path

import cv2
import numpy as np
import torch

from .. import dataset, scenes
from ..export import load_model
from .p2_scenes import REGIONS
from ..qa import require


def shifts(correction):
    # Per-channel mean correction at the four packed phases, in 8-bit units.
    phase = torch.stack(
        [correction[:, :, i::2, j::2].mean((-2, -1)) for i in range(2) for j in range(2)]
    )
    return (phase.amax(0) - phase.amin(0)).amax(1)


def differences(inp, delta):
    # Change of the correction on pixels whose LQ RGB hardly changed.
    stable = inp.diff(dim=0).abs().amax(1) * 255 <= 1
    count = stable.sum((-2, -1))
    total = (delta.diff(dim=0).abs().mean(1) * stable).sum((-2, -1))
    return total, count


@torch.inference_mode()
def screen(model, a, ref, out, device):
    prev = None
    phase, means, peak, static, counts = [], [], [], [], []

    def apply(pixels):
        t = (
            torch.from_numpy(np.array(pixels, copy=True))
            .to(device, dtype=torch.float32)
            .permute(0, 3, 1, 2)
            / 65535
        )
        return t[..., 32:-32, 32:-32], model(t).clamp(0, 1)[..., 32:-32, 32:-32]

    for k in range(0, len(a), 8):
        x, y = apply(a[k : k + 8])
        d = (y - x) * 255
        phase.append(shifts(d))
        means.append(d.abs().mean((1, 2, 3)))
        peak.append(d.abs().amax((1, 2, 3)))
        if prev is not None:
            x, d = [torch.cat([u, v]) for u, v in zip(prev, (x, d))]
        diff, n = differences(x, d)
        static.append(diff)
        counts.append(n)
        prev = (x[-1:].clone(), d[-1:].clone())
    ph, ma, mx, absdiff, coverage = [
        torch.cat(v).cpu().numpy() for v in (phase, means, peak, static, counts)
    ]
    require(
        np.isfinite(np.r_[ph, ma, mx, absdiff]).all() and len(absdiff) == len(a) - 1,
        "invalid sequence",
    )
    # Sparse static masks at hard cuts are unsuitable for ranking flicker examples.
    avg = absdiff / np.maximum(coverage, 1)
    worst = int(np.where(coverage >= 0.1 * 320 * 192, avg, -1).argmax()) + 1
    indices = sorted({ref, int(ma.argmax()), int(ph.argmax()), worst - 1, worst})
    lq, pred = apply(a[indices])
    panels = torch.cat((lq, pred, ((pred - lq) * 8 + 0.5).clamp(0, 1)), dim=3)
    pixels = (panels * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    for i, pic in zip(indices, pixels, strict=True):
        require(cv2.imwrite(str(out / f"{i}.png"), pic[:, :, ::-1]), "preview write failed")
    return {
        "frames": len(a),
        "mae": float(ma.mean()),
        "max_abs": float(mx.max()),
        "mean_static_delta": float(absdiff.sum() / max(1, coverage.sum())),
        "static_pixels": int(coverage.sum()),
        "peak_phase": int(ph.argmax()),
        "p95_phase": float(np.percentile(ph, 95)),
        "max_phase": float(ph.max()),
        "peak_change": worst,
        "peak_correction": int(ma.argmax()),
        "reference": ref,
        "images": indices,
    }


def review(cache, comparison, out, variants):
    config = dataset.read(cache / "index.json")
    require(config["manifest"] == dataset.filehash(scenes.SCENES), "different scenes")
    metrics = dataset.read(comparison)
    runs = metrics["runs"]
    candidates = [runs[v]["benchmark"] for v in (variants or list(runs))]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {}
    report = {"dataset": metrics["dataset"], "scene_manifest": config["manifest"], "runs": {}}
    for e in candidates:
        path = Path(e["path"])
        require(e["sha256"] == dataset.filehash(path), "weights changed")
        name = e["variant"]
        models[name] = load_model(path).deploy().to(device)
        report["runs"][name] = {"sha256": e["sha256"], "step": e["step"], "clips": []}
    html = [
        """<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>AniMender P2 固定場景</title>
    <style>body{max-width:980px;margin:auto;background:#141b21;color:#e6f1f6;font:16px system-ui}
    h2{margin-top:2em;color:#afd9ef}img{width:100%;max-width:960px}summary{cursor:pointer;color:#a2e4d4}</style>
    <h1>P2 固定場景</h1><p>依序為動畫瘋、還原結果、差值放大 8 倍（灰色表示無變化）。比較區為 320×192，時間為原片秒數。</p>"""
    ]
    for idx, (c, box) in enumerate(zip(config["clips"], REGIONS, strict=True), 1):
        path = cache / c["file"]
        require(dataset.filehash(path) == c["sha256"] and list(box) == c["region"], "clip changed")
        a = np.load(path, mmap_mode="r")
        require(len(a) == len(c["pts"]) == 240, "incomplete clip")
        html.append(f"<h2>{idx} · {escape(c['id'])} · {escape(c['category'])}</h2>")
        for name, model in models.items():
            dest = out / name / str(idx)
            dest.mkdir(exist_ok=True, parents=True)
            result = screen(model, a, box[2], dest, device)
            report["runs"][name]["clips"].append(dict(id=c["id"], category=c["category"], **result))

            def tag(i, model_name=name, scene=idx, clip=c):
                return f'<p>{model_name} · #{i} · {clip["pts"][i] / 1e6:.3f}s</p><img loading="lazy" src="{model_name}/{scene}/{i}.png">'

            html.append(tag(box[2]))
            html.append("<details><summary>查看變化較大的幀</summary>")
            html.extend(tag(i) for i in result["images"] if i != box[2])
            html.append("</details>")
        print(idx, c["id"], flush=True)
    (out / "index.html").write_text("\n".join(html) + "</html>")
    dataset.atomic(out / "review.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/p2/clips"))
    parser.add_argument("--comparison", type=Path, default=Path("runs/p2/seed-42/comparison.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/p2/seed-42/review"))
    parser.add_argument("variants", nargs="*")
    args = parser.parse_args()
    review(args.cache, args.comparison, args.output, args.variants)
