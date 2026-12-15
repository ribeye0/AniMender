"""Check native GPU rendering on every validation frame, including subtitle pixels."""

import math
from pathlib import Path

import numpy as np
import torch

from .. import dataset
from ..export import load_model
from .p2_scenes import REGIONS
from .p4_video import CACHE, ROOT, capture, clips, prepare
from ..qa import require
from ..spatial import SAFE


def tensor(v):
    return (
        torch.tensor(np.ascontiguousarray(v), device="cuda", dtype=torch.float32).permute(2, 0, 1)[
            None
        ]
        / 65535
    )


class Errors:
    """Histogram in RGB16 units, rounded up for a conservative percentile."""

    def __init__(self):
        self.n = 0
        self.sums = []
        self.peaks = []
        self.hist = np.zeros(1025, dtype=np.int64)

    def add(self, e):
        self.n += e.numel()
        self.sums.append(e.sum(dtype=torch.float64))
        self.peaks.append(e.max())
        # Convert only the binned integers to CPU. Bin 1024 includes all larger errors.
        bins = (e * 65535).ceil().clamp_max_(1024).short().cpu().numpy()
        self.hist += np.bincount(bins.ravel(), minlength=len(self.hist))

    def finish(self):
        require(self.n > 0 and self.hist.sum() == self.n, "missing error samples")
        idx = int(np.searchsorted(np.cumsum(self.hist), math.ceil(0.99 * self.n)))
        p99 = idx / 65535 if idx < 1024 else 1.0
        mae = torch.stack(self.sums).sum().item() / self.n
        return {
            "n": self.n,
            "mae": mae,
            "p99_upper": p99,
            "maximum": torch.stack(self.peaks).max().item(),
            "ok": mae <= 1 / 255 and p99 <= 2 / 255,
        }


@torch.inference_mode()
def measure(model, fused, folder, info, rendered, region):
    left = np.load(folder / "input.npy", mmap_mode="r")
    right = np.load(folder / "target.npy", mmap_mode="r")
    require(
        len(left) == len(right) == len(rendered) == 240 and len(info["fits"]) == 120,
        "incomplete capture",
    )
    all_pixels = Errors()
    subs = Errors() if info["category"] == "subtitles" else None
    sums = []
    folds = []
    for i, frame in enumerate(rendered):
        inp = tensor(left[i])
        out = tensor(frame)
        pred = fused(inp)
        folds.append((model(inp) - pred).abs().max())
        err = (pred.clamp(0, 1) - out).abs()
        all_pixels.add(err)
        if subs:
            x, y, _ = region
            subs.add(err[..., y + 32 : y + 224, x + 32 : x + 352])
        x, y, r, b = info["fits"][i // 2]["box"]
        tx, ty = SAFE[:2]
        target = tensor(right[i, y - ty : b - ty, x - tx : r - tx])
        sums.append(torch.stack([((a[..., y:b, x:r] - target) ** 2).mean() for a in (inp, out)]))
    raw, after = torch.stack(sums).double().mean(0).cpu().tolist()
    rec = {
        "frames": len(left),
        "id": info["id"],
        "category": info["category"],
        "fold_max": torch.stack(folds).max().item(),
        "errors": all_pixels.finish(),
        "subtitle_errors": subs.finish() if subs else None,
        "raw_mse": raw,
        "output_mse": after,
        "gain_db": 10 * math.log10(raw / after),
    }
    rec["ok"] = (
        rec["fold_max"] <= 1e-5
        and rec["errors"]["ok"]
        and (not subs or rec["subtitle_errors"]["ok"])
    )
    return rec


def run():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    candidate = dataset.read(ROOT / "candidate.json")
    pt = Path(candidate["path"])
    shader = ROOT / "AniMender-Fast.glsl"
    require(
        dataset.filehash(pt) == candidate["sha256"]
        and dataset.filehash(shader) == candidate["shader_sha256"],
        "candidate changed",
    )
    model = load_model(pt).cuda()
    fused = model.deploy()
    rows = []
    for i, (clip, region) in enumerate(zip(clips(), REGIONS, strict=True), 1):
        folder = CACHE / str(i)
        info = prepare(clip, folder)
        dest = ROOT / "native" / str(i)
        key = dataset.digest([candidate, info, dataset.filehash(Path(__file__))])
        report = dest / "check.json"
        if report.exists():
            row = dataset.read(report)
            require(key == row["key"], "stale comparison")
        else:
            with capture(clip, dest, shader) as (pixels, gpu):
                require(gpu == info["gpu"], "GPU mismatch")
                row = measure(model, fused, folder, info, pixels, region)
                row.update(key=key, gpu=gpu)
            del pixels
            dataset.atomic(report, row)
        print(i, row["gain_db"], row["errors"], row["ok"], flush=True)
        rows.append(row)
    titles = {}
    for name in sorted({r["id"].split("_s01e")[0] for r in rows}):
        matches = [r for r in rows if r["id"].startswith(name + "_s01e")]
        require(len(matches) == 6, "wrong title coverage")
        titles[name] = {
            k: -10 * math.log10(np.mean([r[k + "_mse"] for r in matches]))
            for k in ("raw", "output")
        }
    result = {
        "candidate": candidate,
        "clips": rows,
        "titles": titles,
        "ok": all(r["ok"] for r in rows),
    }
    dataset.atomic(ROOT / "native/results.json", result)
    print(titles, result["ok"], flush=True)


if __name__ == "__main__":
    with dataset.lock(ROOT / "native"):
        run()
