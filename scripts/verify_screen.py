"""Offline Vulkan/PyTorch comparison of P11 end-step EMA shaders on the two P10 scenes."""

import argparse
from pathlib import Path

import torch

from animender import dataset
from animender.export import load_model, shader
from animender.model import SR_VARIANTS
from animender.sr_qa import require
from animender.sr_sources import BASE

from .verify_sr import capture, compare


def run(root, *, reference=None, candidates=None, step=5000, prepared=None):
    reference = root if reference is None else reference
    folders = {v: root / v for v in SR_VARIANTS} if candidates is None else candidates
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    clipbook = dataset.read(reference / "native" / "manifest.json")
    require(
        dataset.filehash(BASE / "selection.json") == clipbook["selection"],
        "changed selection",
    )
    clips = [c for c in clipbook["clips"] if c["baseline"]]
    planned = {
        c["id"]
        for c in dataset.read(BASE / "selection.json")["book"]["clips"]
        if c["baseline"] and c["kind"] == "development"
    }
    require(
        len(clips) == 2 and {c["id"] for c in clips} == planned, "unexpected material"
    )
    rows = {r["id"]: r for r in dataset.rows()}
    out = root / "vulkan"
    out.mkdir(exist_ok=True)
    report = {}
    for c in clips:
        uid = c["id"]
        path = rows[uid]["lq_paths"][0]
        require(rows[uid]["split"] == "val", "wrong split")
        for i, j in enumerate(c["samples"]):
            pts = c["pts"][j]
            tag = f"{uid}-{i}"
            native, stamp = capture(out, tag + "-native", path, pts=pts, small=True)
            require(native.shape == (1080, 1920, 3), "wrong reference size")
            for v, folder in folders.items():
                if prepared is not None:
                    model, glsl = prepared(v)
                else:
                    model = load_model(folder / f"ema-step-{step:06}.pt")
                    glsl = folder / (model.variant + ".glsl")
                    require(
                        dataset.filehash(glsl)
                        == dataset.read(folder / "final.json")["shader"]
                        and shader(model) == glsl.read_text(),
                        "unexpected shader",
                    )
                key = tag + "-" + v
                result = compare(out, key, path, pts, native, model, glsl, "cuda")
                report[key] = dict(**result, pts_us=pts, gpu=stamp["gpu"])
                dataset.atomic(out / "partial.json", report)
    require(len(report) == 6 * len(folders), "missing snapshots")
    dataset.atomic(out / "results.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/p11"))
    run(parser.parse_args().out)
