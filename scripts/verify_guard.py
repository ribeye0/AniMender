"""Verify exported guards on a 4K Vulkan surface, paused at fixed timestamps."""

import cv2

from animender import dataset
from animender.sr_guard import guarded_shader
from animender.sr_qa import require

from .review_guard import OUT, P11, SMALL, models, precision
from .verify_screen import run
from .verify_sr import capture, chart, compare


def main():
    verify(OUT, SMALL, models())


def verify(root, weights, nets):
    precision()
    out = root / "vulkan"
    out.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for k, m in nets.items():
        glsl = root / (k + ".glsl")
        glsl.write_text(guarded_shader(m))
        hashes[k] = dataset.filehash(glsl)
    dataset.atomic(
        root / "exports.json",
        {
            "weights": dataset.read(weights / "final.json")["checkpoint"],
            "shaders": hashes,
        },
    )

    def prepared(k):
        glsl = root / (k + ".glsl")
        require(dataset.filehash(glsl) == hashes[k], "changed shader")
        return nets[k], glsl

    src = out / "chart.png"
    require(cv2.imwrite(str(src), chart()[:, :, ::-1]), "chart")
    native, _ = capture(out, "native", src, small=True)
    results = {
        k: compare(out, "chart-" + k, src, None, native, *prepared(k), "cuda")
        for k in nets
    }
    dataset.atomic(out / "chart.json", results)
    run(root, reference=P11, candidates=nets, prepared=prepared)


if __name__ == "__main__":
    main()
