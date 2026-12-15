"""Reuse P11 development inputs and timestamps for both P12.1 arms."""

import argparse
from pathlib import Path
from animender import dataset
from animender.sr_qa import require
from animender.sr_first_resize import ARMS, VARIANT, ROOT, REFERENCE
from animender.sr_review import assess
from .verify_screen import run


def main(root, reference, vulkan=False):
    require(
        dataset.filehash(reference / "native" / "manifest.json")
        == dataset.read(reference / "review" / "diagnostics.json")["manifest"],
        "changed input",
    )
    folders = {arm: root / arm / VARIANT for arm in ARMS}
    for arm, path in folders.items():
        require(
            dataset.read(path / "final.json")["metrics"]
            == dataset.read(root / "proxy.json")[arm],
            "unexpected results",
        )
    if vulkan:
        run(root, reference=reference, candidates=folders)
    else:
        assess(root, reference=reference, candidates=folders)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=REFERENCE)
    p.add_argument("--vulkan", action="store_true")
    a = p.parse_args()
    main(a.out, a.reference, a.vulkan)
