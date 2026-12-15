"""Create a local portable x1 package only after the original native gates pass."""

import os
import shutil
import tempfile
import zipfile
from pathlib import Path

from .. import dataset as d
from .p5_accept import NATIVE, decide
from .p5_lock import P4, ROOT, SELECTION, locked
from .p5_score import REPORT
from ..qa import require


def inventory(decision):
    train = Path("data/patches/v1-d2")
    with d.lock(train, shared=True):
        sources = d.rows()
        original = d.inventory(train, [r for r in sources if r["split"] != "test"])
    test = d.read(ROOT / "inventory.json")
    require(
        d.digest(original) == decision["train"] and d.digest(test) == decision["test"],
        "source seal",
    )
    shards = original["shards"] | test["shards"]
    require(len(shards) == len(sources) == 211, "incomplete source list")
    for r in sources:
        item = shards[r["id"]]
        require(item["spec"]["split"] == r["split"], "bad split")
        item.update(
            series=r["series_id"],
            season=r["season"],
            episode=r["episode"],
            title=r["title"],
        )
    return dict(d2=original["plan"], test=test["plan"], shards=shards)


def assemble(target, decision):
    require(
        decision["status"] == "accepted_x1" and all(decision["gates"].values()), "release on hold"
    )
    src = d.read(SELECTION)
    files = {
        "weights/ema-step-020000.pt": Path(src["checkpoint"]),
        "shaders/AniMender-Fast.glsl": Path(src["shader"]),
        "reports/training.json": P4 / "base/config.json",
        "reports/test.csv": REPORT.with_suffix(".csv"),
        "reports/test.json": REPORT,
        "reports/native.json": NATIVE / "results.json",
        "reports/timing.csv": P4 / "clock/results.csv",
        "reports/test_scenes.json": Path("data/manifests/test_scenes.json"),
        "reports/decision.json": ROOT / "decision.json",
        "LICENSE": Path("LICENSE"),
    }
    for name in ("__init__.py", "model.py", "export.py"):
        files["animender/" + name] = Path("animender") / name
    for name, src_path in files.items():
        dest = target / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src_path, dest)
    # Keep the historical, offline P5 fixture independent of the public GLSL release.
    (target / "mpv.conf").write_text(
        "vo=gpu-next\ngpu-api=vulkan\nhwdec=no\nscale=ewa_lanczos\ndither-depth=no\n"
        "glsl-shader=~~/shaders/AniMender-Fast.glsl\n"
    )
    (target / "README.md").write_text("# P5 local Fast ×1 verification fixture\n")
    (target / "play.sh").write_text(
        '#!/usr/bin/env bash\nset -eu\ncd -- "$(dirname -- "$0")"\n'
        'exec mpv --config-dir="$PWD" -- "$@"\n'
    )
    (target / "play.sh").chmod(0o755)
    require(
        d.filehash(target / "weights/ema-step-020000.pt") == decision["checkpoint"]
        and d.filehash(target / "shaders/AniMender-Fast.glsl") == decision["shader"],
        "changed weights",
    )
    spec = locked()["spec"]
    d.atomic(
        target / "reports/environment.json",
        {k: spec[k] for k in ("tools", "version", "mpv", "torch", "options", "artcnn")},
    )
    d.atomic(target / "reports/inventory.json", inventory(decision))
    entries = sorted(p for p in target.rglob("*") if p.is_file())
    sums = "".join(f"{d.filehash(p)}  {p.relative_to(target)}\n" for p in entries)
    (target / "SHA256SUMS").write_text(sums)
    for p in entries:
        if p.name != "play.sh":
            p.chmod(0o644)


def package():
    decision = decide()
    require(decision["status"] == "accepted_x1", "release on hold")
    name = decision["release"]
    folder = ROOT / name
    zpath = ROOT / (name + ".zip")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        target = Path(tmp) / name
        assemble(target, decision)
        archive = Path(tmp) / zpath.name
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for p in sorted(target.rglob("*")):
                if p.is_file():
                    info = zipfile.ZipInfo(str(p.relative_to(tmp)), (2026, 12, 14, 0, 0, 0))
                    info.external_attr = p.stat().st_mode << 16
                    z.writestr(
                        info, p.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
                    )
        with zipfile.ZipFile(archive) as z:
            require(z.testzip() is None, "bad archive")
        if folder.exists():
            require(
                all(
                    (folder / p.relative_to(target)).read_bytes() == p.read_bytes()
                    for p in target.rglob("*")
                    if p.is_file()
                ),
                "different package",
            )
        else:
            target.rename(folder)
        if zpath.exists():
            require(d.filehash(zpath) == d.filehash(archive), "archive differs")
        else:
            os.replace(archive, zpath)
    checksum = d.filehash(zpath)
    zpath.with_suffix(".zip.sha256").write_text(f"{checksum}  {zpath.name}\n")
    print(zpath, checksum)


if __name__ == "__main__":
    with d.lock(ROOT):
        package()
