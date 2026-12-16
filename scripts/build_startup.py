"""Build both locked GLSL candidates without training data, a GPU or a network.

Run python -m scripts.build_startup. Use --source with a directory of official
reference shaders from commit aad9a21 for an offline build. Use --exported
with a directory containing unrolled/ and radv/ for packaging EMA exports.
The output is a staging area, separate from GLSL/ and the public release.
"""

import argparse
import hashlib
import io
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

from animender import sr_channels
from scripts import build_release

ROOT = Path(__file__).resolve().parents[1]
BASE = "aad9a21abeacb57e93408efbe384ac5c39c8fd47"
TARGETS = ("unrolled", "radv")
# Lock the tested binaries independently of the generator. Bumping one
# requires a new pixel and playback check on both tested drivers.
EXPECTED = {
    "Fast-x1": {
        "unrolled": "58523d4aa1e6fa8a14808be9156e5093232d64e8f7193b7013910e2b0dd983d2",
        "radv": "ee92fca44312d41a3f87370a4a75220dd504b5f315fde46c2347d1e104ce4684"
    },
    "Fast-x2": {
        "unrolled": "d80fca97cae958c134113ba307862159b665f18d79f176c24a2ee98793eddae3",
        "radv": "160fab8875af38ce628405020b97f96e1eb84585f867ad2b2bccc7d645ca0ee4"
    },
    "Quality-x2": {
        "unrolled": "305edf283e46708ff0b7c677f945f6eac96330b16c1d31d8164f5df2edc85494",
        "radv": "3fa6ed14d04a6d260a1eef4c45544535a682d71b1f27877dbd42adfab1f0a2e1"
    }
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def baseline(name, source):
    if source is not None:
        return (source / name).read_bytes()
    try:
        return subprocess.check_output(
            ["git", "show", f"{BASE}:GLSL/{name}"], cwd=ROOT, stderr=subprocess.PIPE
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise ValueError(
            "Missing reference commit aad9a21. Use --source with its GLSL directory."
        ) from exc


def candidates(*, source=None, exported=None):
    if source is not None and exported is not None:
        raise ValueError("Choose a single input directory")
    files = {}
    for model in sorted(sr_channels.MODELS):
        name = f"AniMender-{model}.glsl"
        if exported is None:
            original = baseline(name, source)
        for target in TARGETS:
            path = f"{target}/{name}"
            if exported is None:
                data = sr_channels.optimize(original, model, compact=target == "radv")
            else:
                data = (exported / path).read_bytes()
            if digest(data) != EXPECTED[model][target]:
                raise ValueError("Unexpected candidate bytes for " + path)
            files[path] = data
    files["SHA256SUMS"] = "".join(
        f"{digest(data)}  {name}\n" for name, data in sorted(files.items())
    ).encode("ascii")
    return files


def verify(output, files):
    paths = list(output.rglob("*"))
    if output.is_symlink() or any(p.is_symlink() for p in paths):
        raise ValueError("Symlinks are not allowed in candidate directories")
    if {p.relative_to(output).as_posix() for p in paths if not p.is_dir()} != set(files):
        raise ValueError("Missing or extra candidate files")
    for name, data in files.items():
        path = output / name
        if not path.is_file() or path.read_bytes() != data:
            raise ValueError("Candidate mismatch for " + name)


def build(output, files):
    # Never repurpose an existing source directory or repair drift silently.
    if output.exists() or output.is_symlink():
        verify(output, files)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "shaders"
        for name, data in files.items():
            dest = stage / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        verify(stage, files)
        os.rename(stage, output)


def bundles(output):
    """Read both complete sets from staging, never the current shipping shaders."""
    files = candidates(exported=output)
    verify(output, files)
    archives = {}
    for target in TARGETS:
        inputs = {name: files[f"{target}/{name}"] for name in build_release.SHADERS}
        inputs["LICENSE"] = (ROOT / "LICENSE").read_bytes()
        stream = io.BytesIO()
        build_release.write_zip(stream, inputs)
        with zipfile.ZipFile(stream) as archive:
            if archive.namelist() != sorted(inputs) or any(
                archive.read(name) != data for name, data in inputs.items()
            ):
                raise ValueError("Invalid candidate archive")
        archives[f"AniMender-candidate-{target}.zip"] = stream.getvalue()
    return archives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--source", type=Path, help="Reference GLSL directory from aad9a21")
    group.add_argument("--exported", type=Path, help="Two complete, pre-exported target trees")
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "candidates")
    parser.add_argument(
        "--bundles", type=Path, help="Separate directory for two rehearsal ZIPs"
    )
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.bundles:
        a, b = args.output.resolve(), args.bundles.resolve()
        if a.is_relative_to(b) or b.is_relative_to(a):
            parser.error("Use disjoint output and bundle directories")
    files = candidates(source=args.source, exported=args.exported)
    if not args.verify_only:
        build(args.output, files)
    verify(args.output, files)
    print(files["SHA256SUMS"].decode(), end="")
    if args.bundles:
        archives = bundles(args.output)
        if not args.verify_only:
            build(args.bundles, archives)
        verify(args.bundles, archives)


if __name__ == "__main__":
    main()
