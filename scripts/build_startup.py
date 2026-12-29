"""Build both locked GLSL candidates without training data, a GPU or a network.

Run python -m scripts.build_startup. Use --source with a directory of official
Fast shaders from commit aad9a21 for an offline build. Use --exported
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
    "Restore-x1": {
        "unrolled": "65f33357139cacdbb38877c90c99b04e22f0429ab4b27fd6abef63f028c86b71",
        "radv": "d7b68ad2ef971fb18dbe39f3b9f2afd579c0d919b0ffefd32d1d01cbcc229c18"
    },
    "Fast-x2": {
        "unrolled": "b7c4b7f2ef3869562d205bf565b32b24936cae514e46b4972a49251fd2c5e0fe",
        "radv": "5af7cbea591da2efd4d59ba7830ed2ce19e2edb5a86ee92e3352346e65c88875"
    },
    "Quality-x2": {
        "unrolled": "17399a36f53ba23be813309b3810fa4402731a58f79c5b8cbc8860a4221dec06",
        "radv": "9d7f16bb80c7e86fcd5beba426615fb326213f9740db8763bb04ffd0e9eb378d"
    }
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def baseline(name, source):
    # The pinned input predates the user-facing rename.
    name = name.replace("AniMender-Restore-x1.", "AniMender-Fast-x1.")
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


def quality_model(path=ROOT / "animender/n32.fp16.hex"):
    """Read N32-303 fused convolutions in layer order (OIHW, bias), little-endian FP16."""
    import numpy as np
    import torch
    from animender.model import N32

    raw = bytes.fromhex(path.read_text(encoding="ascii"))
    if digest(raw) != "51197fc5624299439fe4e02ebc61858339f8446def09e54c3046841a85c0e3cd":
        raise ValueError("N32 weight mismatch")
    weights = torch.from_numpy(np.frombuffer(raw, dtype="<f2").astype("float32"))
    model = N32().deploy()
    with torch.no_grad():
        sizes = [p.numel() for p in model.parameters()]
        for param, src in zip(model.parameters(), weights.split(sizes), strict=True):
            param.copy_(src.view_as(param))
    return model


def candidates(*, source=None, exported=None):
    if source is not None and exported is not None:
        raise ValueError("Choose a single input directory")
    files = {}
    for model in sorted(sr_channels.MODELS):
        name = f"AniMender-{model}.glsl"
        if exported is None:
            if model == "Quality-x2":
                from animender.export import deployment_shader

                quality = quality_model()
            else:
                original = baseline(name, source)
        for target in TARGETS:
            path = f"{target}/{name}"
            if exported is not None:
                data = (exported / path).read_bytes()
            elif model == "Quality-x2":
                data = deployment_shader(quality, target=target).encode("ascii")
            else:
                data = sr_channels.optimize(original, model, compact=target == "radv")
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
