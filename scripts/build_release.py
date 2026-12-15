"""Build the standalone GLSL files, flat shader ZIP and shared SHA256SUMS."""

import argparse
import hashlib
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAME = "AniMender-v1.0.0-GLSL.zip"
SHADERS = (
    "AniMender-Fast-x1.glsl",
    "AniMender-Fast-x2.glsl",
    "AniMender-Quality-x2.glsl",
)
ASSETS = (*SHADERS, NAME, "SHA256SUMS")
STAMP = (1980, 1, 1, 0, 0, 0)
MODE = stat.S_IFREG | 0o644


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def inputs():
    head = git("rev-parse", "--verify", "HEAD").strip().decode()
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("Build from a clean checkout")
    files = {}
    controller = git("show", head + ":examples/mpv/animender.lua")
    for name in (*SHADERS, "LICENSE"):
        path = name if name == "LICENSE" else "GLSL/" + name
        if not git("ls-tree", head, "--", path).startswith(b"100644 blob "):
            raise ValueError("Missing or invalid release file " + path)
        data = git("show", head + ":" + path)
        if name in SHADERS and digest(data).encode() not in controller:
            raise ValueError("Controller hash mismatch for " + name)
        files[name] = data
    print("Building from", head)
    return files


def checksums(folder):
    return "".join(
        f"{digest((folder / name).read_bytes())}  {name}\n" for name in (*SHADERS, NAME)
    ).encode()


def build(folder, files):
    if set(files) != {*SHADERS, "LICENSE"}:
        raise ValueError("Invalid GLSL release inputs")
    folder.mkdir(parents=True, exist_ok=True)
    for name in SHADERS:
        (folder / name).write_bytes(files[name])
    target = folder / NAME
    with zipfile.ZipFile(target, "w") as z:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, STAMP)
            info.create_system = 3
            info.external_attr = MODE << 16
            z.writestr(info, files[name], zipfile.ZIP_DEFLATED, compresslevel=9)
    (folder / "SHA256SUMS").write_bytes(checksums(folder))
    return target


def verify(folder, files):
    if set(files) != {*SHADERS, "LICENSE"}:
        raise ValueError("Invalid GLSL release inputs")
    if any((folder / n).is_symlink() or not (folder / n).is_file() for n in ASSETS):
        raise ValueError("Missing or invalid asset")
    if (folder / "SHA256SUMS").read_bytes() != checksums(folder):
        raise ValueError("Release checksum mismatch")
    for name in SHADERS:
        if (folder / name).read_bytes() != files[name]:
            raise ValueError("Standalone shader differs from Git " + name)
    with zipfile.ZipFile(folder / NAME) as z:
        if z.namelist() != sorted(files) or z.testzip():
            raise ValueError("Invalid ZIP contents")
        for item in z.infolist():
            if item.date_time != STAMP or item.external_attr >> 16 != MODE:
                raise ValueError("Bad metadata for " + item.filename)
            if z.read(item) != files[item.filename]:
                raise ValueError("Unexpected bytes for " + item.filename)
    print(checksums(folder).decode(), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "release")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    files = inputs()
    if not args.verify_only:
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            for folder in (Path(a), Path(b)):
                build(folder, files)
            verify(Path(a), files)
            args.output.mkdir(parents=True, exist_ok=True)
            for name in ASSETS:
                data = (Path(a) / name).read_bytes()
                if data != (Path(b) / name).read_bytes():
                    raise ValueError("Rebuild differed for " + name)
                with tempfile.NamedTemporaryFile(dir=args.output, delete=False) as temp:
                    temp.write(data)
                os.chmod(temp.name, 0o644)
                os.replace(temp.name, args.output / name)
    verify(args.output, files)


if __name__ == "__main__":
    main()
