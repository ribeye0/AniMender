"""Launch one local SDR file with an explicitly chosen experimental x2 shader."""

import argparse
from pathlib import Path
import subprocess
from .color import probe, resolve


def eligible(stream, assume_bt709=False):
    if (stream.get("width"), stream.get("height")) != (1920, 1080):
        return False
    try:
        tags = resolve(stream)
    except (KeyError, ValueError):
        return False
    return (
        assume_bt709
        or not {"color_transfer", "color_primaries", "color_space"}.intersection(
            tags["assumed"]
        )
    ) and tags["color_space"] == "bt709"


def options(source, shader, assume_bt709=False):
    # The shader checks the target on every hook, including after a window resize.
    cmd = [
        "mpv",
        "--no-config",
        "--vo=gpu-next",
        "--gpu-api=vulkan",
        "--hwdec=no",
        "--scale=ewa_lanczos",
        "--dither-depth=no",
        "--vid=1",
        "--autoload-files=no",
        "--no-resume-playback",
    ]
    if eligible(probe(str(source)), assume_bt709):
        cmd += ["--glsl-shader=" + str(Path(shader).resolve(strict=True))]
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("shader", type=Path)
    parser.add_argument(
        "--assume-bt709",
        action="store_true",
        help="allow manually reviewed, untagged BT.709 SDR",
    )
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    if not source.is_file():
        parser.error("expected one local video")
    return subprocess.call(
        [
            *options(source, args.shader, args.assume_bt709),
            "--fullscreen",
            "--",
            str(source),
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
