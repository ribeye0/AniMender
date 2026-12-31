"""Prepare the local mpv gpu-next cache with synthetic 1080p SDR video.

Run once per Vulkan device after changing shaders, mpv or drivers. Two black
fullscreen playbacks verify cache access. Use the same display and cache as playback.
This tool never edits the user's mpv.conf or copies driver cache binaries.
"""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

MODELS = ("Fast-x2", "Quality-x2", "Restore-x1")
VIDEO = (
    "av://lavfi:color=black:size=1920x1080:rate=24000/1001:duration=0.5,"
    "format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
)
# A successful exit alone doesn't tell us whether the scale gate was met.
# Inspect actual fresh passes for each playlist item, after window negotiation.
PROBE = """
local seen, active = false, false
mp.register_event("start-file", function() seen, active = false, false end)
mp.register_event("playback-restart", function() active = true end)
mp.register_event("end-file", function() active = false end)
mp.add_periodic_timer(0.025, function()
    if seen or not active then return end
    local passes = mp.get_property_native("vo-passes") or {}
    local list = mp.get_property_native("glsl-shaders") or {}
    local name = (list[1] or ""):match("AniMender%-([%w%-]+)%.glsl$")
    if not name or #list ~= 1 then return end
    local kind = name == "Restore-x1" and "V1" or "x2"
    local layers = {}
    for _, pass in ipairs(passes.fresh or {}) do
        local index = pass.desc:match("AniMender "..kind.." layer (%d+)")
        if index then layers[tonumber(index)] = true end
    end
    local quality = name == "Quality-x2"
    for i = 0, (quality and 11 or 7) do if not layers[i] then return end end
    if quality then
        local history, edges = false, false
        for _, pass in ipairs(passes.fresh or {}) do
            history = history or pass.desc:find("AniMender history and cut", 1, true)
            edges = edges or pass.desc:find("AniMender motion-aware edges", 1, true)
        end
        if not history or not edges then return end
    end
    seen = true
    mp.msg.info("AM_READY "..name)
end)
"""


def command(folder, config, models, device=None, cache=None):
    args = [
        "mpv",
        f"--config-dir={config}",
        "--vo=gpu-next",
        "--gpu-api=vulkan",
        "--gpu-shader-cache=yes",
        "--fullscreen",
        "--no-audio",
        "--no-sub",
        "--no-osc",
        "--no-input-default-bindings",
        "--no-input-terminal",
        "--osd-level=0",
        "--hwdec=no",
        "--scale=ewa_lanczossharp",
        "--cscale=ewa_lanczos",
        "--no-linear-upscaling",
        "--no-sigmoid-upscaling",
        "--dither-depth=no",
        "--focus-on=never",
        f"--script={config / 'probe.lua'}",
        f"--log-file={config / 'mpv.log'}",
    ]
    if device:
        args.append("--vulkan-device=" + device)
    if cache:
        args.append(f"--gpu-shader-cache-dir={cache.resolve()}")
    for model in models:
        shader = (folder / f"AniMender-{model}.glsl").resolve(strict=True)
        args.append("--{")
        args.extend([f"--glsl-shaders={shader}", VIDEO, "--}"])
    return args


def validate(log, models, device=None):
    devices = set(re.findall(r"Device Name: ([^\r\n]+)", log))
    if len(devices) != 1 or (device and device not in devices):
        raise ValueError(f"Unexpected Vulkan device {sorted(devices)} (requested {device})")
    ready = re.findall(r"\[i\]\[probe\] AM_READY ([\w-]+)\s*$", log, re.MULTILINE)
    if ready != list(models):
        raise ValueError(
            f"Expected the complete active pipeline for each of {list(models)}, saw {ready}. "
            "Check shaders and display size (at least 2496x1404 for x2)."
        )
    # A cache hit may avoid a write. Only count completed operations.
    keys = {}
    for op in ("load", "save"):
        keys[op] = set(re.findall(
            rf"cache_{op}_obj: key\((\w+)\), .*{op} time\(", log
        ))
    if not (keys["load"] or keys["save"]):
        raise ValueError("No evidence of disk cache access in the mpv log.")
    return devices.pop(), keys


def prime(folder, models=MODELS, device=None, cache=None):
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="animender-") as tmp:
        cfg = Path(tmp)
        (cfg / "probe.lua").write_text(PROBE, encoding="utf-8")
        args = command(folder, cfg, models, device, cache)

        def run():
            result = subprocess.run(args, check=False, timeout=45, capture_output=True)
            if result.returncode:
                raise RuntimeError(
                    result.stderr.decode(errors="replace")[-1000:]
                    or result.stdout.decode(errors="replace")[-1000:]
                )
            return validate((cfg / "mpv.log").read_text(errors="replace"), models, device)

        gpu, first = run()
        second_gpu, second = run()
        reused = (first["save"] | first["load"]) & second["load"]
        if gpu != second_gpu or not reused:
            raise ValueError("Could not confirm cache reuse on the same GPU.")
        return gpu, len(first["save"]), len(reused)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Directory containing AniMender GLSL files"
    )
    parser.add_argument("--device", help="Exact mpv Vulkan device name")
    parser.add_argument(
        "--cache-dir", type=Path, help="Override mpv's default shader cache"
    )
    parser.add_argument(
        "--model", action="append", choices=MODELS, help="Repeat to select models"
    )
    args = parser.parse_args()
    models = tuple(dict.fromkeys(args.model or MODELS))
    try:
        gpu, writes, hits = prime(args.folder, models, args.device, args.cache_dir)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Cache preparation failed. {error}\n")
    print(f"Primed {', '.join(models)}. GPU {gpu}. Cache writes {writes}, reused keys {hits}.")


if __name__ == "__main__":
    main()
