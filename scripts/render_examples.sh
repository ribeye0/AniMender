#!/usr/bin/env bash
# Run at 3840x2160 with no display scaling. Writes only to a fresh local folder.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-runs/examples}
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(cd "$out" && pwd -P)
rsvg-convert scripts/mpv/patterns.svg -o "$out/chart.png"
ffmpeg -nostdin -v error -loop 1 -i "$out/chart.png" -frames:v 12 \
    -vf scale=out_color_matrix=bt709:out_range=tv -pix_fmt yuv420p \
    -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
    -c:v libx264 -threads 1 -crf 24 -preset medium "$out/chart.mp4"
for mode in bilinear quality; do
    export AM_CAPTURE_MODE="$mode"
    shader=()
    if [[ "$mode" == quality ]]; then
        shader=(--glsl-shader=GLSL/AniMender-Quality-x2.glsl)
    fi
    export AM_SCREENSHOT="$out/$mode.png"
    timeout 25 mpv --no-config --pause --no-osc --osd-level=0 --no-audio \
        --vo=gpu-next --gpu-api=vulkan --hwdec=no --fullscreen --scale=bilinear --cscale=ewa_lanczos \
        --dither-depth=no --script=scripts/mpv/capture.lua \
        "${shader[@]}" "$out/chart.mp4"
    test "$(ffprobe -v error -show_entries stream=width,height -of csv=p=0 "$AM_SCREENSHOT")" = 3840,2160
    x=256
    for scene in dial night dawn; do
        ffmpeg -nostdin -v error -i "$AM_SCREENSHOT" -vf "crop=768:432:$x:864" \
            -frames:v 1 -pix_fmt rgb24 "$out/$scene-$mode.png"
        x=$((x + 1280))
    done
done
