#!/usr/bin/env bash
set -euo pipefail
project="$PWD"
base="$project/runs/p5"
name=AniMender-V1-Fast
tmp="$(mktemp -d "$base/.package-check-XXXXXXXX")"
trap 'rm -rf -- "$tmp"' EXIT
(cd "$base" && sha256sum -c "$name.zip.sha256")
unzip -q "$base/$name.zip" -d "$tmp"
cd "$tmp/$name"
sha256sum -c SHA256SUMS
unset PYTHONPATH
"$project/.venv/bin/python" -B -m animender.export weights/ema-step-020000.pt "$tmp/rebuilt.glsl"
cmp "$tmp/rebuilt.glsl" shaders/AniMender-Fast.glsl
mkdir scripts
cp "$project/scripts/mpv/mpv_probe.lua" scripts/
export ANIMENDER_TIMINGS="$tmp/timing" ANIMENDER_SNAPSHOT="$tmp/chart.png"
printf '\nimage-display-duration=5\naudio=no\nosc=no\nsid=no\nvideo-unscaled=yes\nosd-level=0\nscreenshot-format=png\nscreenshot-high-bit-depth=yes\n' >> mpv.conf
cd "$tmp"
timeout 20 "$tmp/$name/play.sh" "$project/runs/p4/screen/base-20000/chart.png"
cd "$project"
.venv/bin/python - "$tmp" <<'PY'
import json,sys,cv2,numpy as np
from pathlib import Path
from animender.experiments.p4_video import passes_ok
p=Path(sys.argv[1])
labels=[o['desc'] for o in json.loads((p/'timing').read_text().splitlines()[-1])['passes']]
assert passes_ok(labels,Path('runs/p4/AniMender-Fast.glsl')),labels
a,b=[cv2.imread(str(source),cv2.IMREAD_UNCHANGED) for source in (p/'chart.png',Path('runs/p4/screen/base-20000/chart-fast.png'))]
assert a.dtype==b.dtype==np.uint16 and np.array_equal(a,b), (a.dtype,b.dtype,a.shape,b.shape)
print('Extracted config, launcher and GLSL match P4 synthetic chart')
PY
