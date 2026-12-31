#!/usr/bin/env bash
# CPU-only release rehearsal from a clean checkout. No footage or GPU required.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
for program in git ffmpeg ffprobe lua luac unzip sha256sum; do
    command -v "$program" >/dev/null
done
python scripts/check_public.py
for file in scripts/*.sh; do bash -n "$file"; done
for file in examples/mpv/*.lua scripts/mpv/*.lua; do luac -p "$file"; done
python - <<'PYTEST'
import unittest
suite = unittest.defaultTestLoader.discover("tests")
result = unittest.TextTestRunner(verbosity=2).run(suite)
if result.testsRun < 120 or result.skipped or not result.wasSuccessful():
    raise SystemExit("Incomplete or failed test run")
PYTEST
python -m animender.train --help >/dev/null
python -m animender.export --help >/dev/null
python scripts/build_release.py
python scripts/build_release.py --verify-only
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
# Rebuild the reference exports and the three current shaders from locked inputs.
python -m scripts.build_startup --output "$tmp/candidates"
python -m scripts.build_startup --output "$tmp/candidates" --verify-only
(cd "$tmp/candidates" && sha256sum -c SHA256SUMS)
bundle=$(python -c 'from scripts.build_release import NAME; print(NAME)')
root=$PWD
output=$(python -c 'from scripts.build_release import OUTPUT; print(OUTPUT)')
cd "$output"
sha256sum -c SHA256SUMS
unzip -t "$bundle"
unzip -q "$bundle" -d "$tmp/shaders with spaces"
for shader in AniMender-*.glsl; do cmp "$shader" "$tmp/shaders with spaces/$shader"; done
cmp "$root/LICENSE" "$tmp/shaders with spaces/LICENSE"
