#!/usr/bin/env bash
# Requires a graphical session. mpv plays the same 10 s scene at native size.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out=${P2_ROOT:-runs/p2}
py=.venv/bin/python
"$py" -m animender.experiments.p2 --root "$out"
bash scripts/p2_play.sh 42
"$py" -m animender.experiments.p2_review --cache "$out/clips" --comparison "$out/seed-42/comparison.json" --output "$out/seed-42/review"
