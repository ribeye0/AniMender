#!/usr/bin/env bash
# Run from the project root on the complete, approved D1 dataset.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=.venv/bin/python
out=${1:-runs/p2/smoke}
micro=${2:-16}
mkdir -p "$out"
args=(--variant fast --patches data/patches/v1-d1 --steps 200 --interval 100 --full-interval 200
      --batch 32 --micro "$micro" --seed 42 --deterministic --smoke)
"$py" -m animender.train "${args[@]}" --output "$out/continuous"
"$py" -m animender.train "${args[@]}" --output "$out/resumed" --stop-at 100
"$py" -m animender.train "${args[@]}" --output "$out/resumed" --resume
"$py" -m animender.verify_resume "$out/continuous" "$out/resumed" --output "$out/resume.json"
"$py" -m animender.export "$out/continuous/ema-step-000200.pt" "$out/Fast-smoke.glsl"
