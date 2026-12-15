#!/usr/bin/env bash
# Run from the project root. No formal training and no held-out test evaluation.
set -euo pipefail
export OMP_NUM_THREADS=2
py=.venv/bin/python
data=${1:-data/qa/p0-verified}
out=${2:-runs/p0/verified}
if [[ -e "$out/continuous/config.json" ]]; then
    echo "Choose a fresh results directory. Existing runs are never overwritten." >&2
    exit 1
fi
mkdir -p "$out"
for split in train val; do
    "$py" -m animender.prepare --split "$split" --samples 1 --per-part --output "$data"
done
"$py" -m animender.patch_qa --patches "$data" --output "$out/qa" --split train --split val
"$py" -m animender.check_build --patches "$data" --output "$out/recovery.json"
args=(--patches "$data" --steps 200 --interval 100 --full-interval 200 --batch 4 --micro 2 --deterministic --smoke)
"$py" -m animender.train "${args[@]}" --output "$out/continuous"
"$py" -m animender.train "${args[@]}" --output "$out/resumed" --stop-at 100
"$py" -m animender.train "${args[@]}" --output "$out/resumed" --resume
"$py" -m animender.verify_resume "$out/continuous" "$out/resumed" --output "$out/resume.json"
"$py" -m animender.evaluate --patches "$data" --output "$out/metrics" "$out/"{continuous,resumed}/ema-step-000200.pt
"$py" -m animender.train --patches "$data" --frames 2 --init-ema "$out/continuous/ema-step-000200.pt" \
    --temporal .05 --fdl .05 --chroma .05 --output "$out/finetune" --steps 2 --interval 2 --batch 2 --micro 1 --smoke
"$py" -m animender.export "$out/continuous/ema-step-000200.pt" "$out/Fast-smoke.glsl"
