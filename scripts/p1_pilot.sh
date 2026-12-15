#!/usr/bin/env bash
# From the project root. Keep the timing shards separate from D1.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
D=data/qa/p1-pilot
"$py" -m animender.temporal_review
"$py" -m animender.qa --cuda
"$py" -m animender.prepare --id oregairu_s01e01 --id re_zero_shin_henshuu_ban_s01e02 \
    --id fate_hf3_movie --id prisma_illya_s04e11 --samples 64 --burst 4 --batch-size 8 --seed 42 --output "$D"
"$py" -m animender.prepare --id aru_majo_ga_shinu_made_s01e01 --id katsute_mahou_shoujo_s01e01 \
    --samples 32 --burst 1 --batch-size 8 --seed 42 --output "$D"
"$py" -m animender.patch_qa --partial --split train --split val --patches "$D" --output runs/p1/pilot
