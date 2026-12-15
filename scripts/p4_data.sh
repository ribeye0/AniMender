#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u -m animender.d2 --workers 3
.venv/bin/python -u -m animender.d1_qa --profile d2 --folder data/patches/v1-d2 --output data/qa/v1-d2
