#!/usr/bin/env bash
# Reconcile paired D1 runs, then screen the final EMA checkpoints on fixed scenes.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
seed="${1:-42}"
if (( $# )); then shift; fi
.venv/bin/python -u -m animender.experiments.p3_compare --seed "$seed" "$@"
.venv/bin/python -u -m animender.experiments.p3_metrics --seed "$seed"
