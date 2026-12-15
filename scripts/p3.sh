#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
exec .venv/bin/python -u -m animender.experiments.p3 "$@"
