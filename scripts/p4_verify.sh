#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
date -Is
"$py" -u -m animender.experiments.p4_select
"$py" -u -m animender.experiments.p4_native
date -Is
"$py" -u -m animender.experiments.p4_blind final
date -Is
"$py" -u -m animender.experiments.p4_clock
date -Is
"$py" -u -m animender.experiments.p4_select --final
date -Is
