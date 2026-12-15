#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=.venv/bin/python
out=${P2_ROOT:-runs/p2}
mapfile -t models < <("$py" - "$out" <<'PY'
import json,sys
from pathlib import Path
d=json.loads((Path(sys.argv[1])/"decision.json").read_text())["decision"]
if d["status"]!="repeat":raise ValueError("no replication requested")
print(*d["models"],sep="\n")
PY
)
[[ ${#models[@]} -eq 2 ]]
bash scripts/p2_train.sh 43 "${models[@]}"
"$py" -m animender.experiments.p2 --root "$out" --seed 43 "${models[@]}"
"$py" -m animender.experiments.p2_review --cache "$out/clips" --comparison "$out/seed-43/comparison.json" --output "$out/seed-43/review"
