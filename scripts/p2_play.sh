#!/usr/bin/env bash
# Fullscreen mpv, no audio. Run after the corresponding training has completed.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
out=${P2_ROOT:-runs/p2}
seed=${1:-42}
case "$seed" in
  42) dir=native; count=4 ;;
  43) dir=native-43; count=2 ;;
  *) exit 2 ;;
esac
py=.venv/bin/python
mapfile -t checkpoints < <("$py" - "$out" "$seed" <<'PY'
from pathlib import Path
import sys
from animender import dataset
root=Path(sys.argv[1])
d=dataset.read(root/f"seed-{sys.argv[2]}/comparison.json")
for run in d["runs"].values():
    e=run["benchmark"]
    if dataset.filehash(Path(e["path"]))!=e["sha256"]: raise ValueError("checkpoint changed")
    print(e["path"])
PY
)
[[ ${#checkpoints[@]} -eq "$count" ]]
"$py" -m animender.player --fullscreen --output "$out/$dir" "${checkpoints[@]}"
