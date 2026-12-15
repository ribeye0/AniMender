#!/usr/bin/env bash
# Train from scratch in independent directories. Restart from the last saved interval.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
out=${P2_ROOT:-runs/p2}
seed=${1:-42}
shift || true
if [[ $# == 0 && "$seed" == 42 ]]; then set -- baseline rep fast quality; fi
if [[ $# == 0 ]]; then echo "Specify variants for a replication" >&2; exit 1; fi
py=.venv/bin/python
micro=$("$py" - "$out" <<'PY'
from pathlib import Path
import sys
from animender import dataset
root=Path(sys.argv[1])/"smoke"
data=Path("data/patches/v1-d1")
cfg=dataset.read(root/"continuous/config.json")
key=dataset.read(data/"approved.json")["dataset"]
test=dataset.read(root/"resume.json")
if (not (root/"Fast-smoke.glsl").stat().st_size or test["dataset"]!=key
    or test["steps"]!=200 or test["samples"]!=6400 or cfg["seed"]!=42
    or dataset.read(data/"approved.json")["profile"]!="d1"):
    raise ValueError("D1 resume or export check failed")
print(cfg["micro"])
PY
)
for variant in "$@"; do
    run="$out/seed-$seed/$variant"
    flags=()
    if [[ -e "$run/last.pt" ]]; then flags=(--resume); fi
    echo "$(date -Is) start $variant seed $seed"
    "$py" -u -m animender.train --variant "$variant" --patches data/patches/v1-d1 \
      --seed "$seed" --steps 5000 --interval 500 --full-interval 1000 --batch 32 --micro "$micro" \
      --output "$run" "${flags[@]}"
    echo "$(date -Is) finish $variant seed $seed"
done
