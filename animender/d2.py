"""Build D2 training shards and copy the sealed D1 validation set."""

import argparse
from pathlib import Path

from . import d1

FOLDER = Path("data/patches/v1-d2")
OUTPUT = Path("data/qa/v1-d2")
D1 = Path("data/patches/v1-d1")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    d1.run(FOLDER, D1, OUTPUT, args.workers, "d2")
