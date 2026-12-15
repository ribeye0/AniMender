"""P12.1 paired production resize ablation on the P11 screen inventory."""

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import hashlib

import numpy as np
import torch

from . import dataset
from .sr_data import commit
from .sr_production import BLOCK, N, verify
from .sr_qa import require
from .sr_sources import BASE
from .sr_sampling import Inventory
from .sr_train import (
    BATCH,
    STEPS,
    INTERVAL,
    SEED,
    Engine,
    RECIPE,
    fixed_json,
    setup,
    load_checked,
    run_variant,
    validation_data,
    runtime,
    assemble,
)

ROOT = Path("runs/p12.1")
REFERENCE = Path("runs/p11")
ARMS = ("direct", "stretch")
VARIANT = "sr-b"


class Synthetic:
    def __init__(self, records, arm):
        require(arm in ARMS, "unknown arm")
        self.records = records
        self.arm = arm

    def __getitem__(self, index):
        entry = self.records[index]
        # The base loader expects RGB16, with time as the leading axis.
        return {
            "p540": entry[self.arm][None].astype(np.uint16) * 257,
            "hq": entry["hq"][None].astype(np.uint16) * 257,
        }


def mix_order(old, nkeys):
    """Replace slots 4,8,...,32. Both microbatches get 12 real + 4 synthetic."""
    trace = old.reshape(-1, BATCH, 5).copy()
    ids = np.arange(len(trace) * 8).reshape(len(trace), 8)
    target = trace[:, 3::4]
    target[:, :, 0] = nkeys + ids // BLOCK
    target[:, :, 1] = ids % BLOCK
    target[:, :, 2] = 0
    target[:, :, 4] = ids
    return trace


def combine(inv, blocks, arm):
    buffers = dict(inv.buffers)
    keys = sorted(buffers)
    extra = [("synthetic", f"{j:03}") for j in range(len(blocks))]
    buffers.update({k: Synthetic(a, arm) for k, a in zip(extra, blocks, strict=True)})
    require(sorted(buffers) == keys + extra, "shard index mismatch")
    return SimpleNamespace(buffers=buffers)


def audit_order(inv, trace, old, blocks):
    real = np.arange(BATCH) % 4 != 3
    require(
        np.array_equal(trace[:, real], old.reshape(STEPS, BATCH, 5)[:, real]),
        "changed real samples",
    )
    require(
        np.array_equal(trace[:, :, 3], old.reshape(STEPS, BATCH, 5)[:, :, 3]),
        "changed augmentation",
    )
    keys = sorted(inv.buffers)
    synth = trace[:, ~real].reshape(-1, 5)
    require(
        np.array_equal((synth[:, 0] - len(keys)) * BLOCK + synth[:, 1], np.arange(N))
        and (synth[:, 2] == 0).all(),
        "lost synthetic index",
    )
    dist = Counter()
    for arm, other in [("direct", "stretch")]:
        arrays = [
            [raw.buffers[k] for k in sorted(raw.buffers)]
            for raw in [combine(inv, blocks, v) for v in (arm, other)]
        ]
        for step in (0, 999, 1000, 4999):
            a, b = [
                assemble(
                    arr, trace[step], torch.empty((32, 138240), dtype=torch.uint16)
                ).numpy()
                for arr in arrays
            ]
            require(
                np.array_equal(a[real], b[real])
                and np.array_equal(a[:, 27648:], b[:, 27648:]),
                "unmatched training examples",
            )
            require(
                (a[~real, :27648] != b[~real, :27648]).any(1).all(), "missing treatment"
            )
    for field in ("quality", "side", "kernel", "text"):
        dist[field] = dict(Counter(str(int(x)) for a in blocks for x in a[field]))
    return dict(
        steps=STEPS,
        real=int(real.sum() * STEPS),
        synthetic=N,
        composition=dict(dist),
        keys=[list(k) for k in sorted(combine(inv, blocks, "direct").buffers)],
        slots="every fourth from position 4",
    )


def fingerprint(model):
    digest = hashlib.sha256()
    for name, t in model.state_dict().items():
        digest.update(name.encode())
        digest.update(t.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_gate(root, config):
    results = {}
    for arm in ARMS:
        path = root / arm / VARIANT / "step-001000.pt"
        state = load_checked(path, dict(config, arm=arm, variant=VARIANT))
        meta = dataset.read(path.with_suffix(".json"))
        require(
            state["step"] == 1000
            and state["scheduler"]["T_max"] == STEPS
            and meta["fusion"] <= 1e-5,
            "gate",
        )
        require(
            len(meta["quick"]["episodes"]) == 8 and len(meta["quick"]["titles"]) == 2,
            "quick subset",
        )
        results[arm] = dict(
            checkpoint=meta["checkpoint"],
            quick=meta["quick"]["macro"],
            summary=meta["summary"],
        )
    return dict(models=results, config=dataset.digest(config))


def run(root, reference, digest, limit):
    setup()
    prev = dataset.read(reference / "experiment.json")
    require(
        prev["recipe"] == RECIPE and prev["recipe"]["seed"] == SEED,
        "different P11 recipe",
    )
    inv = Inventory(BASE / "shards", "screen", prev["seal"])
    require(sum(map(len, inv.tree["train"].values())) == 64, "screen split")
    order = reference / "order.npy"
    require(
        prev["order"] == dataset.filehash(order)
        and prev["mapping"] == dataset.filehash(reference / "order.json"),
        "P11 order",
    )
    require(
        sorted(inv.buffers)
        == [tuple(k) for k in dataset.read(reference / "order.json")["keys"]],
        "P11 shard mapping",
    )
    old = np.load(order, allow_pickle=False)
    trace = mix_order(old, len(inv.buffers))
    blocks = verify(digest)
    data = audit_order(inv, trace, old, blocks)
    fixed_json(root / "order.json", data)
    path = root / "order.npy"
    if not path.exists():
        commit(path, trace, len(trace))
    require(np.array_equal(np.load(path, allow_pickle=False), trace), "order drift")
    env = runtime(torch.device("cuda"))
    for name, expected in prev["runtime"]["code"].items():
        require(
            dataset.filehash(Path(__file__).with_name(name + ".py")) == expected,
            "P11 code changed: " + name,
        )
    initial = fingerprint(Engine(VARIANT).model)
    config = dict(
        recipe=RECIPE,
        real_seal=prev["seal"],
        synthetic_seal=digest,
        order=dataset.filehash(path),
        mapping=dataset.filehash(root / "order.json"),
        reference=dataset.filehash(reference / "experiment.json"),
        source=dataset.filehash(Path(__file__)),
        runtime=env,
        initial=initial,
    )
    fixed_json(root / "experiment.json", config)
    val = validation_data(inv)
    if limit == STEPS:
        require(
            dataset.read(root / "gate.json") == validate_gate(root, config),
            "unverified gate",
        )
    for arm in ARMS:
        print(arm, limit, flush=True)
        require(
            fingerprint(Engine(VARIANT).model) == initial, "mismatched initialization"
        )
        (root / arm).mkdir(exist_ok=True)
        run_variant(
            root / arm,
            VARIANT,
            combine(inv, blocks, arm),
            dict(config, arm=arm),
            trace,
            val,
            limit,
        )
    if limit == INTERVAL:
        fixed_json(root / "gate.json", validate_gate(root, config))
    else:
        methods = {"p11": reference, **{k: root / k for k in ARMS}}
        scores = {
            k: dataset.read(r / VARIANT / "final.json")["metrics"]
            for k, r in methods.items()
        }
        for group in ("titles", "episodes"):
            counts = [
                {i: v["pairs"] for i, v in row[group].items()}
                for row in scores.values()
            ]
            require(
                counts[0] == counts[1] == counts[2] and sum(counts[0].values()) == 503,
                "incompatible validation data",
            )
        fixed_json(root / "proxy.json", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("gate", "finish"))
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=REFERENCE)
    p.add_argument("--digest", required=True)
    args = p.parse_args()
    with dataset.lock(args.out):
        run(
            args.out,
            args.reference,
            args.digest,
            INTERVAL if args.action == "gate" else STEPS,
        )
