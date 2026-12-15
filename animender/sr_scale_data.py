"""Frozen nested samples and asynchronous RGB16 input for the scale experiments."""

import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from . import dataset
from .sr_data import commit
from .sr_qa import require
from .sr_train import BATCH, assemble, fixed_json, split_pixels

AUX = 4
SMALL = 256


def subset(shots, cap, uid):
    """Choose one patch per shot, then second patches, etc. Same pool for both seeds."""
    import hashlib

    seed = int(hashlib.sha256(uid.encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(seed)
    values = [
        (rank, rng.random(), shot, entries[i])
        for shot, entries in shots.items()
        for rank, i in enumerate(rng.permutation(len(entries)))
    ]
    result = defaultdict(list)
    for _, _, shot, row in sorted(values)[:cap]:
        result[shot].append(row)
    return dict(result)


def pools(inv, cap=None):
    result = {}
    for family, eps in inv.tree["train"].items():
        result[family] = {
            uid: subset(shots, cap, uid) for uid, shots in sorted(eps.items())
        }
    return result


def draw(inv, pool, steps, seed, aux=False):
    """Pair family, episode, temporal position and flip decisions across data treatments."""
    width = AUX if aux else BATCH
    n = steps * width
    rng = np.random.default_rng([seed, 123, int(aux)])
    names = sorted(pool)
    family = rng.choice(len(names), n, p=[inv.weights[k] for k in names])
    u = rng.random((n, 3))
    trace = np.empty((n, 5), dtype="<i4")
    trace[:, 2:4] = rng.integers(0, 2, (n, 2))
    keys = sorted(inv.buffers)
    ix = {k: i for i, k in enumerate(keys)}
    episodes = np.empty(n, dtype=np.int32)
    counts = {}
    for k, f in enumerate(names):
        ids = np.flatnonzero(family == k)
        counts[f] = len(ids)
        eps = list(pool[f].items())
        selected = (u[ids, 0] * len(eps)).astype(int)
        for j, (uid, shots) in enumerate(eps):
            idx = ids[selected == j]
            require(len(shots) > 0, "empty episode")
            episodes[idx] = ix[next(iter(shots.values()))[0][0]]
            items = list(shots.items())
            for pos in idx:
                shot, entries = items[int(u[pos, 1] * len(items))]
                key, index = entries[int(u[pos, 2] * len(entries))]
                trace[pos, 0] = ix[key]
                trace[pos, 1] = index
                trace[pos, 4] = shot
    # A given episode can span several incremental files.
    episodes = np.unique([k[1] for k in keys], return_inverse=True)[1][episodes]
    meta = {
        "keys": [list(k) for k in keys],
        "counts": counts,
        "draws": n,
        "candidates": sum(
            len(r)
            for eps in pool.values()
            for shots in eps.values()
            for r in shots.values()
        ),
        "unique": len(set(zip(trace[:, 0], trace[:, 1]))),
        "shots": len(set(zip(episodes, trace[:, 4]))),
    }
    return trace.reshape(steps, width, 5), meta


def freeze(root, name, trace, meta):
    path = root / (name + ".npy")
    if not path.exists():
        commit(path, trace, len(trace))
    require(
        np.array_equal(trace, np.load(path, allow_pickle=False)), "sample order changed"
    )
    info = root / (name + ".json")
    fixed_json(info, meta)
    return {"trace": dataset.filehash(path), "mapping": dataset.filehash(info)}


def plan(root, inv, aux, steps, seed):
    traces = {}
    seals = {}
    for name, inventory, cap in (
        ("small", inv, SMALL),
        ("expanded", inv, None),
        ("aux", aux, None),
    ):
        pool = pools(inventory, cap)
        t, m = draw(inventory, pool, steps, seed, name == "aux")
        seals[name] = freeze(root, name, t, m)
        traces[name] = t
    small, expanded = traces["small"], traces["expanded"]
    uids = np.unique([k[1] for k in sorted(inv.buffers)], return_inverse=True)[1]
    require(
        np.array_equal(uids[small[:, :, 0]], uids[expanded[:, :, 0]])
        and np.array_equal(small[:, :, 2:4], expanded[:, :, 2:4]),
        "unpaired treatments",
    )
    return traces, seals


def validation(inv):
    rows = defaultdict(list)
    for item, _ in inv.validation():
        family, _, key, _ = item
        rows[family, key[1]].append(item)
    require(len(rows) == 24 and len({f for f, _ in rows}) == 2, "validation membership")
    result = {}
    for k, items in sorted(rows.items()):
        order = np.random.default_rng(42).permutation(len(items))
        records = inv.read([items[i] for i in order])

        def pixels(field, records=records):
            return (
                torch.from_numpy(np.stack([v[field] for v in records]))
                .cuda()
                .float()
                .permute(0, 1, 4, 2, 3)
                / 65535
            )

        result[k] = pixels("p540"), pixels("hq")
    return result


def assemble_aux(arrays, indices, buf):
    host = buf.numpy()
    for i in np.lexsort((indices[:, 1], indices[:, 0])):
        k, j, t = indices[i, :3]
        record = arrays[k][j]
        host[i, 0] = record["p1080"][t]
        host[i, 1] = record["hq"][t]
    return buf


def split_aux(raw, flips):
    x = raw.float() / 65535
    x = torch.where(flips[:, None, None, None, None], x.flip(3), x)
    return x.permute(1, 0, 4, 2, 3).unbind(0)


def stream(inv, aux, trace, neighbor, start, stop, depth=6):
    """Multiple read-ahead slots. Consumer synchronizes the GPU before resuming the generator."""
    require(0 <= start < stop <= len(trace) and depth >= 1, "batch window")
    arrays = [inv.buffers[k] for k in sorted(inv.buffers)]
    extra = (
        [aux.buffers[k] for k in sorted(aux.buffers)] if neighbor is not None else []
    )
    slots = [
        torch.empty(BATCH, 138240, dtype=torch.uint16, pin_memory=True)
        for _ in range(depth)
    ]
    aux_slots = (
        [
            torch.empty(AUX, 2, 192, 192, 3, dtype=torch.uint16, pin_memory=True)
            for _ in range(depth)
        ]
        if extra
        else []
    )

    def flips(t):
        return torch.as_tensor(
            t[start:stop, :, 3].copy(), dtype=torch.bool, device="cuda"
        )

    primary = flips(trace)
    secondary = flips(neighbor) if extra else None

    def pack(i):
        a = assemble(arrays, trace[i], slots[i % depth])
        b = assemble_aux(extra, neighbor[i], aux_slots[i % depth]) if extra else None
        return a, b

    with ThreadPoolExecutor(depth) as workers:
        pending = {
            i: workers.submit(pack, i) for i in range(start, min(stop, start + depth))
        }
        for i in range(start, stop):
            t = time.perf_counter()
            a, b = pending.pop(i).result()
            wait = time.perf_counter() - t
            pair = split_pixels(a.cuda(non_blocking=True), primary[i - start])
            help_pair = (
                split_aux(b.cuda(non_blocking=True), secondary[i - start])
                if extra
                else None
            )
            yield i + 1, wait, (*pair, help_pair)
            if i + depth < stop:
                pending[i + depth] = workers.submit(pack, i + depth)
