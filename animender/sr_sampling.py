"""Verified P9 data access and reproducible sampling diagnostics without training."""

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import numpy as np
from . import dataset
from .sr_qa import portable, require
from .sr_data import ORDER
from .sr_sources import BASE


class Inventory:
    def __init__(self, root, stage, digest, preview=False):
        self.root = Path(root)
        doc = portable(self.root, stage, digest, preview)
        tree = {
            s: defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
            for s in ("train", "val")
        }
        self.buffers = {}
        for shard in doc["files"]:
            uid = shard["id"]
            d = self.root / shard["stage"]
            records = dataset.read(d / (uid + ".json"))["records"]
            key = (shard["stage"], uid)
            require(
                key not in self.buffers and len(records) == shard["n"], "invalid shard"
            )
            self.buffers[key] = np.load(
                d / (uid + ".npy"), mmap_mode="r", allow_pickle=False
            )
            excluded = set(shard["excluded"])
            require(
                len(excluded) == len(shard["excluded"])
                and excluded <= set(range(len(records))),
                "bad exclusions",
            )
            for j, r in enumerate(records):
                if j not in excluded:
                    tree[shard["split"]][shard["family"]][uid][r["shot"]].append(
                        (key, j)
                    )
        self.tree = tree
        self.weights = doc["series_weights"]
        counts = {f: len(episodes) for f, episodes in tree["train"].items()}
        total = sum(math.sqrt(v) for v in counts.values())
        require(
            counts
            and self.weights == {f: math.sqrt(n) / total for f, n in counts.items()},
            "invalid series weights",
        )
        require(
            sum(
                len(ss)
                for split in tree.values()
                for fam in split.values()
                for ep in fam.values()
                for ss in ep.values()
            )
            == doc["kept"],
            "invalid inventory",
        )

    def sample(self, seed, n):
        rng = np.random.default_rng(seed)
        names = sorted(self.weights)
        indices = rng.choice(len(names), size=n, p=[self.weights[f] for f in names])
        choices = {
            name: [list(shots.items()) for shots in self.tree["train"][name].values()]
            for name in names
        }

        def choose(values):
            return values[int(rng.integers(len(values)))]

        for index in indices:
            name = names[index]
            shot, items = choose(choose(choices[name]))
            key, j = choose(items)
            yield name, shot, key, j

    def read(self, batch):
        """Group reads by shard and index while preserving sampler order."""
        result = [None] * len(batch)
        for i in sorted(range(len(batch)), key=lambda i: batch[i][2:]):
            _, _, key, j = batch[i]
            result[i] = self.buffers[key][j]
        return result

    def validation(self):
        """Each title contributes equal mass, including titles of different lengths."""
        val = self.tree["val"]
        for family, episodes in val.items():
            total = sum(len(v) for shots in episodes.values() for v in shots.values())
            for shots in episodes.values():
                for shot, items in shots.items():
                    for key, j in items:
                        yield (family, shot, key, j), 1 / (len(val) * total)


def evaluation_groups(book, rows):
    """Keep fixed development clips. Reduce the weight of recurring footage."""
    clips = book["clips"]
    length = np.array([(c["frames"] + 3) // 4 for c in clips])
    vectors = np.split(np.asarray(book["descriptors"]), length.cumsum()[:-1])
    require(
        all(len(f) == n for f, n in zip(vectors, length, strict=True)),
        "descriptor mismatch",
    )
    dev = [i for i, c in enumerate(clips) if c["kind"] == "development"]
    clusters = defaultdict(list)
    for i in dev:
        fam = rows[clips[i]["id"]][1080]["split_group"]
        require(rows[clips[i]["id"]][1080]["split"] == "val", "wrong eval split")
        matches = [
            g
            for g in clusters[fam]
            if any((vectors[i] @ vectors[j].T).max() > 0.984 for j in g)
        ]
        group = [i]
        for g in matches:
            group.extend(g)
            clusters[fam].remove(g)
        clusters[fam].append(group)
    result = []
    for family, groups in clusters.items():
        for group in groups:
            result.append(
                dict(
                    family=family,
                    ids=[clips[i]["id"] for i in group],
                    per_clip_weight=1 / (len(clusters) * len(groups) * len(group)),
                )
            )
    return result


def audit(inv):
    batch = list(inv.sample(42, 5000 * 32))
    counts = Counter(r[0] for r in batch)
    distinct = Counter(f for f, uid, shot in {(f, k[1], s) for f, s, k, j in batch})
    valid = defaultdict(float)
    for (family, _, _, _), mass in inv.validation():
        valid[family] += mass
    require(
        all(abs(w - 1 / len(valid)) < 1e-8 for w in valid.values()),
        "unbalanced validation",
    )
    probe = batch[:32] + [batch[0]]
    for sample, (_, _, key, j) in zip(inv.read(probe), probe, strict=True):
        require(np.array_equal(sample, inv.buffers[key][j]), "lost batch order")
    return dict(counts=counts, unique_shots=distinct, validation=dict(valid))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=ORDER, required=True)
    p.add_argument("--digest", required=True)
    p.add_argument("--root", type=Path, default=BASE / "shards")
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    print(audit(Inventory(a.root, a.stage, a.digest, a.preview)))
