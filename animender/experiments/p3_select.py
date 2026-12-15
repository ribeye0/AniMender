"""Lock the P4 loss recipe and its reviewed evidence. P4 trains new weights on D2."""

from .. import dataset
from .p3 import BRANCHES, PRIMARY, ROOT, inputs
from .p3_compare import collect
from ..qa import require


def targets(branch):
    return [
        key
        for key, weight in zip(
            ("edge_mae", "chroma_mae", "delta_mae"), BRANCHES[branch], strict=True
        )
        if weight
    ]


def improved(branch, rounds):
    for runs in rounds:
        if branch not in runs:
            return False
        candidate = runs[branch]["benchmark"]["overall"]
        control = runs["control"]["benchmark"]["overall"]
        if any(candidate[k] >= control[k] for k in targets(branch)):
            return False
    return True


def decide(root):
    source = inputs()
    decision = dataset.read(root / "decision.json")
    rounds = []
    evidence = {}
    for seed in (42, 43):
        folder = root / f"seed-{seed}"
        names = [k for k in dataset.read(folder / "comparison.json")["runs"] if k != "P2"]
        require(
            set(PRIMARY if seed == 42 else ("control", "C", "T")) <= set(names), "missing branches"
        )
        report = collect(seed, names, source, root)
        scenes = dataset.read(folder / "review/review.json")
        extra = dataset.read(folder / "diagnostics.json")
        require(scenes["dataset"] == source["dataset"], "different D1")
        for key, row in report["runs"].items():
            clip = scenes["runs"][key]
            require(
                row["benchmark"]["sha256"] == clip["sha256"] == extra[key]["sha256"]
                and len(clip["clips"]) == 12
                and all(c["frames"] == 240 for c in clip["clips"]),
                "screening mismatch",
            )
        if rounds:
            require(
                rounds[0]["config"] | {"seed": 43} == report["config"]
                and rounds[0]["runs"]["control"]["summary"]["trace"]
                != report["runs"]["control"]["summary"]["trace"],
                "invalid replication",
            )
        rounds.append(report)
        evidence[str(seed)] = {
            k: dataset.filehash(folder / k)
            for k in ("comparison.json", "diagnostics.json", "review/review.json")
        }
    runs = [r["runs"] for r in rounds]
    first = runs[0]
    chosen = decision["branch"]
    require(
        set(decision["review"]) == set(first) - {"P2"}
        and decision["review"][chosen]["visual_ok"] is True,
        "visual review missing",
    )
    eligible = {m: improved(m, runs) for m in first if m != "P2"}
    require(eligible[chosen], "target improvement not replicated")
    require(decision["evidence"] == evidence, "reviewed reports changed")
    item = first[chosen]["benchmark"]
    selection = {
        "stage": "P3",
        "dataset": source["dataset"],
        "source": source,
        "model": "fast",
        "decision": decision,
        "replicated_target_improvement": {m: v for m, v in eligible.items() if m != "control"},
        "p4": {
            "base": "fast",
            "train_from_scratch": True,
            "fine_tune_weights": None if chosen == "control" else first[chosen]["weights"],
        },
        "reference_ema": {
            "seed": 42,
            "step": item["step"],
            "path": item["path"],
            "sha256": item["sha256"],
        },
    }
    output = root / "selected.json"
    if output.exists():
        require(dataset.read(output) == selection, "P3 selection already locked")
    else:
        dataset.atomic(output, selection)
    return selection


if __name__ == "__main__":
    with dataset.lock(ROOT):
        print(decide(ROOT)["p4"])
