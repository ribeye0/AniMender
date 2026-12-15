"""Apply P2 eligibility, paired seed replication and speed tie-breaking."""

import argparse
from pathlib import Path

from .. import dataset, scenes
from ..model import VARIANTS
from .p2 import PATCHES, need_repeat
from ..qa import require


def speed_ok(row):
    return (
        row["size"] == [1920, 1080]
        and abs(row["fps"] - 24000 / 1001) < 0.01
        and row["samples"] >= 190
        and row["p95_ms"] < 33.4
        and row["dropped"] == row["decoder_dropped"] == 0
    )


def order(first, second=None):
    accepted = sorted((v for v in first if not v["excluded"]), key=lambda v: -v["macro_psnr"])
    if not accepted:
        return {"status": "none"}
    a = accepted[0]
    if len(accepted) == 1 or not need_repeat(a, accepted[1]):
        return {"status": "chosen", "model": a["variant"], "rule": "primary"}
    finalists = accepted[:2]
    names = [v["variant"] for v in finalists]
    if second is None:
        return {"status": "repeat", "models": names}
    require(set(second) == set(names), "wrong replication pair")
    averages = {
        v["variant"]: (v["macro_psnr"] + second[v["variant"]]["macro_psnr"]) / 2
        for v in finalists
        if not second[v["variant"]]["excluded"]
    }
    if not averages:
        return {"status": "none"}
    if len(averages) == 2 and max(averages.values()) - min(averages.values()) < 0.05:
        winner = min(finalists, key=lambda v: v["p95_ms"])["variant"]
        rule = "p95"
    else:
        winner = max(averages, key=averages.get)
        rule = "replicated_psnr"
    return {"status": "chosen", "model": winner, "rule": rule, "means": averages}


def screen(root, seed, comparison, player):
    visual = dataset.read(root / f"seed-{seed}/review/review.json")
    decisions = dataset.read(root / f"seed-{seed}/visual.json")
    require(
        visual["scene_manifest"] == dataset.filehash(scenes.SCENES)
        and visual["dataset"] == comparison["dataset"],
        "scene input mismatch",
    )
    result = {}
    for name, r in comparison["runs"].items():
        e = r["benchmark"]
        clips = visual["runs"][name]
        digest = e["sha256"]
        require(
            dataset.filehash(Path(e["path"]))
            == digest
            == clips["sha256"]
            == decisions[name]["sha256"]
            and len(clips["clips"]) == 12
            and all(c["frames"] == 240 for c in clips["clips"]),
            "incomplete review",
        )
        failures = []
        if min(e["gains"]) <= 0:
            failures.append("title_psnr")
        if not decisions[name]["ok"]:
            failures.append("visual")
        playback = player["playback"][name]
        if not speed_ok(playback):
            failures.append("speed")
        native = "native" if seed == 42 else "native-43"
        check = player["checks"][name]
        require(
            check["checkpoint"] == digest
            and playback["gpu"] == player["playback"]["off"]["gpu"]
            and playback["shader_sha256"]
            == check["shader_sha256"]
            == dataset.filehash(root / native / f"{name}.glsl"),
            "unverified GLSL",
        )
        if not check["ok"]:
            failures.append("export")
        result[name] = {
            "variant": name,
            "sha256": digest,
            "path": e["path"],
            "step": e["step"],
            "macro_psnr": e["macro_psnr"],
            "scores": e["scores"],
            "gains": e["gains"],
            "p95_ms": playback["p95_ms"],
            "excluded": failures,
            "review": decisions[name]["note"],
        }
    return result


def decide(root):
    first = dataset.read(root / "seed-42/comparison.json")
    require(set(first["runs"]) == set(VARIANTS), "four architectures required")
    with dataset.lock(PATCHES, shared=True):
        require(first["dataset"] == dataset.require_seal(PATCHES, ["train", "val"]), "D1 changed")
    player = dataset.read(root / "native/results.json")
    require(player["playback"]["off"]["gpu"] and player["checks"]["off"]["ok"], "missing reference")
    models = screen(root, 42, first, player)
    decision = order(models.values())
    record = {"dataset": first["dataset"], "initial": models, "decision": decision}
    repeat = root / "seed-43"
    if decision["status"] == "repeat" and (repeat / "visual.json").exists():
        other = dataset.read(repeat / "comparison.json")
        require(first["config"] | {"seed": 43} == other["config"], "replication config changed")
        replay = dataset.read(root / "native-43/results.json")
        require(
            replay["checks"]["off"]["ok"]
            and replay["playback"]["off"]["gpu"] == player["playback"]["off"]["gpu"]
            and (player["scene"], player["start_us"]) == (replay["scene"], replay["start_us"]),
            "replication playback mismatch",
        )
        second = screen(root, 43, other, replay)
        decision = order(models.values(), second)
        record.update(replication=second, decision=decision)
    dataset.atomic(root / "decision.json", record)
    if decision["status"] == "chosen":
        name = decision["model"]
        winner = models[name]
        output = root / "selected.json"
        locked = dict(
            record,
            stage="P2",
            seed=42,
            model=name,
            checkpoint=winner["path"],
            checkpoints=[winner["sha256"]],
            shader=str(root / f"native/{name}.glsl"),
            shader_sha256=player["playback"][name]["shader_sha256"],
        )
        if output.exists():
            require(locked == dataset.read(output), "selection already locked")
        else:
            dataset.atomic(output, locked)
    print(decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/p2"))
    decide(parser.parse_args().root)
