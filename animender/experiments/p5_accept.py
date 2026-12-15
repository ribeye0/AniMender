"""Cross-check actual GPU capture logs, test evidence, and release gates."""

from pathlib import Path

from .. import dataset as d
from .p4_video import ART, passes_ok
from .p5_lock import P4, ROOT, TITLES, locked, once
from .p5_native import title_scores
from .p5_scenes import FROZEN, scenes
from .p5_score import REPORT, REVIEW, scored
from ..qa import require

NATIVE = ROOT / "native"
VISUAL = ROOT / "visual.json"
BLIND = ROOT / "blind"


def verify_frames(folder, c, shader, size):
    data = d.read(folder / "frames.json")
    require(len(data) == 240 and passes_ok(data[0]["passes"], shader), "missing frames or shader")
    for i, (r, pts) in enumerate(zip(data, c["lq_pts_us"], strict=True), 1):
        require(
            r["frame"] == i
            and (r["w"], r["h"]) == size
            and r["passes"] == data[0]["passes"]
            and abs(1e6 * r["pts"] - pts) <= 2,
            "mismatched PTS or rendering",
        )


def numerical(r):
    require(
        r["frames"] == 240 and (r["subtitle_errors"] is not None) == (r["category"] == "subtitles"),
        "missing region",
    )
    ok = 0 <= r["fold_max"] <= 1e-5
    for err, n in [(r["errors"], 1920 * 1080), (r["subtitle_errors"], 320 * 192)]:
        if err is None:
            continue
        require(err["n"] == n * 240 * 3, "wrong region size")
        passed = 0 <= err["mae"] <= 1 / 255 and 0 <= err["p99_upper"] <= 2 / 255
        require(passed == err["ok"], "invalid error gate")
        ok = ok and passed
    require(r["ok"] == ok, "clip gate mismatch")
    return ok


def native_evidence(spec, clips):
    result = d.read(NATIVE / "results.json")
    selected = spec["spec"]["model"]
    require(
        result["shader"] == selected["shader_sha256"] and len(result["clips"]) == 12, "wrong shader"
    )
    video = ROOT / "video"
    if not (video / "1/index.json").exists():
        video = ROOT / "video-evidence"
    flags = []
    for i, (c, r) in enumerate(zip(clips, result["clips"], strict=True), 1):
        ref = video / str(i)
        dest = NATIVE / str(i)
        key = d.digest(
            [d.filehash(FROZEN), selected, c, d.filehash(Path("animender/experiments/p5_native.py"))]
        )
        require(
            d.read(dest / "check.json") == r
            and r["key"] == key
            and r["id"] == c["id"]
            and r["category"] == c["category"]
            and r["gpu"] == selected["gpu"]
            and r["reference"] == d.filehash(ref / "index.json")
            and r["frames_hash"] == d.filehash(dest / "frames.json"),
            "native artifact mismatch",
        )
        verify_frames(ref, c, None, (1920, 1080))
        verify_frames(dest, c, Path(selected["shader"]), (1920, 1080))
        flags.append(numerical(r))
    require(
        title_scores(result["clips"]) == result["titles"] and all(flags) == result["ok"],
        "title mismatch",
    )
    return result


def blind_evidence(spec, clips):
    selected = spec["spec"]["model"]
    media = d.read(BLIND / "clips.json")
    require(len(media) == 12 and (BLIND / "index.html").is_file(), "missing comparison")
    for i, (c, m) in enumerate(zip(clips, media, strict=True), 1):
        require(
            m["media"] == d.filehash(BLIND / f"{i}.webm")
            and (BLIND / f"{i}.png").exists()
            and m["frame"] == c["region"][2]
            and all(c[k] == m[k] for k in ("id", "category", "description")),
            "invalid clip",
        )
        for tag, shader in (("fast", Path(selected["shader"])), ("artcnn", ART), ("off", None)):
            folder = BLIND / "raw" / str(i)
            raw = d.read(folder / (tag + ".json"))
            x, y, _ = c["region"]
            require(
                raw["spec"]["clip"] == d.digest(c)
                and raw["gpu"] == selected["gpu"]
                and raw["spec"]["box"] == [(x + 32) * 2, (y + 32) * 2, 640, 384]
                and raw["spec"]["shader"] == (d.filehash(shader) if shader else None),
                "wrong 4K source",
            )
            verify_frames(folder / tag, c, shader, (3840, 2160))
    require(
        d.digest([media, spec["order"]]) in (BLIND / "index.html").read_text(), "wrong comparison"
    )


def gates(score, native, visual, clock):
    require(set(score["series"]) == set(native["titles"]) == set(TITLES), "missing title")
    trials = [r for r in clock["rows"] if r["mode"].startswith("native") and r["shader"] == "fast"]
    require(
        not clock["pilot"]
        and len(trials) == 6
        and {(r["mode"], r["round"]) for r in trials}
        == {(m, i) for m in ("native24", "native30") for i in (1, 2, 3)},
        "missing timings",
    )
    return dict(
        patches=all(s["gain_db"] > 0 for s in score["series"].values()),
        native=all(s["output"] > s["raw"] for s in native["titles"].values()),
        numerical=native["ok"],
        visual=visual["ok"] is True,
        playback=all(
            r["elapsed"] >= 300
            and r["warmup"] >= 30
            and r["dropped"] == r["decoder_dropped"] == 0
            and r["p95_ms"] < (33.4 if r["mode"] == "native24" else 26.7)
            for r in trials
        ),
    )


def decide():
    spec = locked()
    clips = scenes()
    score = scored()
    for name, sha in d.read(REVIEW)["code"].items():
        require(d.filehash(Path(__file__).with_name(name)) == sha, "test implementation changed")
    native = native_evidence(spec, clips)
    visual = d.read(VISUAL)
    require(
        visual["native"] == d.filehash(NATIVE / "results.json") and visual["notes"].strip(),
        "stale visual review",
    )
    checks = gates(score, native, visual, d.read(P4 / "clock/results.json"))
    selected = spec["spec"]["model"]
    result = dict(
        stage="P5",
        status="accepted_x1" if all(checks.values()) else "hold",
        gates=checks,
        release="AniMender-V1-Fast",
        checkpoint=selected["checkpoints"][0],
        shader=selected["shader_sha256"],
        gpu=selected["gpu"],
        train=selected["dataset"],
        test=score["dataset"],
        blind_preference="not_rated",
        evidence={
            str(p): d.filehash(p)
            for p in [
                REPORT,
                REPORT.with_suffix(".csv"),
                VISUAL,
                NATIVE / "results.json",
                REVIEW,
                FROZEN,
                ROOT / "lock.json",
                ROOT / "inventory.json",
                P4 / "clock/results.json",
            ]
        },
    )
    once(ROOT / "decision.json", result)
    return result


if __name__ == "__main__":
    with d.lock(ROOT):
        print(decide()["status"])
        blind_evidence(locked(), scenes())
        print("4K playback sources verified")
