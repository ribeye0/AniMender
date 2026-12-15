"""Internal Fast ×2 checks. No result here authorizes a release."""

from statistics import mean

from ..sr_qa import require
from .p13_render import GPU
from .p13_speed import LIMIT

ORDER = ("sr-a", "sr-b", "sr-b", "sr-a")
DISPLAY_DEVICE = "amd"
MAX_LOSS_DB = 0.15
MAX_RATIO = 1.10
MIN_GAIN = 0.05


def quality(scores, diagnostics):
    a, b, base = [scores[k]["titles"] for k in ("sr-a", "sr-b", "bicubic")]
    require(len(a) == 2 and a.keys() == b.keys() == base.keys(), "title coverage")
    require(diagnostics["frames"] == 1152 and len(diagnostics["clips"]) == 24,
            "clip coverage")
    delta = {k: a[k]["psnr"] - b[k]["psnr"] for k in a}
    beats = {k: a[k]["psnr"] > base[k]["psnr"] for k in a}
    macro = diagnostics["macro"]
    ratios = {
        k: macro["sr-a"][k] / macro["sr-b"][k]
        for k in ("static_delta", "overshoot_fraction", "border")
    }
    proxy_ok = all(beats.values()) and all(v >= -MAX_LOSS_DB for v in delta.values())
    clips_ok = all(0 <= v <= MAX_RATIO for v in ratios.values())
    return dict(delta_db=delta, beats_bicubic=beats, ratios=ratios,
                proxy_ok=proxy_ok, clips_ok=clips_ok, passed=proxy_ok and clips_ok)


def performance(sessions):
    """Evaluate only the RX 9070 XT, including when reading older session sets."""
    require(DISPLAY_DEVICE in sessions, "missing RX 9070 XT measurements")
    rows = sessions[DISPLAY_DEVICE]
    require(tuple(r["mode"] for r in rows) == ORDER, "incomplete counterbalance")
    require(all(r["gpu"] == GPU for r in rows), "unexpected display GPU")
    require(all(0 < r["p95_ms"] < float("inf") for r in rows), "invalid timing")
    p95 = {
        k: mean(r["p95_ms"] for r in rows if r["mode"] == k)
        for k in ("sr-a", "sr-b")
    }
    gain = 1 - p95["sr-a"] / p95["sr-b"]
    realtime = all(
        r["p95_ms"] <= LIMIT and r["dropped"] == r["decoder_dropped"] == 0
        for r in rows
    )
    result = dict(
        gpu=GPU, p95_ms=p95, gain=gain, realtime=realtime,
        faster=gain >= MIN_GAIN, passed=realtime and gain >= MIN_GAIN,
    )
    return dict(devices={DISPLAY_DEVICE: result}, passed=result["passed"])
