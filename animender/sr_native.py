"""Offline estimates of vertical resampling traces. Never relabel unknowns as native."""

from functools import lru_cache
from pathlib import Path
import hashlib, subprocess
import cv2
import numpy as np
from . import dataset
from .sr_sources import BASE, thumb_path, index

HEIGHTS = sorted(
    set(range(540, 961, 15)) | {576, 648, 704, 768, 800, 832, 864, 873, 896, 912, 944}
)
KERNELS = ("linear", "catmull-rom", "cubic")
BANDS = (142, 390, 630)


@lru_cache(None)
def residual_operator(h, k, y):
    """Local least squares inverse and re-projection, using original half-pixel phase."""
    t = (np.arange(y, y + 128) + 0.5) * h / 1080 - 0.5
    d = np.abs(t[:, None] - np.arange(int(t[0]) - 1, int(t[-1]) + 3))
    if k == "linear":
        mat = np.clip(1 - d, 0, 1)
    else:
        a = -0.5 if k == "catmull-rom" else -0.75
        mat = np.where(
            d < 1,
            (a + 2) * d**3 - (a + 3) * d**2 + 1,
            np.where(d < 2, a * (d - 1) * (d - 2) ** 2, 0.0),
        )
    # Squared residual after projecting onto the range of the forward resize.
    return np.float32((np.eye(len(t)) - mat @ np.linalg.pinv(mat, rcond=1e-7))[8:-8])


def estimate(frame):
    if frame.shape != (1080, 1920):
        raise ValueError("expected source luma grid")
    regions = []
    for y in BANDS:
        band = frame[y : y + 128, 100:1820].astype(np.float32)
        for x, g in enumerate(np.array_split(band, 2, axis=1)):
            # Sample columns containing structure, ignoring clipped and flat areas.
            columns = g[:, ::7]
            keep = (
                (columns.std(0) > 7)
                & ((columns >= 247).mean(0) < 0.4)
                & ((columns <= 5).mean(0) < 0.4)
            )
            if keep.sum() < 12:
                continue
            sample = np.ascontiguousarray(columns[:, keep])
            curves = {}
            best = (0, None, None)
            for k in KERNELS:

                def error(h):
                    return float(np.abs(residual_operator(h, k, y) @ sample).mean())

                e = {h: error(h) for h in HEIGHTS}
                for h in HEIGHTS:
                    if h - 15 in e and h + 15 in e and e[h] > min(e[h - 15], e[h + 15]):
                        continue
                    l = e.setdefault(h - 4, error(h - 4))
                    r = e.setdefault(h + 4, error(h + 4))
                    prominence = 1 - (e[h] + 0.015) / (min(l, r) + 0.015)
                    if prominence > best[0]:
                        best = (prominence, h, k)
                curves[k] = {str(h): round(v, 5) for h, v in sorted(e.items())}
            regions.append(
                dict(
                    band=y,
                    column=x,
                    confidence=round(best[0], 4),
                    height=best[1] if best[0] > 0.25 else None,
                    kernel=best[2],
                    errors=curves,
                )
            )
    return regions


def classify(results):
    from collections import Counter

    heights = Counter()
    kernels = Counter()
    for bands in results:
        heights.update({r["height"] for r in bands if r["height"]})
        kernels.update((r["height"], r["kernel"]) for r in bands if r["height"])
    stable = [
        h
        for h, n in heights.items()
        if n >= 2 and sum(v for (z, _), v in kernels.items() if z == h) >= 4
    ]
    if len(stable) > 1:
        return "mixed", None, None
    if not stable:
        return "unknown", None, None
    h = stable[0]
    k = max(KERNELS, key=lambda k: kernels[h, k])
    return "candidate", h, k


def calibration():
    rng = np.random.default_rng(42)
    out = []
    for case in ["native", "linear", "cubic", "mixed", "overlay", "compressed", "flat"]:
        samples = []
        for _ in range(3):
            a = rng.integers(40, 220, (1080, 1920), dtype=np.uint8)

            def scaled(h, mode):
                return cv2.resize(
                    a[:h, : h * 16 // 9], (1920, 1080), interpolation=mode
                )

            b = scaled(720, cv2.INTER_LINEAR)
            if case == "native":
                b = a
            if case == "cubic":
                b = scaled(810, cv2.INTER_CUBIC)
            if case == "mixed":
                b[:, 960:] = scaled(810, cv2.INTER_CUBIC)[:, 960:]
            if case == "overlay":
                cv2.putText(
                    b, "FHD TEXT", (410, 480), cv2.FONT_HERSHEY_SIMPLEX, 5, 250, 8
                )
            if case == "compressed":
                b = cv2.imdecode(
                    cv2.imencode(".jpg", b, [cv2.IMWRITE_JPEG_QUALITY, 92])[1], 0
                )
            if case == "flat":
                b[:] = 128
            samples.append(estimate(b))
        state, height, k = classify(samples)
        out.append(dict(case=case, state=state, height=height, kernel=k))
    return out


def luma(path, times):
    """No chroma interpolation or image resizing. Return precisely requested PTS."""
    import tempfile

    pts = sorted(set(times))
    cond = "+".join("eq(pts,%d)" % p for p in pts)
    with tempfile.NamedTemporaryFile() as ts:
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-threads",
                "3",
                "-copyts",
                "-ss",
                str(max(0, pts[0] / 1e6 - 0.4)),
                "-i",
                path,
                "-filter_threads",
                "1",
                "-map",
                "0:v:0",
                "-vf",
                f"settb=AVTB,select='{cond}',extractplanes=y,format=gray",
                "-frames:v",
                str(len(pts)),
                "-fps_mode",
                "passthrough",
                "-enc_time_base",
                "filter",
                "-stats_enc_pre",
                ts.name,
                "-stats_enc_pre_fmt",
                "{pts}",
                "-threads",
                "1",
                "-f",
                "rawvideo",
                "-",
            ],
            timeout=60,
        )
        if list(map(int, ts.read().split())) != pts:
            raise ValueError("luma PTS mismatch")
    return np.frombuffer(raw, np.uint8).reshape(len(pts), 1080, 1920)


def select_three(c, z, thumb):
    start = c["start_us"]
    end = start + int(1e6 * c["duration_s"])
    ok = np.flatnonzero(
        (z["lq_pts_us"] >= start) & (z["lq_pts_us"] < end) & (z["status"] == 1)
    )
    if not len(ok):
        raise ValueError("no frames")
    block = thumb[z["hq_frame"][ok]]
    shots = np.split(
        np.arange(len(ok)),
        np.flatnonzero(np.abs(np.diff(block.astype(np.int16), axis=0)).mean(1) > 19)
        + 1,
    )
    chosen = max(shots, key=len)
    out = [chosen[0]]
    while len(out) < 3:
        delta = np.min(
            [np.abs(block[chosen].astype(np.int16) - block[j]).mean(1) for j in out],
            axis=0,
        )
        if delta.max() < 0.5:
            break
        out.append(chosen[int(delta.argmax())])
    return ok[sorted(out)]


def study(out):
    out.mkdir(exist_ok=True, parents=True)
    rows = {r["id"]: r for r in dataset.rows()}
    results = []
    for c in dataset.read(BASE / "selection.json")["book"]["clips"]:
        if c["kind"] != "development":
            continue
        uid = c["id"]
        r = rows[uid]
        z = index(r, Path("data/alignment"))
        with np.load(thumb_path(r["hq_path"], Path("data/alignment"))) as a:
            ii = select_three(c, z, a["frames"])
        for side, path in [("lq", r["lq_paths"][0]), ("hq", r["hq_path"])]:
            pts = z[side + "_pts_us"][ii].tolist()
            frames = luma(path, pts)
            unique = {hashlib.sha256(a.tobytes()).hexdigest(): a for a in frames}
            res = [estimate(a) for a in unique.values()]
            tag, h, k = classify(res)
            dataset.atomic(out / f"{uid}-{side}.json", dict(pts=pts, frames=res))
            results.append(
                dict(id=uid, side=side, count=len(res), state=tag, height=h, kernel=k)
            )
            dataset.atomic(out / "summary.json", results)


if __name__ == "__main__":
    out = Path("runs/p9/native")
    out.mkdir(exist_ok=True, parents=True)
    cal = calibration()
    print(cal, flush=True)
    dataset.atomic(out / "calibration.json", cal)
    study(out)


def sections(out, rows, samples):
    """Per-edition measurements at manually classified timestamps, outside the blind set."""
    out.mkdir(exist_ok=True, parents=True)
    reports = []
    book = dataset.read(BASE / "selection.json")["book"]["clips"]
    for sample in samples:
        uid = sample["id"]
        row = rows[uid][1080]
        z = index(row)
        with np.load(thumb_path(row["hq_path"])) as data:
            thumb = data["frames"]
        for name, sec in sample["sections"].items():
            t = int(sec * 1e6)
            if any(
                c["id"] == uid
                and c["kind"] == "blind"
                and c["start_us"] - 3e6
                < t
                < c["start_us"] + (c["duration_s"] + 3) * 1e6
                for c in book
            ):
                raise ValueError("reserved clip")
            ii = select_three(dict(start_us=t, duration_s=1.5), z, thumb)
            for side, path in [("hq", row["hq_path"]), ("lq", row["lq_paths"][0])]:
                if np.any(z["lq_part"][ii] != 0):
                    raise ValueError("requires single part")
                pts = z[side + "_pts_us"][ii].tolist()
                unique = {}
                for p, a in zip(pts, luma(path, pts), strict=True):
                    unique.setdefault(hashlib.sha256(a.tobytes()).hexdigest(), (p, a))
                res = [estimate(a) for p, a in unique.values()]
                tag, h, k = classify(res)
                key = f"{uid}-{name}-{side}"
                dataset.atomic(
                    out / (key + ".json"),
                    dict(pts=[p for p, a in unique.values()], frames=res),
                )
                reports.append(
                    dict(
                        id=uid,
                        section=name,
                        side=side,
                        production_note=sample.get("production"),
                        edition_note=sample.get("edition")
                        if side == "hq"
                        else "stream",
                        source=sample.get("citation"),
                        count=len(res),
                        state=tag,
                        height=h,
                        kernel=k,
                    )
                )
    dataset.atomic(out / "summary.json", reports)
