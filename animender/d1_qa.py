"""Audit sealed D1 shards and build a compact queue for visual review."""

import argparse
import hashlib
from collections import Counter
from contextlib import nullcontext
from html import escape
from pathlib import Path

import cv2
import numpy as np

from . import d1_crops, dataset
from .d1 import CONFIGS, D2_CONFIGS, D2_RULES
from .d1_sampling import inspect, summarize
from .qa import require
from .temporal_review import check_reviews


def text_score(left, right):
    """Rank LQ-only high-contrast outlines. This is not OCR or an exclusion rule."""
    a, b = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for rgb in (left, right)]

    # Strokes, including dark lettering on white outlines. Ignore small shifts.
    def edges(x):
        return cv2.morphologyEx(x, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))

    edge = edges(a)
    extra = (edge > 100) & (cv2.dilate(edges(b), np.ones((5, 5), np.uint8)) < 70)
    white = cv2.dilate(a, np.ones((3, 3), np.uint8)) > 180
    count = np.sum(extra & white, axis=1)
    return int(np.convolve(count, np.ones(56, int), "valid").max())


def signature(rgb):
    return hashlib.sha256(rgb).hexdigest()


def audit(row, folder, seen, configs=CONFIGS):
    uid = row["id"]
    path = folder / (uid + ".npy")
    records = np.load(path, mmap_mode="r")
    ep = inspect(row, records, configs, folder)
    samples = []
    for index, rec in enumerate(records):
        rgb = rec["rgb"]
        key = signature(rgb)
        other = seen.setdefault(key, (uid, index))
        frames = (rgb >> 8).astype(np.uint8)
        lq, hq = frames
        a, b = map(float, rec["residual"])
        require(0 <= b <= a and np.isfinite(a), uid + " residual")
        samples.append(
            {
                "id": uid,
                "index": index,
                "split": row["split"],
                "part": int(rec["lq_part"]),
                "pts": rec["lq_pts_us"].tolist(),
                "hq_pts": rec["hq_pts_us"].tolist(),
                "cut": int(rec["cut"]),
                "scores": rec["cut_score"].tolist(),
                "inferred": bool((rec["status"] == 2).any()),
                "text": max(text_score(x, y) for x, y in zip(lq, hq)),
                "before": a,
                "after": b,
                "change_mae": ep["change_mae"][index],
                "offset_outlier": index in ep["offset_outliers"],
                "duplicate_of": other if other != (uid, index) else None,
                "static_lq": bool(np.array_equal(rgb[0, 0], rgb[0, 1])),
                "method": str(rec["method"]),
                "xy": rec["xy"].tolist(),
            }
        )
    ep["bytes"] = path.stat().st_size
    return ep, samples


def stats(episodes, samples, configs=CONFIGS):
    result = summarize(episodes, configs)
    for split, item in result.items():
        rows = [r for r in samples if r["split"] == split]
        item.update(
            bytes=sum(e["bytes"] for e in episodes if e["split"] == split),
            static_lq=sum(r["static_lq"] for r in rows),
            duplicates=sum(r["duplicate_of"] is not None for r in rows),
            methods=Counter(r["method"] for r in rows),
            cuts=Counter(str(r["cut"]) for r in rows),
            **{
                k: {
                    "mean": float(np.mean(v)),
                    "p95": float(np.percentile(v, 95)),
                    "maximum": max(v),
                }
                for k in ("before", "after", "text")
                if (v := [r[k] for r in rows])
            },
        )
    return result


def queue(samples):
    groups = {}
    for title, key in [
        ("單側或變化幅度不一致", lambda r: r["cut"] == 2),
        ("雙側疑似切鏡", lambda r: r["cut"] == 1),
        ("含推定幀", lambda r: r["inferred"]),
        ("偏移離群", lambda r: r["offset_outlier"]),
        ("相同 RGB16 雙幀", lambda r: r["duplicate_of"] is not None),
    ]:
        groups[title] = list(filter(key, samples))
    for title, key in [
        ("疑似文字", "text"),
        ("校正後殘差", "after"),
        ("幀間變化差異", "change_mae"),
    ]:
        groups[title] = sorted(samples, key=lambda r: -r[key])[:64]
    return groups


def preview(folder, out, groups, profile="d1"):
    out.mkdir(parents=True, exist_ok=True)
    html = [
        """<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>D1 複核</title>
    <style>body{background:#141b21;color:#e9eef1;font:15px system-ui;max-width:1050px;margin:auto}
    main{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:14px}
    figure{margin:0;padding:12px;background:#202f3b}img{display:block;margin:8px auto}
    small{color:#c1d3db}a{color:#9fe4db;display:inline-block;margin-right:16px}</style>
    <h1>AniMender D1 · 複核清單</h1>
    <p>左為動畫瘋，右為 HQ。上下為相鄰兩幀。序號從 0 起算。文字與殘差依分數列前 64 筆，僅供複核。</p>"""
    ]
    html.extend(
        f'<a href="#s{i}">{title} ({len(rows)})</a>'
        for i, (title, rows) in enumerate(groups.items())
    )
    written = set()
    for i, (title, rows) in enumerate(groups.items()):
        html.append(f'<h2 id="s{i}">{title}</h2><main>')
        for r in rows:
            uid, index = r["id"], r["index"]
            name = f"{uid}-{index}.png"
            if name not in written:
                rgb = np.load(folder / (uid + ".npy"), mmap_mode="r")[index]["rgb"]
                side = rgb.shape[-2]
                image = rgb.transpose(1, 2, 0, 3, 4).reshape(2 * side, 2 * side, 3)
                require(
                    cv2.imwrite(str(out / name), (image[:, :, ::-1] >> 8).astype(np.uint8)),
                    "failed preview",
                )
                written.add(name)
            html.append(f"""<figure>{escape(uid)} · #{index}<img loading="lazy" width="288" height="288" alt="雙幀" src="{escape(name)}">
            <small>LQ {r["pts"][0] / 1e6:.6f}s ／ HQ {r["hq_pts"][0] / 1e6:.6f}s<br>
            切鏡 {r["cut"]}　{r["scores"][0]:.3f} ／ {r["scores"][1]:.3f}　文字 {r["text"]}<br>
            殘差 {r["before"]:.5f} → {r["after"]:.5f}</small></figure>""")
        html.append("</main>")
    (out / "index.html").write_text("\n".join(html).replace("D1", profile.upper()) + "</html>")


def run(folder, out, partial=False, profile="d1"):
    configs = D2_CONFIGS if profile == "d2" else CONFIGS
    check_reviews()
    out.mkdir(parents=True, exist_ok=True)
    with nullcontext() if partial else dataset.lock(folder, shared=True):
        seal = None
        if not partial:
            seal = dataset.require_seal(folder, list(configs))
            require(
                dataset.read(folder / "approved.json")["profile"] == profile
                and dataset.read(folder / "plan.json")["configs"] == configs,
                "expected " + profile,
            )
        rows = [r for r in dataset.rows() if r["split"] in configs]
        if partial:
            rows = [r for r in rows if (folder / (r["id"] + ".json")).exists()]
        samples, episodes, seen = [], [], {}
        rules = dataset.read(D2_RULES if profile == "d2" else d1_crops.RULES)
        if not partial:
            require(set(rules) <= {r["id"] for r in rows}, "unknown crop review")
        for row in rows:
            if not partial:
                uid = row["id"]
                d1_crops.verify_crops(
                    folder, uid, dataset.read(folder / (uid + ".json")), rules.get(uid, [])
                )
            ep, items = audit(row, folder, seen, configs)
            samples.extend(items)
            episodes.append(ep)
        result = stats(episodes, samples, configs)
        if not partial:
            require(
                {s: g["samples"] for s, g in result.items()}
                == {"train": 162 * configs["train"]["samples"], "val": 768},
                profile + " totals",
            )
        preview(folder, out / "review", queue(samples), profile)
        dataset.atomic(
            out / "audit.json",
            {
                "dataset": seal,
                "partial": partial,
                "summary": result,
                "episodes": episodes,
                "samples": samples,
            },
        )
        return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=Path("data/patches/v1-d1"))
    ap.add_argument("--output", type=Path, default=Path("data/qa/v1-d1"))
    ap.add_argument(
        "--partial",
        action="store_true",
        help="Snapshot of published shards only. Never approves a dataset.",
    )
    ap.add_argument("--profile", choices=["d1", "d2"], default="d1")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    print(
        run(
            args.folder,
            args.output / "partial" if args.partial else args.output,
            args.partial,
            args.profile,
        )
    )
