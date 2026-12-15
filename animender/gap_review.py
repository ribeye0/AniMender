"""Review the nearest direct matches bounding each flagged episode's largest gap."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path

import numpy as np

from animender.alignment.review import extract

from . import dataset


def boundaries(z, part, lo, hi):
    pts = z["lq_pts_us"]
    valid = (z["lq_part"] == part) & (z["status"] == 1)
    before = np.flatnonzero(valid & (pts < lo))
    after = np.flatnonzero(valid & (pts >= hi))
    return [int(before[-1]) if len(before) else None, int(after[0]) if len(after) else None]


def review(temporal, out):
    report = dataset.read(temporal)
    if report["errors"] or not report["progress_complete"]:
        raise ValueError("Temporal QA incomplete")
    rows = {r["id"]: r for r in dataset.rows() if r["split"] in ("train", "val")}
    out.mkdir(parents=True, exist_ok=True)
    document = [
        """<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>長缺口複核</title>
    <style>body{max-width:980px;margin:36px auto;background:#12191f;color:#dbe9f4;font:16px system-ui}
    img{width:49%;height:auto}h2{margin-top:3em;color:#89dbc8}</style><h1>D1 長缺口複核</h1>
    <p>左為動畫瘋，右為 HQ。每組顯示未解區間前後最接近的直接配對，時間單位為秒。</p>"""
    ]
    records = []
    with ThreadPoolExecutor(2) as pool:
        for ep in report["episodes"]:
            uid = ep["id"]
            if ep["coverage"] >= 0.9 or uid not in rows:
                continue
            row = rows[uid]
            with np.load(Path("data/alignment") / (uid + ".npz")) as f:
                z = dict(f)
            part = max(range(len(ep["parts"])), key=lambda i: ep["parts"][i]["longest_gap_s"])
            lo, hi, count = ep["parts"][part]["longest_gaps_us_frames"][0]
            document.append(
                f"<h2>{escape(uid)} · {(hi - lo) / 1e6:.3f} 秒</h2><p>{lo / 1e6:.3f} ～ {hi / 1e6:.3f} · {count} 幀</p>"
            )
            item = {"id": uid, "part": part, "gap_us": [lo, hi], "frames": count, "anchors": []}
            for side, i in zip(("前", "後"), boundaries(z, part, lo, hi)):
                if i is None:
                    document.append(f"<p>缺口{side}無直接配對</p>")
                    item["anchors"].append(None)
                    continue
                lp = int(z["lq_pts_us"][i])
                hp = int(z["hq_pts_us"][i])
                pair = {"lq_us": lp, "hq_us": hp, "score": float(z["score"][i])}
                item["anchors"].append(pair)
                document.append(
                    f"<p>缺口{side}　{lp / 1e6:.6f} ／ {hp / 1e6:.6f}　分數 {pair['score']:.3f}</p>"
                )
                for name, img in zip(
                    ("lq", "hq"),
                    pool.map(extract, [row["lq_paths"][part], row["hq_path"]], [lp, hp]),
                ):
                    path = out / f"{uid}-{name}-{lp}.jpg"
                    path.write_bytes(base64.b64decode(img))
                    document.append(f'<img alt="{name}" src="{path.name}">')
            records.append(item)
    dataset.atomic(out / "anchors.json", records)
    (out / "index.html").write_text("\n".join(document) + "</html>")
    print(len(records), "gaps")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--temporal", type=Path, default=Path("data/qa/temporal.json"))
    ap.add_argument("--out", type=Path, default=Path("data/qa/v1-d1/gaps-reviewed"))
    args = ap.parse_args()
    review(args.temporal, args.out)
