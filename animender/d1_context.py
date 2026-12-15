"""Show full frames for D1 cuts, near-threshold motion and uncertain alignments."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path

import numpy as np

from animender.alignment.review import extract

from . import dataset
from .d1 import CONFIGS
from .qa import require


def reason(rec):
    if rec["cut"] == 2:
        return "變化不一致"
    if rec["cut"] == 1:
        return "雙側變化"
    if max(rec["cut_score"]) >= 0.12:
        return "接近門檻"
    if 2 in rec["status"]:
        return "推定幀"
    return None


def picture(job):
    path, pts, output = job
    if not output.exists():
        data = base64.b64decode(extract(path, pts))
        tmp = output.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(output)
    return output.name


def run(folder, out, partial, profile="d1"):
    out.mkdir(exist_ok=True, parents=True)
    # Partial previews never carry an approval or overwrite the final review.
    with dataset.lock(out):
        seal = None
        if not partial:
            with dataset.lock(folder, shared=True):
                seal = dataset.require_seal(folder, list(CONFIGS))
                require(
                    dataset.read(folder / "approved.json")["profile"] == profile, "wrong profile"
                )
        rows = []
        jobs = set()
        for row in dataset.rows():
            uid = row["id"]
            info = folder / (uid + ".json")
            if row["split"] not in CONFIGS or (partial and not info.exists()):
                continue
            meta = dataset.read(info)
            path = folder / (uid + ".npy")
            require(meta["sha256"] == dataset.filehash(path), "shard changed " + uid)
            for i, rec in enumerate(np.load(path, mmap_mode="r")):
                label = reason(rec)
                if label is None:
                    continue
                names = []
                part = int(rec["lq_part"])
                for side, p in (("lq", row["lq_paths"][part]), ("hq", row["hq_path"])):
                    for t in rec[side + "_pts_us"]:
                        name = f"{uid}-{meta['spec']['key'][:12]}-{side}-{part}-{t}.jpg"
                        jobs.add((p, int(t), out / name))
                        names.append(name)
                rows.append(
                    {
                        "id": uid,
                        "index": i,
                        "label": label,
                        "lq_us": rec["lq_pts_us"].tolist(),
                        "hq_us": rec["hq_pts_us"].tolist(),
                        "scores": rec["cut_score"].tolist(),
                        "images": names,
                    }
                )
        print(len(rows), "samples,", sum(not j[2].exists() for j in jobs), "new frames", flush=True)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(picture, sorted(jobs)))
        if not partial:
            with dataset.lock(folder, shared=True):
                require(seal == dataset.require_seal(folder, list(CONFIGS)), "dataset changed")
        rows.sort(key=lambda r: r["label"])
        dataset.atomic(out / "context.json", {"dataset": seal, "samples": rows})
        html = [
            """<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>D1 原幀檢查</title>
        <meta name="viewport" content="width=device-width,initial-scale=1">
        <style>body{background:#141b21;color:#e9eef1;font:15px system-ui;max-width:980px;margin:auto}
        section{display:grid;grid-template-columns:1fr 1fr;gap:4px}img{width:100%}h2{font-size:17px;color:#afddd7;margin-top:32px}</style>
        <h1>D1 原幀檢查</h1><p>上排為動畫瘋，下排為 HQ。從左至右為相鄰兩幀，單位為秒。</p>"""
        ]
        for r in rows:
            a, b = r["scores"]
            html.append(
                f"<h2>{escape(r['id'])} · #{r['index']}　{r['label']}　{a:.3f} ／ {b:.3f}</h2>"
            )
            html.append(
                f"<p>LQ {r['lq_us'][0] / 1e6:.6f} ／ HQ {r['hq_us'][0] / 1e6:.6f}</p><section>"
            )
            html.extend(
                f'<img loading="lazy" alt="原幀" src="{escape(name)}">' for name in r["images"]
            )
            html.append("</section>")
        (out / "index.html").write_text(
            "\n".join(html).replace("D1 原幀", profile.upper() + " 原幀") + "</html>"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=Path("data/patches/v1-d1"))
    ap.add_argument("--output", type=Path, default=Path("data/qa/v1-d1/context"))
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--profile", choices=["d1", "d2"], default="d1")
    args = ap.parse_args()
    run(
        args.folder,
        args.output / "partial" if args.partial else args.output,
        args.partial,
        args.profile,
    )
