"""Check per-part QA samples and render a local LQ/HQ comparison sheet."""

import argparse
import base64
from collections import Counter
from html import escape
from pathlib import Path

import cv2
import numpy as np

from . import cuts, d2_pairs, dataset
from .prepare import RECORD, SIDE, candidates, select
from .qa import require
from .spatial import SAFE, matrix, plausible


def verify(row, folder, config=None):
    uid = row["id"]
    records = np.load(folder / (uid + ".npy"), mmap_mode="r")
    with np.load(Path("data/alignment") / (uid + ".npz")) as f:
        z = dict(f)
    starts = candidates(z)
    if config:
        require(records.dtype == RECORD, uid + " invalid dtype")
        expected, _ = select(
            z, config["samples"], config["seed"], uid, config["burst"], config["per_part"]
        )
        if config["samples"] == 256 and row["split"] == "train":
            expected = d2_pairs.effective(folder, uid, z, expected)
        require(
            np.array_equal(records["lq_pts_us"][:, 0], z["lq_pts_us"][expected]),
            uid + " selection mismatch",
        )

    require(set(records["lq_part"]) == set(range(len(row["lq_paths"]))), uid + " missing LQ part")
    require(
        records["rgb"].shape[1:] == (2, 2, SIDE, SIDE, 3) and records["rgb"].dtype == np.uint16,
        uid + " unexpected RGB shape or type",
    )
    data = []
    for rec in records:
        part = int(rec["lq_part"])
        if config:
            require(
                np.isfinite(rec["cut_score"]).all()
                and int(rec["cut"]) == cuts.classify(*rec["cut_score"]),
                uid + " cut flag",
            )
            require(
                np.isfinite(rec["response"])
                and rec["method"] in {"identity", "ecc", "phase", "median"},
                uid + " spatial metadata",
            )
        idx = starts[
            (z["lq_part"][starts] == part) & (z["lq_pts_us"][starts] == rec["lq_pts_us"][0])
        ]
        require(len(idx) == 1, uid + " missing or ambiguous frame")
        i = idx[0]
        for k in ("status", "score", "lq_pts_us", "hq_pts_us"):
            require(np.array_equal(z[k][i : i + 2], rec[k]), uid + " mismatch in " + k)
        params = np.r_[rec["hq_shift"], rec["hq_scale"]]
        box = rec["safe_box"]
        xy = rec["xy"]
        require(
            plausible(params)
            and np.all(xy >= box[:2])
            and np.all(xy + SIDE <= box[2:])
            and np.all(box[:2] >= SAFE[:2])
            and np.all(box[2:] <= SAFE[2:]),
            uid + " unsafe crop",
        )
        corners = np.vstack([xy, xy + SIDE - 1])
        mapped = np.c_[corners, [1, 1]] @ matrix(params).T
        require(
            np.all(mapped[0] >= SAFE[:2] + 1) and np.all(mapped[1] <= SAFE[2:] - 2),
            uid + " HQ interpolation touches margin",
        )
        before, after = map(float, rec["residual"])
        require(0 <= after <= before < float("inf"), uid + " increased registration error")
        data.append(
            {
                "id": uid,
                "cut": int(rec["cut"]) if "cut" in records.dtype.names else None,
                "split": row["split"],
                "part": part,
                "pts": rec["lq_pts_us"].tolist(),
                "hq_pts": rec["hq_pts_us"].tolist(),
                "method": str(rec["method"]),
                "params": params.tolist(),
                "response": float(rec["response"]),
                "before": before,
                "after": after,
                "safe_box": box.tolist(),
                "xy": xy.tolist(),
            }
        )
    return data


def write_preview(rows, folder, target):
    with target.open("w") as f:
        f.write("""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>AniMender · 抽樣 QA</title><style>
        body{background:#141b21;color:#e9eef1;font:15px system-ui;margin:2em auto;max-width:1100px}
        main{display:grid;grid-template-columns:repeat(auto-fit,minmax(315px,1fr));gap:14px}
        figure{background:#1e2932;margin:0;padding:14px;border-radius:8px}
        img{display:block;margin:10px auto}small{color:#b4c8d4}</style>
        <h1>AniMender V1 · 裁片抽查</h1>
        <p>左欄為動畫瘋，右欄為校正後的 HQ，從上到下為連續兩幀。預覽轉為 8-bit PNG，資料仍為 RGB16。</p><main>""")
        for row in rows:
            uid = row["id"]
            records = np.load(folder / (uid + ".npy"), mmap_mode="r")
            for part in range(len(row["lq_paths"])):
                rec = records[np.flatnonzero(records["lq_part"] == part)[0]]
                image = rec["rgb"].transpose(1, 2, 0, 3, 4).reshape(2 * SIDE, 2 * SIDE, 3)
                ok, png = cv2.imencode(".png", (image[:, :, ::-1] >> 8).astype(np.uint8))
                require(ok, "PNG encoding failed")
                src = base64.b64encode(png).decode()
                f.write(
                    f'<figure>{escape(uid)} · {part + 1}<img loading="lazy" alt="LQ / HQ" '
                    f'src="data:image/png;base64,{src}"><small>'
                    f"LQ {rec['lq_pts_us'][0] / 1e6:.3f}s · HQ {rec['hq_pts_us'][0] / 1e6:.3f}s"
                    f" · {escape(str(rec['method']))}</small></figure>"
                )
        f.write("</main></html>")


PROFILES = {
    "d1": {"train": (64, 4), "val": (32, 1)},
    "d2": {"train": (256, 4), "val": (32, 1)},
    "test": {"test": (64, 1)},
}


def approve(folder, output, splits, partial=False, profile=None, legacy=False):
    with dataset.lock(folder):
        rows = [r for r in dataset.rows() if r["split"] in splits]
        if partial:
            rows = [r for r in rows if (folder / (r["id"] + ".npy")).exists()]
        require({r["split"] for r in rows} == set(splits), "missing split")
        if not legacy:
            (folder / "approved.json").unlink(missing_ok=True)
            inv = dataset.inventory(folder, rows, partial)
            configs = inv["plan"]["configs"]
            if profile:
                require(not partial and set(splits) == set(PROFILES[profile]), "profile splits")
                for k, (n, b) in PROFILES[profile].items():
                    c = configs[k]
                    require(
                        (c["samples"], c["burst"], c["per_part"], c["seed"], c["batch_size"])
                        == (n, b, False, 42, 8),
                        "wrong quota " + k,
                    )
        else:
            require(
                not profile and not partial and not (folder / "plan.json").exists(),
                "legacy QA only",
            )
            configs = {}
        samples = [s for row in rows for s in verify(row, folder, configs.get(row["split"]))]
        summary = dict(
            episodes=len(rows),
            parts=sum(len(r["lq_paths"]) for r in rows),
            samples=len(samples),
            methods=Counter(s["method"] for s in samples),
            cuts=Counter(str(s["cut"]) for s in samples),
            mean_before=float(np.mean([s["before"] for s in samples])),
            mean_after=float(np.mean([s["after"] for s in samples])),
        )
        output.mkdir(parents=True, exist_ok=True)
        dataset.atomic(output / "spatial.json", dict(summary=summary, samples=samples))
        write_preview(rows, folder, output / "samples.html")
        if not legacy:
            dataset.atomic(
                folder / "approved.json",
                dict(
                    dataset=dataset.digest(inv),
                    ids=[r["id"] for r in rows],
                    partial=partial,
                    profile=profile,
                    summary=summary,
                ),
            )
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", type=Path, default=Path("data/qa/sample"))
    parser.add_argument("--output", type=Path, default=Path("data/qa"))
    parser.add_argument("--split", action="append", choices=["train", "val", "test"])
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument(
        "--partial", action="store_true", help="Explicit smoke subset, not for model selection"
    )
    parser.add_argument(
        "--legacy", action="store_true", help="Inspect unversioned data without approving it"
    )
    args = parser.parse_args()
    print(
        approve(
            args.patches,
            args.output,
            args.split or ["train", "val", "test"],
            args.partial,
            args.profile,
            args.legacy,
        )
    )
