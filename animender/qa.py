"""Validate alignment files against source fingerprints and summarize per-part QA."""

import argparse
import json
import os
import sys
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from animender.alignment.align import alignment_key
from animender.alignment.fingerprints import ambiguous_pts, cache_key, sources

from .prepare import candidates


def require(ok, message):
    if not ok:
        raise ValueError(message)


def part_stats(pts, hp, status):
    valid = status != 0
    offsets = (hp[valid] - pts[valid]) / 1000.0
    changes = np.diff(np.r_[False, ~valid, False].astype(int))
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    step = int(np.median(np.diff(pts)))
    stops = np.r_[pts, pts[-1] + step][ends]
    gaps = sorted(
        [[int(pts[i]), int(t), int(j - i)] for i, j, t in zip(starts, ends, stops)],
        key=lambda v: v[0] - v[1],
    )
    return {
        "frames": len(pts),
        "coverage": float(valid.mean()),
        "gap_count": len(gaps),
        "longest_gaps_us_frames": gaps[:5],
        "longest_gap_s": round((gaps[0][1] - gaps[0][0]) / 1e6, 3) if gaps else 0.0,
        "offset_ms_p05_p50_p95": np.percentile(offsets, [5, 50, 95]).round(3).tolist()
        if offsets.size
        else None,
    }


def audit(row, root, cuda):
    uid = row["id"]
    with np.load(root / (uid + ".npz")) as data:
        z = dict(data)
    info = json.loads(z.pop("metadata").item())
    require(info["key"] == alignment_key(row, cuda), "source, split or alignment version changed")
    for key in ("id", "split", "lq_paths", "hq_path"):
        require(info[key] == row[key], "stale " + key)
    n = info["lq_frames_examined"]
    require(n > 1 and all(v.shape == (n,) for v in z.values()), "wrong array lengths")
    st, lf, hf, lp, hp = (
        z[k] for k in ["status", "lq_frame", "hq_frame", "lq_pts_us", "hq_pts_us"]
    )
    require(np.isin(st, [0, 1, 2]).all() and np.isfinite(z["score"]).all(), "bad status/score")
    valid = st > 0
    require(
        valid.any() and (hf[~valid] == -1).all() and (hp[~valid] == -1).all(),
        "invalid unresolved sentinel or empty index",
    )
    require(
        np.all(np.diff(hf[valid]) >= 0) and np.all(np.diff(hp[valid]) >= 0), "backwards HQ timeline"
    )
    clocks = []
    for path, limit in sources(row):
        with np.load(root / "cache" / (cache_key(path, limit, cuda) + ".npz")) as cache:
            clocks.append(cache["pts"])
    h, *parts = clocks
    require(
        len(h) == info["hq_frames"]
        and (hf[valid] >= 0).all()
        and (hf[valid] < len(h)).all()
        and np.array_equal(hp[valid], h[hf[valid]])
        and not ambiguous_pts(h)[hf[valid]].any(),
        "HQ PTS or frame mismatch",
    )
    sizes = list(map(len, parts))
    require(
        sizes == info["lq_part_frames"]
        and sum(sizes) == n
        and np.array_equal(np.repeat(np.arange(len(sizes)), sizes), z["lq_part"]),
        "LQ part boundary mismatch",
    )
    stats = []
    pos = unsafe = 0
    for pts in parts:
        s = slice(pos, pos + len(pts))
        bad = ambiguous_pts(pts)
        unsafe += int(bad.sum())
        require(
            np.array_equal(lp[s], pts)
            and np.array_equal(lf[s], np.arange(len(pts)))
            and not valid[s][bad].any(),
            "LQ PTS or frame mismatch",
        )
        stats.append(part_stats(pts, hp[s], st[s]))
        pos += len(pts)
    counts = {
        key: int((st == i).sum()) for i, key in enumerate(["unresolved", "matched", "inferred"])
    }
    require(
        all(info[k] == v for k, v in counts.items())
        and info["coverage"] == round(float(valid.mean()), 5),
        "inconsistent counters",
    )
    idx = candidates(z)
    require(len(idx) > 0, "no consecutive pairs")
    duplicates = int((np.diff(hf[valid]) == 0).sum())
    return dict(
        id=uid,
        split=row["split"],
        frames=n,
        **counts,
        coverage=float(valid.mean()),
        lq_ambiguous_pts=unsafe,
        consecutive=len(idx),
        direct_consecutive=int(((st[idx] == 1) & (st[idx + 1] == 1)).sum()),
        duplicates=duplicates,
        duplicate_ratio=duplicates / int(valid.sum()),
        longest_gap_s=max(p["longest_gap_s"] for p in stats),
        parts=stats,
    )


def summarize(episodes):
    totals = {
        key: sum(e[key] for e in episodes)
        for key in (
            "frames",
            "matched",
            "inferred",
            "unresolved",
            "lq_ambiguous_pts",
            "duplicates",
            "consecutive",
            "direct_consecutive",
        )
    }
    totals["coverage"] = (totals["matched"] + totals["inferred"]) / max(1, totals["frames"])
    totals["episodes"] = len(episodes)
    return totals


def report(rows, root, cuda):
    require(len(rows) and len({r["id"] for r in rows}) == len(rows), "bad manifest IDs")
    paths = [p for r in rows for p, _ in sources(r)]
    require(len(set(paths)) == len(paths), "reused source files")
    episodes, errors = [], {}
    for row in rows:
        try:
            episodes.append(audit(row, root, cuda))
        except (OSError, ValueError, KeyError, IndexError, EOFError, BadZipFile) as exc:
            errors[row["id"]] = str(exc)
    episodes.sort(key=lambda e: e["coverage"])
    progress = json.loads((root / "progress.json").read_text())
    current = (
        not errors
        and not progress["failed"]
        and progress.get("current") is None
        and progress["total"] == progress["completed"] == len(rows)
        and set(progress["results"]) == {r["id"] for r in rows}
        and all(progress["results"][r["id"]]["key"] == alignment_key(r, cuda) for r in rows)
    )
    splits = {
        s: summarize([e for e in episodes if e["split"] == s])
        for s in sorted({r["split"] for r in rows})
    }
    return {
        "expected": len(rows),
        "progress_complete": current,
        "errors": errors,
        "totals": summarize(episodes),
        "splits": splits,
        "episodes": episodes,
    }


def markdown(result, root, output):
    t = result["totals"]
    lines = [
        "# AniMender V1 影格時序 QA",
        "",
        (
            f"索引核對通過 {t['episodes']}/{result['expected']} 組。"
            f"進度檔{'已' if result['progress_complete'] else '未'}完成。"
        ),
        (
            f"檢查 {t['frames']:,} 幀，直接配對 {t['matched']:,}，推定 {t['inferred']:,}，"
            f"未解 {t['unresolved']:,}。加權覆蓋率 {t['coverage']:.3%}。"
        ),
        (
            f"可用連續雙幀起點 {t['consecutive']:,} 個，雙幀皆直接配對 {t['direct_consecutive']:,} 個。"
            f"隔離 {t['lq_ambiguous_pts']:,} 個 LQ 時間戳異常幀，已計入未解。"
        ),
        "",
        (
            "覆蓋率以實際搜尋的 LQ 幀為分母。低於 90% 標記複核，不整集剔除。"
            "偏移為 HQ 減各段 LQ 原始時間的中位數。可用起點可能重疊。"
        ),
        "",
    ]
    for split, stats in result["splits"].items():
        lines.append(
            f"- {split}　{stats['episodes']} 組，覆蓋率 {stats['coverage']:.3%}，"
            f"可用雙幀起點 {stats['consecutive']:,} 個。"
        )
    for uid, reason in result["errors"].items():
        lines.append(f"- {uid}　{reason}")
    lines += [
        "",
        "|集數|分組|覆蓋率|直接|推定|未解|最長未解 (秒)|重複 HQ|各段偏移 (ms)|可用起點|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in result["episodes"]:
        offsets = " / ".join(
            str((p["offset_ms_p05_p50_p95"] or [None, None])[1]) for p in e["parts"]
        )
        flag = "複核 " if e["coverage"] < 0.9 else ""
        preview = root / (e["id"] + ".html")
        if flag and preview.is_file():
            flag = f"[複核]({os.path.relpath(preview, output)}) "
        lines.append(
            f"|{flag}{e['id']}|{e['split']}|{e['coverage']:.3%}|{e['matched']}|"
            f"{e['inferred']}|{e['unresolved']}|{e['longest_gap_s']}|{e['duplicates']}|"
            f"{offsets}|{e['consecutive']}|"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/alignment"))
    parser.add_argument("--output", type=Path, default=Path("data/qa"))
    parser.add_argument("--cuda", action="store_true", help="Check the CUDA fingerprint cache")
    args = parser.parse_args()
    rows = json.loads(Path("data/manifests/pairs.json").read_text())["pairs"]
    result = report(rows, args.root, args.cuda)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "temporal.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    (args.output / "temporal.md").write_text(markdown(result, args.root, args.output))
    print(result["totals"], "errors:", len(result["errors"]))
    sys.exit(int(bool(result["errors"]) or not result["progress_complete"]))
