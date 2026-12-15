"""Verify a complete personal P13 ballot, then reveal its assignment and decision."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .. import dataset as d
from ..sr_qa import require
from .p13_blind import OUT, check_media, locked
from .p13_render import ROOT, RULE, TITLES, once

PICKS = ("A", "B", "tie", "unclear")
ISSUES = ("none", "A", "B", "both", "unsure")
FOLDER = ROOT / "reviews/round-1"


def tally(ballot, session, clips, order, diagnostics):
    require(
        ballot.get("version") == 1
        and ballot.get("id") == session
        and isinstance(ballot.get("votes"), list)
        and len(ballot["votes"]) == len(order) == len(clips) == 12,
        "wrong session or incomplete ballot",
    )
    counts = {title: Counter() for title in TITLES}
    groups = {g: Counter() for g in ("candidate", "mixed", "unknown")}
    rows = []
    for number, ((i, left), v) in enumerate(
        zip(order, ballot["votes"], strict=True), 1
    ):
        require(
            isinstance(v, dict) and set(v) == {"vote", "issue", "frame", "note"},
            "vote format",
        )
        vote, issue, frame, note = [v[k] for k in ("vote", "issue", "frame", "note")]
        require(
            vote in PICKS
            and issue in ISSUES
            and isinstance(note, str)
            and len(note) <= 1200
            and (frame is None or (type(frame) is int and 0 <= frame < 120)),
            "invalid vote",
        )
        if issue in ("A", "B", "both"):
            require(
                frame is not None and note.strip(),
                "need a representative frame and description",
            )
        c = clips[i]
        title = c["title"]
        group = diagnostics[c["id"]]["lq"]["state"]
        labels = {"A": left, "B": "edge" if left == "fast" else "fast"}
        pick = labels.get(vote, vote)
        defect = labels.get(issue, issue)
        counts[title][pick] += 1
        groups[group][pick] += 1
        rows.append(
            {
                "number": number,
                "clip": c["id"],
                "title": title,
                "classification": group,
                "labels": labels,
                "pick": pick,
                "issue": defect,
                "frame": frame,
                "pts_us": None if frame is None else c["lq_pts_us"][frame],
                "note": note,
            }
        )
    total = sum(counts.values(), Counter())
    clear = total["fast"] + total["edge"]
    require(all(sum(v.values()) == 6 for v in counts.values()), "title balance")
    preferred = clear >= RULE["minimum_decisions"] and all(
        a["edge"] > a["fast"] for a in counts.values()
    )
    defects = [r["number"] for r in rows if r["issue"] == "edge"]
    ambiguous = [r["number"] for r in rows if r["issue"] in ("both", "unsure")]
    decision = "retain_fast"
    if preferred and not defects:
        decision = "inspect_defects" if ambiguous else "personal_quality_pass"
    return {
        "id": session,
        "decision": decision,
        "clear": clear,
        "totals": dict(total),
        "titles": counts,
        "groups": groups,
        "new_defects": defects,
        "unresolved": ambiguous,
        "rows": rows,
        "realtime": "untested",
    }


def verify(raw):
    seal = d.read(ROOT / "sealed.json")
    for k, p in [
        ("presentation", ROOT / "presentation.json"),
        ("page", OUT / "index.html"),
        ("audit", ROOT / "audit.json"),
    ]:
        require(d.filehash(p) == seal[k], "review material changed")
    clips, order = locked()
    p = d.read(ROOT / "presentation.json")
    require(
        p["id"] == d.digest([d.read(ROOT / "commitment.json"), p["media"]])
        and len(p["media"]) == 12
        and d.read(ROOT / "lock.json")["rule"] == RULE,
        "review provenance",
    )
    diag = ROOT / "diagnostics/summary.json"
    require(
        d.filehash(diag) == d.read(ROOT / "audit.json")["native"], "diagnostic mismatch"
    )
    result = tally(json.loads(raw), p["id"], clips, order, d.read(diag))
    for i, meta in enumerate(p["media"], 1):
        check_media(OUT / str(i), meta)
    result["ballot_sha256"] = hashlib.sha256(raw).hexdigest()
    return result


def report_html(report, clips, audit, native):
    from html import escape

    labels = {
        "edge": "P12.5",
        "fast": "Fast",
        "off": "mpv",
        "art": "ArtCNN",
        "tie": "平手",
        "unclear": "看不出",
        "both": "雙方",
        "none": "無",
        "unsure": "待確認",
    }
    titles = dict(
        zip(TITLES, ["直至魔女消逝", "曾經、魔法少女和邪惡相互為敵。"], strict=True)
    )
    classes = {"unknown": "未知", "mixed": "混合", "candidate": "候選穩定"}
    result = {
        "personal_quality_pass": "個人畫質偏好通過，尚未測速",
        "inspect_defects": "偏好達標，待複核持續瑕疵",
        "retain_fast": "維持 Fast",
    }[report["decision"]]
    html = [
        """<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AniMender · P13 評分紀錄</title>
<style>body{background:#faf9fd;font:16px/1.7 system-ui,sans-serif;color:#2b2439;margin:30px auto;padding:0 15px;max-width:1100px}h2,a{color:#6034a0}section{overflow:auto}table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}td,th{padding:9px;text-align:left;border-bottom:1px solid #e2d9ee}th{background:#ebe5f5;white-space:nowrap}details{padding:10px 0}summary{cursor:pointer}p{overflow-wrap:anywhere}</style>
<h1>AniMender · P13 個人盲評</h1>""",
        f"<h2>{result}</h2><p>可分勝負 {report['clear']} / 12。只代表本次一人的偏好。片段來自兩部驗證作品，沒有原生 4K 動畫真值。</p>",
    ]
    html.append(
        "<section><table><tr><th>範圍</th><th>P12.5</th><th>Fast</th><th>平手</th><th>看不出</th></tr>"
    )
    for name, counts in [
        ("合計", report["totals"]),
        *((titles[k], v) for k, v in report["titles"].items()),
        *((classes[k], v) for k, v in report["groups"].items()),
    ]:
        html.append(
            "<tr><td>"
            + name
            + "</td>"
            + "".join(
                f"<td>{counts.get(k, 0)}</td>"
                for k in ("edge", "fast", "tie", "unclear")
            )
            + "</tr>"
        )
    html.append("</table></section><h2>逐段揭曉與瑕疵複核</h2>")
    for r in report["rows"]:
        uid = r["clip"]
        i = next(i for i, c in enumerate(clips) if c["id"] == uid)
        frame = r["frame"]
        pos = (
            ""
            if frame is None
            else f"第 {frame + 1} 幀，原片 {r['pts_us'] / 1e6:.3f} 秒"
        )
        html.append(
            f"""<details><summary>{r["number"]:02}　{titles[r["title"]]} 第 {uid[-2:]} 集　偏好 {labels[r["pick"]]}　瑕疵 {labels[r["issue"]]}</summary><p>A 為 {labels[r["labels"]["A"]]}，B 為 {labels[r["labels"]["B"]]}。{classes[r["classification"]]}　{pos}</p><p>{escape(r["note"])}</p>"""
        )
        html.append(f'<a href="../../blind/{r["number"]}/pair.webm">原始 A/B 動態</a>')
        for t in (24, 60, 96):
            links = "　".join(
                f'<a href="../../raw/{i}/{k}/{t}.png">{labels[k]}</a>'
                for k in ("off", "art", "fast", "edge")
            )
            html.append(f"<p>第 {t + 1} 幀　{links}</p>")
        if native[uid]["lq"].get("inverse"):
            html.append(
                f'<a href="../../diagnostics/{i}/inverse.png">反縮診斷，上為直接放大，下為反縮再放大</a>'
            )
        html.append("</details>")
    html.append(
        "<h2>輔助數值</h2><p>每段等權平均。超界與殘差變動只作診斷，不計入票數。</p><section><table><tr><th>版本</th><th>回縮 MAE</th><th>全幀超界率</th><th>近靜區變動</th></tr>"
    )
    for k in ("off", "art", "fast", "edge"):
        scores = [v[k] for v in audit["clips"].values()]
        a, b, c = [sum(s[j] for s in scores) / len(scores) for j in (0, 3, 5)]
        html.append(
            f"<tr><td>{labels[k]}</td><td>{a:.7f}</td><td>{b:.4%}</td><td>{c:.8f}</td></tr>"
        )
    return "".join(html) + "</table></section></html>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ballot", type=Path)
    raw = parser.parse_args().ballot.read_bytes()
    report = verify(raw)
    with d.lock(FOLDER):
        original = FOLDER / "original.json"
        if original.exists():
            require(original.read_bytes() == raw, "first ballot already archived")
        else:
            with original.open("xb") as f:
                f.write(raw)
        once(FOLDER / "summary.json", report)
        page = report_html(
            report,
            locked()[0],
            d.read(ROOT / "audit.json"),
            d.read(ROOT / "diagnostics/summary.json"),
        )
        (FOLDER / "report.html").write_text(page)
    print(report["decision"], report["titles"], report["groups"])


if __name__ == "__main__":
    main()
