"""Build a local P11 report using only verified run artifacts, with a crop comparator."""

import argparse
from html import escape
import json
from pathlib import Path
import statistics
from animender import dataset
from animender.model import SR_VARIANTS
from animender.sr_qa import require
from animender.sr_review import LABELS

TEMPLATE = """<!doctype html>
<html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AniMender · P11 架構初篩</title>
<style>
*{box-sizing:border-box}body{margin:0;font:16px/1.72 system-ui,sans-serif;color:#292238;background:#fcfbfe}
main{max-width:1050px;padding:34px clamp(14px,4vw,42px) 70px;margin:auto}
header{border-top:3px solid #7047ae;padding-top:20px}small,.sub{color:#6b6279;font-size:14px}
h1{font-size:clamp(25px,4.4vw,42px);margin:5px 0;letter-spacing:-.035em}h2{font-size:22px;margin:42px 0 6px}
p{max-width:84ch}a{color:#634299}b{color:#553283}code{overflow-wrap:anywhere;font-size:13px}
nav{display:flex;gap:18px;flex-wrap:wrap;font-size:14px}.lead{background:#f1ecfa;border-left:3px solid #754da6;padding:15px 20px;margin:22px 0}
.scroll{overflow:auto;margin:12px 0}table{border-collapse:collapse;min-width:100%;font:14px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}
td,th{padding:9px 12px;border-bottom:1px solid #e0dbe9;text-align:right;white-space:nowrap}
th{color:#5b4a70;font-weight:600;background:#f4f0f8}td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:#f4f0f8}
td:first-child{font-weight:600}tr:hover td{background:#eee6fb}label{font-size:14px}select,button{font:inherit;color:#39225d;background:white;border:1px solid #c6b7d8;border-radius:6px;padding:6px;max-width:100%}
.inputs{display:flex;align-items:end;gap:10px;flex-wrap:wrap;margin:15px 0}.inputs label{max-width:100%}
.gallery{display:flex;flex-wrap:wrap;gap:12px;align-items:start}.pair{max-width:100%;overflow:auto}
img{display:block;width:384px;height:192px}.caption{font-size:14px;color:#624783;font-weight:650}
details{margin:16px 0}summary{cursor:pointer;color:#60448d}footer{margin-top:35px;border-top:1px solid #d1c8df;padding-top:15px}
@media(max-width:520px){main{padding-top:18px}table{font-size:13px}td,th{padding:8px}nav{gap:11px}}
</style>
<main><header><small>ANIMENDER　/　P11　·　SDR ×2</small><h1>三種架構的 5,000 步初篩</h1>
<nav><a href="#score">代理驗證</a><a href="#gallery">4K 實片</a><a href="#deploy">著色器</a><a href="#train">訓練紀錄</a></nav>
<div class="lead">@@conclusion@@</div></header>
<p>固定同一份 64 集訓練、8 集驗證資料。三組從頭訓練，各抽 160,000 筆，每筆從雙幀中抽一格。採用相同順序、水平翻轉、seed 42 和餘弦排程。只比較末步 EMA。</p>
<h2 id="score">540p → 1080p 代理驗證</h2>
<p class="sub">@@counts@@。以雙幀中央 120×120 計算。先合併各作品的 RGB 平方誤差，再換算 PSNR。兩部作品各占一半。逐集退步以 bicubic 為基準。</p>
@@macro@@
<p class="sub">線條、平塗、靜區誤差越小越好。此表以 0–1 原始誤差乘 1,000 顯示。線條取 HQ 亮度 3×3 範圍至少 12/255，平塗取至多 4/255 的區域並計算色度誤差。靜區要求 HQ 雙幀 3×3 各通道差至多 2/255，量測輸出幀差偏離 HQ 幀差的程度。</p>
@@titles@@
<details><summary>八集逐集 PSNR（dB）</summary>@@episodes@@</details>
<h2 id="gallery">1080p → 2160p 實片檢視</h2>
<p>24 段開發片共 @@frames@@ 格，來自 22 組內容。下方顯示每段預選畫格的同一區域。兩張裁片各為 384×192，窄螢幕可橫向捲動。比較圖是 PyTorch 模型的 4K 輸出。</p>
<div class="inputs"><label>開發片<br><select id="clip"></select></label>
<label>位置<br><select id="roi"><option value="line">上方線條</option><option value="lower">下方文字帶</option></select></label>
<label>左圖<br><select id="left"></select></label><label>右圖<br><select id="right"></select></label>
<button id="swap">左右交換</button></div>
<div class="gallery"><div class="pair"><span class="caption" id="a"></span><img alt="左側 4K 裁片" id="imgA"></div>
<div class="pair"><span class="caption" id="b"></span><img alt="右側 4K 裁片" id="imgB"></div></div>
<p id="location" class="sub"></p>
<p>@@visual@@</p>
@@diag@@
<p class="sub">實片缺少原生 4K 參考。回縮差是輸出經 2×2 面積平均後與串流的 RGB 差異。超界比例是亮度超出來源 3×3 範圍達 4/255 的像素占比。靜區變動比較相鄰影格相對雙線性基底的亮度殘差。這些指標用於檢查風險，不能直接用來判斷畫質勝負。</p>
<h2 id="deploy">4K Shader 逐像素驗證</h2>
<p>RX 9070 XT · mpv gpu-next · Vulkan。每組兩段實片各三格。表列相對同一模型 FP32 輸出的最差誤差。僅做暫停讀回，沒有測量持續播放效能。</p>
@@gpu@@
<h2 id="train">RTX 4070 Ti 訓練紀錄</h2>
<p class="sub">每 1,000 步儲存狀態。下表顯示每次快驗使用的固定子集。最終選型採用上方全驗結果。計時排除驗證、匯出和存檔。峰值為 PyTorch 配置顯存。</p>
@@steps@@
@@runtime@@
<details><summary>資料與抽樣摘要</summary><p>封存 SHA-256<br><code>@@seal@@</code></p><p>順序與增強 SHA-256<br><code>@@order@@</code></p>@@series@@</details>
<footer><a href="comparison.json">評測 JSON</a> · <a href="review/diagnostics.json">4K 診斷</a> · <a href="vulkan/results.json">著色器誤差</a> · <a href="experiment.json">實驗設定</a></footer>
</main>
<script>
const data=@@data@@, el=id=>document.getElementById(id);
data.clips.forEach((c,i)=>el("clip").add(new Option(c.title+" · "+c.id.slice(-3),i)));
["left","right"].forEach(id=>data.labels.forEach(v=>el(id).add(new Option(v.toUpperCase(),v))));
el("left").value="bicubic"; el("right").value=data.focus;
function show(){
 const c=data.clips[el("clip").selectedIndex],roi=el("roi").value;
 for(const [sel,label,img] of [["left","a","imgA"],["right","b","imgB"]]){
  const m=el(sel).value; el(label).textContent=m.toUpperCase();
  el(img).src="review/"+c.id+"-"+roi+"-"+m+".png";
 }
 el("location").textContent="PTS "+(c.us/1000000).toFixed(3)+" 秒　·　4K 左上座標 "+c.boxes[roi].map(v=>v*2).join(", ");
}
document.querySelectorAll("select").forEach(s=>s.onchange=show);
el("swap").onclick=()=>{const t=el("left").value;el("left").value=el("right").value;el("right").value=t;show()};show();
</script></html>"""


def table(headers, rows):
    def tr(tag, row):
        return (
            "<tr>" + "".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in row) + "</tr>"
        )

    return (
        '<div class="scroll"><table>'
        + tr("th", headers)
        + "".join(tr("td", r) for r in rows)
        + "</table></div>"
    )


def make(root, notes):
    def read(name):
        return dataset.read(root / name)

    cfg = read("experiment.json")
    summary = read("comparison.json")
    docs = read("interpolation.json")
    diag = read("review/diagnostics.json")
    vk = read("vulkan/results.json")
    order = read("order.json")
    if (root / "approved.json").exists():
        approve = read("approved.json")
        require(approve["sha256"] == cfg["seal"], "wrong approved data")
    else:
        from animender.sr_sources import BASE
        from animender.sr_qa import portable

        doc = portable(BASE / "shards", "screen", cfg["seal"])
        approve = dict(
            counts={
                s: sum(x["kept"] for x in doc["stats"] if x["split"] == s)
                for s in ("train", "val")
            }
        )
    names = notes["names"]
    frames = read("native/manifest.json")["clips"]
    view = dict(
        conclusion=escape(notes["conclusion"]),
        visual=escape(notes["visual"]),
        seal=cfg["seal"],
        order=cfg["order"],
        frames=f"{diag['frames']:,}",
        counts=f"訓練 {approve['counts']['train']:,} 組，驗證 {approve['counts']['val']:,} 組",
    )
    steps = []
    runtime = []
    gpu = []
    for v in SR_VARIANTS:
        docs[v] = read(v + "/final.json")["metrics"]
        history = [read(f"{v}/step-{i:06}.json") for i in range(1000, 5001, 1000)]
        steps.append(
            [v.upper(), *[f"{h['quick']['macro']['psnr']:.4f}" for h in history]]
        )
        logs = [
            e
            for i in range(1000, 5001, 1000)
            for e in read(f"{v}/step-{i:06}.metrics.json")
        ]
        require([e["step"] for e in logs] == list(range(1, 5001)), "incomplete history")
        ms = sorted(e["ms"] for e in logs)
        runtime.append(
            [
                v.upper(),
                f"{sum(ms) / 60000:.2f}",
                f"{statistics.median(ms):.2f}",
                f"{ms[4749]:.2f}",
                f"{max(e['peak_mib'] for e in logs):.0f}",
                f"{100 * sum(e['wait_ms'] for e in logs) / sum(ms):.2f}%",
            ]
        )
        shots = [r for k, r in vk.items() if k.endswith("-" + v)]
        require(len(shots) == 6, "missing GPU captures")
        gpu.append(
            [
                v.upper(),
                *[
                    f"{max(s[m] for s in shots):.7f}"
                    for m in ["fusion", "mae", "p99", "edge_max"]
                ],
            ]
        )
    view["gpu"] = table(["模型", "FP32 融合", "MAE", "P99", "邊界最大值"], gpu)
    view["steps"] = table(["快驗 PSNR", "1k", "2k", "3k", "4k", "5k"], steps)
    view["runtime"] = table(
        ["模型", "更新時間（分）", "中位 ms", "P95 ms", "峰值 MiB", "資料等待"], runtime
    )
    view["series"] = table(
        ["系列", "抽樣次數", "不同集內鏡頭"],
        [[k, n, order["unique_shots"][k]] for k, n in sorted(order["counts"].items())],
    )
    rows = []
    diagnostics = []
    for v in LABELS:
        m = summary[v]["macro"]
        rows.append(
            [
                v.upper(),
                f"{m['psnr']:.4f}",
                f"{m['ssim']:.6f}",
                *[
                    f"{1000 * m[k]:.3f}"
                    for k in ("line_mae", "flat_chroma", "static_delta")
                ],
                summary[v]["regressions"],
            ]
        )
        q = diag["macro"][v]
        diagnostics.append(
            [
                v.upper(),
                f"{q['backprojection_mae']:.6f}",
                f"{100 * q['overshoot_fraction']:.4f}%",
                f"{q['static_delta']:.6f}",
            ]
        )
    view["macro"] = table(
        ["方法", "PSNR ↑", "SSIM ↑", "線條 ↓", "平塗 ↓", "靜區 ↓", "退步集數"], rows
    )
    view["diag"] = table(["方法", "回縮差", "亮度超界比例", "靜區變動"], diagnostics)
    for k in ["titles", "episodes"]:
        rows = []
        for uid, m in docs["bicubic"][k].items():
            name = names[uid] if k == "titles" else names[m["family"]] + " " + uid[-3:]
            rows.append(
                [name, m["pairs"], *[f"{docs[v][k][uid]['psnr']:.4f}" for v in LABELS]]
            )
        view[k] = table(["作品", "雙幀", *[v.upper() for v in LABELS]], rows)
    clips = [
        dict(
            id=c["id"],
            title=names[c["id"].rsplit("_", 1)[0]],
            us=c["pts"][c["samples"][1]],
            boxes=c["boxes"],
        )
        for c in frames
    ]
    view["data"] = json.dumps(
        dict(clips=clips, labels=LABELS, focus=notes["focus"])
    ).replace("<", "\\u003c")
    content = TEMPLATE
    for k, v in view.items():
        content = content.replace("@@" + k + "@@", v)
    require("@@" not in content, "missing report section")
    (root / "report.html").write_text(content, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/p11"))
    a = p.parse_args()
    notes = a.out / "notes.json"
    if notes.exists():
        make(a.out, dataset.read(notes))
    else:
        names = {
            c["id"].rsplit("_", 1)[0]
            for c in dataset.read(a.out / "native" / "manifest.json")["clips"]
        }
        make(
            a.out,
            dict(
                names={k: k for k in names},
                visual="請比對同一區域的筆畫、輪廓及光暈。",
                conclusion="固定 5,000 步的驗證結果。",
                focus="sr-b",
            ),
        )
