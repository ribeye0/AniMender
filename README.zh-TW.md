# AniMender

**AniMender 是一套用於 mpv 的即時動畫修復與升頻模型。** 支援高度至少 360 像素的 SDR 動畫，不限寬高比。每支 GLSL Shader 都內含模型權重，播放時無需安裝 Python。

**[下載 Fast ×2 · 499 KB](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-Fast-x2.glsl)** · [三款合集](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-v1.0.1-GLSL.zip) · [快速開始](#快速開始) · [模型架構](#模型架構) · [效能與畫質](#效能與畫質) · [English](README.md)

![《夜晚的水母不會游泳》中央瀏海特寫。左上為 Bilinear，右上為 Anime4K UL，左下為 ArtCNN C4F32，右下為 AniMender Quality ×2。](assets/bangs.png)

*《夜晚的水母不會游泳》第 4 集。* 同一幀從 1080p 升頻至 4K，將眉間的瀏海放大 2 倍，對照髮梢的尖角與斜線。

**與 Quality ×2 拖曳比較** · [Bilinear](https://ribeye0.github.io/AniMender/?lang=zh-TW&view=bangs&left=bilinear) · [Anime4K UL](https://ribeye0.github.io/AniMender/?lang=zh-TW&view=bangs&left=anime4k_ul) · [ArtCNN C4F32](https://ribeye0.github.io/AniMender/?lang=zh-TW&view=bangs&left=artcnn)

## 快速開始

使用支援 `gpu-next` 的 mpv 播放 **SDR** 動畫。下載 Fast ×2 後，在檔案所在目錄執行以下指令，將 `video.mkv` 換成影片路徑。

```bash
mpv --vo=gpu-next --fullscreen --glsl-shaders=./AniMender-Fast-x2.glsl "video.mkv"
```

| 模型 | 輸出 | 適用情境 |
|---|---|---|
| [Fast ×2](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-Fast-x2.glsl) | 2× | 1440p 或 4K 播放的首選，GPU 負擔較低 |
| [Quality ×2](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-Quality-x2.glsl) | 2× | GPU 有餘裕時，優先保留細節 |
| [Fast ×1](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-Fast-x1.glsl) | 1× | 原尺寸修復，後續縮放交給 mpv |

**×2 啟用條件**　扣除 mpv 加上的黑邊後，寬、高都須放大至少 **1.3×**。將輸入寬、高各乘以 1.3，再分別無條件進位到整數像素。手動載入的 ×2 在門檻以下會跳過運算，Auto 則切換至 Fast ×1。

| SDR 片源範例 | 最小啟用尺寸 | ×2 輸出 |
|---|---|---|
| 640×360 | 832×468 | 1280×720 |
| 854×480 | 1111×624 | 1708×960 |
| 960×540 | 1248×702 | 1920×1080 |
| 1280×720 | 1664×936 | 2560×1440 |
| 1920×800 | 2496×1040 | 3840×1600 |
| 1920×1080 | 2496×1404 | 3840×2160 |
| 2560×1440 | 3328×1872 | 5120×2880 |

播放時會動態判斷輸入尺寸。高解析度能否正常運作，取決於顯存容量與 GPU 的紋理尺寸上限。

例如 540p 在 1080p 螢幕全螢幕播放時，模型直接輸出 1080p。720p 在同一螢幕播放時，模型先輸出 1440p，mpv 再用 `dscale` 縮小。顯示尺寸大於模型輸出時，mpv 用 `scale` 放大。手動載入會覆蓋本次播放的 Shader 清單。

**色彩相容性**　AniMender 主要以 BT.709 SDR 動畫訓練及驗證。其他 SDR 片源也能使用，畫質尚未完整評估。模型未針對 HDR 最佳化，手動載入時請避開 HDR 影片。

<details>
<summary>Linux 安裝與自動切換</summary>

1. 將 [AniMender-v1.0.1-GLSL.zip](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-v1.0.1-GLSL.zip) 解壓到 `~/.config/mpv/shaders/`。可用 [SHA256SUMS](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/SHA256SUMS) 核對下載檔。
2. 將 [mpv.conf](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/examples/mpv/mpv.conf) 的 `[animender-auto]` 段落附加到自己的 `mpv.conf`，把 [animender.lua](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/examples/mpv/animender.lua) 放在同一目錄。
3. 執行 `mpv --profile=animender-auto "video.mkv"`。需安裝支援 Lua 的 mpv、`ffprobe` 和 `sha256sum`。

Auto 會依顯示尺寸，在 Fast ×1 和 Fast ×2 之間切換。支援高度至少 360 像素且色彩標記完整的本機 SDR 影片（8 或 10 位元、4:2:0），包括 BT.601、BT.709、BT.2020 SDR 和 sRGB。偵測到 HDR（如 PQ、HLG 或 Dolby Vision）或已有其他 Shader 時，Auto 不會介入。

| [快捷鍵](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/examples/mpv/input.conf) | 功能 |
|---|---|
| F6 | 切換 Quality ×2 |
| F7 | 色彩標記不完整時，僅在確定影片為 SDR 後按下。換檔即重設，無法略過 HDR 保護 |
| F8 | 切換至 Fast ×1 或恢復自動選擇 |
| F9 | 暫停或恢復處理 |

範例保留使用者的縮放設定。日常播放可搭配 `scale=ewa_lanczossharp`、`cscale=ewa_lanczossharp` 和 `dscale=mitchell`。

</details>

<details>
<summary>升級、退版與首次啟動</summary>

先關閉 mpv 並備份檔案。手動載入只需換掉使用中的 Shader。Auto 會核對三支 Shader，缺檔、混用版本或校驗失敗都會停用。

- **更新 Auto**　請同時更新 [animender.lua](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/examples/mpv/animender.lua) 和三款合集，再重開 mpv。搭配舊合集時，仍受原有的輸入尺寸限制。
- **還原備份**　先還原備份中的三支 Shader，再還原配套的 `animender.lua`。
- **切換全螢幕時卡頓**　加入 [mpv.conf](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/examples/mpv/mpv.conf) 的 `[animender-fullscreen]` 段落，試用 `--profile=animender-auto,animender-fullscreen`。退出全螢幕後，視窗可能維持較大尺寸。
- **預熱 Vulkan 快取**　Linux 使用者可下載 [prime_shaders.py](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/scripts/prime_shaders.py)，執行 `python3 prime_shaders.py ~/.config/mpv/shaders`。工具會短暫播放兩次全螢幕黑畫面，確認能讀回快取。預熱 ×2 仍須達到啟用門檻。

</details>

## 模型架構

![單幀推論、EdgeRepConv 卷積核融合與三款模型的輸出層](assets/pipeline.svg)

訓練資料來自逐幀對齊的串流版與高畫質片源。推論時，模型將每組 2×2 像素重排到通道維度，在寬高各減半的特徵圖上運算（以 1080p 為例，大小為 960×540，另加邊界填充）。兩款 ×2 都學習修正雙線性插值的結果，輸出層分別採用 1×1（Fast）和 3×3（Quality）卷積。

匯出時，EdgeRepConv 的多個分支會合併為單一卷積。每幀共執行八個 GPU 運算階段。

[模型](animender/model.py) · [GLSL 匯出](animender/export.py) · [畫質評估](animender/sr_evaluate.py)

## 效能與畫質

v1.0.1 沿用 v1.0.0 的模型權重。下列數據保留各自的測試版本與解析度。新增的輸入尺寸已驗證可正常運作，尚未逐一重測效能。

### v1.0.0 播放效能

每幀 GPU 渲染耗時，單位為毫秒（P50 / P95）。Fast ×1 維持 1080p，兩款 ×2 輸出 4K。

| 顯示卡 | Fast ×1 | Fast ×2 | Quality ×2 |
|---|---:|---:|---:|
| RX 9070 XT | 4.15 / 5.42 | 4.37 / 5.78 | 6.23 / 8.02 |
| RTX 5090 | 3.34 / 6.59 | 3.62 / 7.17 | 5.55 / 6.00 |

測試環境為 Linux、mpv 0.42.0、gpu-next 與 Vulkan。每組測試四輪，暖機後各取 120 幀，共 480 幀。RX 9070 XT 使用動畫片段，RTX 5090 使用雲端虛擬桌面與合成影片，兩列不宜直接比較。首次編譯 Shader 的時間另計，空快取時可能比早期版本久。

### 九種升頻方法比較

![九種升頻方法的 PSNR 與 GPU 耗時，越靠左上越好](assets/psnr.zh-TW.png)

在這組獨立的 RX 9070 XT 測試中，Fast ×2 每幀 **4.48 ms**，Quality ×2 每幀 **6.13 ms**，後者的 PSNR 高 **0.079 dB**。圖表使用 RADV 開發版。Fast ×2 與 v1.0.0 相同，Quality ×2 在 v1.0.0 保留權重並調整了迴圈寫法。

<details>
<summary>LPIPS、測試資料與渲染設定</summary>

![九種升頻方法的 LPIPS 與 GPU 耗時，越靠左下越好](assets/lpips.zh-TW.png)

- **畫質**　《魔女之旅》、《Engage Kiss》和《夜晚的水母不會游泳》各取三集，共 569 組配對影格。測試 540p → 1080p，三部作品等權平均。這些場景沒有原生 4K 參考影像。
- **耗時**　測試 1080p → 4K，每種方法取九段影片，暖機後共 324 幀。Ani4K v2 和 NNEDI3 以相同設定另測。NNEDI3 約有半像素偏移，會影響 PSNR，評估時保留原始輸出。
- **畫面對照**　Bilinear 使用 `scale=bilinear`，其餘方法使用 `scale=ewa_lanczossharp`，色度統一使用 `cscale=ewa_lanczos`。

</details>

<details>
<summary>《魔女之旅》｜雙線性插值與 Quality ×2</summary>

![《魔女之旅》第 5 集，雙線性插值與 AniMender Quality ×2 的 4K 局部對照](assets/ashen.png)

*《魔女之旅》第 5 集，1080p → 4K，兩側各裁切相同位置的 768×480 區域。* [互動比較九種升頻方法](https://ribeye0.github.io/AniMender/?lang=zh-TW)

</details>

<details>
<summary>開發版獨立驗證集與 Fast ×1 長時間播放</summary>

**540p → 1080p 畫質**　兩部作品共 24 集、2,825 組配對影格，兩部作品等權平均。

| 方法 | RGB PSNR ↑ | SSIM ↑ |
|---|---:|---:|
| Bilinear | 33.016 dB | 0.946714 |
| Bicubic | 33.870 dB | 0.949372 |
| Fast ×2 | 35.369 dB | 0.964106 |
| Quality ×2 | **35.486 dB** | **0.964755** |

另以 25 集未參與訓練的影片測試 Fast ×1 原尺寸修復。每集的平均 PSNR 均有提升，兩部作品平均提升 **0.468 dB**。

| 1080p 輸入，23.976 fps | 每幀 GPU 耗時（P50） | 最高單輪 P95 |
|---|---:|---:|
| Fast ×1 → 1080p | 16.47 ms | 18.31 ms |
| mpv EWA Lanczos → 4K | 1.40 ms | 1.41 ms |
| Fast ×1 ＋ EWA Lanczos → 4K | 17.17 ms | 19.05 ms |

RX 9070 XT，mpv 0.42.0，Vulkan，軟體解碼，`--no-config --scale=ewa_lanczos`。每組三輪，每輪暖機至少 30 秒後量測 5 分鐘。正式量測無掉幀，Fast ×1 放大至 4K 有兩輪在暖機時各掉一幀。長時間播放測試僅涵蓋[開發版 aad9a21](https://github.com/ribeye0/AniMender/tree/aad9a21abeacb57e93408efbe384ac5c39c8fd47) 的 Fast ×1。

</details>

## 授權條款

AniMender 採用 [MIT 授權條款](LICENSE)。動畫截圖的著作權歸各自的權利人所有，不適用 MIT 授權條款。
