# AniMender

**AniMender 是一套用於 mpv 的即時動畫修復與升頻模型。** 支援 360p 以上的任意 SDR 解析度，不限寬高比。每支 GLSL Shader 都內含模型權重，播放時無需安裝 Python。

**[下載 Fast ×2 · 499 KB](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-Fast-x2.glsl)** · [三款合集](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-v1.0.1-GLSL.zip) · [快速開始](#快速開始) · [模型架構](#模型架構) · [效能與畫質](#效能與畫質) · [English](README.md)

![《夜晚的水母不會游泳》中央瀏海特寫。左上為 Bilinear，右上為 Anime4K UL，左下為 ArtCNN C4F32，右下為 AniMender Quality ×2。](assets/bangs.png)

*《夜晚的水母不會游泳》第 4 集。* 同一幀從 1080p 升頻至 4K，將眉間的瀏海放大 2 倍，對照髮梢的尖角與斜線。

**與 v1.0.1 Quality ×2 拖曳比較** · [Bilinear](https://ribeye0.github.io/AniMender/?lang=zh-TW&view=bangs&left=bilinear) · [Anime4K UL](https://ribeye0.github.io/AniMender/?lang=zh-TW&view=bangs&left=anime4k_ul) · [ArtCNN C4F32](https://ribeye0.github.io/AniMender/?lang=zh-TW&view=bangs&left=artcnn)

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

扣除 mpv 加上的黑邊後，畫面**寬、高都放大至少 1.3×** 時，Fast ×2 和 Quality ×2 才會啟用。未達門檻時，Auto 會使用 Fast ×1。

**色彩相容性**　AniMender 主要以 BT.709 SDR 動畫訓練及驗證。其他 SDR 片源也能使用，畫質尚未完整評估。手動載入會覆蓋本次播放的 Shader 清單，請避開 HDR 影片。

<details>
<summary>Linux 安裝與自動切換</summary>

1. 將 [AniMender-v1.0.1-GLSL.zip](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-v1.0.1-GLSL.zip) 解壓到 `~/.config/mpv/shaders/`。可用 [SHA256SUMS](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/SHA256SUMS) 核對下載檔。
2. 將 [mpv.conf](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/examples/mpv/mpv.conf) 的 `[animender-auto]` 段落附加到自己的 `mpv.conf`，把 [animender.lua](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/examples/mpv/animender.lua) 放在同一目錄。
3. 執行 `mpv --profile=animender-auto "video.mkv"`。需安裝支援 Lua 的 mpv、`ffprobe` 和 `sha256sum`。

Auto 會依顯示尺寸，在 Fast ×1 和 Fast ×2 之間切換。支援高度至少 360 像素的本機 SDR 影片（8 或 10 位元、4:2:0），包括 BT.601、BT.709、BT.2020 SDR 和 sRGB。色彩標記缺漏時，Auto 預設按 SDR 處理。偵測到 HDR（如 PQ、HLG 或 Dolby Vision）或已有其他 Shader 時，Auto 不會介入。

| [快捷鍵](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/examples/mpv/input.conf) | 功能 |
|---|---|
| F6 | 切換 Quality ×2 |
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

### 跨解析度實測 · v1.0.1

三組測試中，**Quality ×2** 的平均 PSNR、SSIM 和 LPIPS 都在九種方法中排名第一。**Fast ×2** 的 PSNR 只差 0.06–0.08 dB，在 RX 9070 XT 上的每幀 GPU 渲染耗時中位數也都較低。

[依解析度、作品與集數查看結果](https://ribeye0.github.io/AniMender/?lang=zh-TW&res=540#benchmark)

《魔女之旅》和《契約之吻》各三集，379 組連續雙幀中有 344 組通過三個解析度的對齊檢查。兩部作品等權平均。每種方法、每個解析度各計時 216 幀。P50 和 P95 為暖機後的每幀 GPU 渲染耗時。各組參考畫面的處理方式不同，請在同一解析度內比較。

<details>
<summary>360p → 720p</summary>

以 Lanczos3 將 1080p BD 縮至 720p 作為參考。Quality ×2 的平均 PSNR 比 Anime4K UL 高 0.356 dB，六集中有四集領先。 [查看逐集結果](https://ribeye0.github.io/AniMender/?lang=zh-TW&res=360#benchmark)

| 方法 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
|---|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | **32.555** | **0.92766** | **0.09620** | 0.854 | 1.155 |
| AniMender Fast ×2 | 32.487 | 0.92684 | 0.09676 | 0.654 | 0.913 |
| Anime4K UL | 32.199 | 0.91901 | 0.10270 | 0.941 | 1.258 |
| AniSD i4 | 32.004 | 0.91939 | 0.10758 | 2.466 | 3.286 |
| ArtCNN C4F32 | 31.854 | 0.91214 | 0.10778 | 1.591 | 2.178 |
| Ani4K v2 | 31.451 | 0.91202 | 0.12918 | 2.484 | 3.289 |
| EWA LanczosSharp | 31.334 | 0.90656 | 0.14504 | 0.184 | 0.196 |
| Bilinear | 30.893 | 0.90425 | 0.16144 | **0.052** | **0.070** |
| NNEDI3 | 30.348 | 0.90156 | 0.12410 | 0.803 | 1.065 |

</details>

<details>
<summary>540p → 1080p</summary>

直接與 1080p BD 比對。Quality ×2 的平均 PSNR 比 ArtCNN C4F32 高 1.050 dB。 [查看逐集結果](https://ribeye0.github.io/AniMender/?lang=zh-TW&res=540#benchmark)

| 方法 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
|---|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | **35.273** | **0.94834** | **0.09198** | 1.745 | 2.251 |
| AniMender Fast ×2 | 35.197 | 0.94777 | 0.09253 | 1.605 | 1.692 |
| AniSD i4 | 34.575 | 0.94194 | 0.10405 | 5.202 | 6.802 |
| Anime4K UL | 34.501 | 0.93955 | 0.10423 | 1.844 | 2.449 |
| ArtCNN C4F32 | 34.223 | 0.93495 | 0.10504 | 3.716 | 4.138 |
| Ani4K v2 | 34.094 | 0.93758 | 0.11789 | 5.266 | 6.995 |
| EWA LanczosSharp | 33.922 | 0.93289 | 0.13150 | 0.293 | 0.390 |
| Bilinear | 33.379 | 0.93053 | 0.14528 | **0.120** | **0.139** |
| NNEDI3 | 32.654 | 0.92783 | 0.11595 | 1.751 | 2.600 |

</details>

<details>
<summary>720p → 1440p · 代理評估</summary>

以 Lanczos3 將 1440p 輸出縮回 1080p 與 BD 比對。沒有原生 1440p 參考畫面，無法驗證超過 1080p 的細節。 [查看逐集結果](https://ribeye0.github.io/AniMender/?lang=zh-TW&res=720#benchmark)

| 方法 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
|---|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | **38.925** | **0.96660** | **0.05615** | 3.409 | 3.854 |
| AniMender Fast ×2 | 38.867 | 0.96637 | 0.05633 | 2.598 | 2.733 |
| Anime4K UL | 38.086 | 0.96069 | 0.06271 | 3.932 | 4.272 |
| AniSD i4 | 38.059 | 0.96176 | 0.06199 | 8.597 | 10.894 |
| Ani4K v2 | 37.878 | 0.96052 | 0.06480 | 8.808 | 10.741 |
| ArtCNN C4F32 | 37.803 | 0.95818 | 0.05969 | 5.236 | 6.884 |
| EWA LanczosSharp | 37.624 | 0.95751 | 0.06795 | 0.496 | 0.703 |
| Bilinear | 36.834 | 0.95569 | 0.08346 | **0.205** | **0.259** |
| NNEDI3 | 35.426 | 0.95198 | 0.06416 | 3.808 | 4.280 |

</details>

### 三部作品的 540p 畫質與 4K 播放耗時

這組測試另含《夜晚的水母不會游泳》。[比較該作的九種 720p → 1440p 升頻畫面](https://ribeye0.github.io/AniMender/?lang=zh-TW&input=720&scene=7&left=anime4k_ul&right=quality)

![九種方法的 RGB PSNR 與 GPU 渲染耗時，越靠左上越好](assets/psnr.zh-TW.png)

在三部動畫的 540p → 1080p 配對測試中，**Quality ×2** 的 RGB PSNR 比 ArtCNN C4F32 高 **0.991 dB**，比 Anime4K UL 高 **0.637 dB**。在 RX 9070 XT 播放 1080p → 4K 時，Quality ×2 的每幀 GPU 渲染耗時中位數為 **6.12 ms**，Fast ×2 為 **4.38 ms**。

[對照 4K 畫面與數據](https://ribeye0.github.io/AniMender/?lang=zh-TW#playback)

<details>
<summary>完整數據、LPIPS 與測試設定</summary>

| 方法 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
|---|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | **34.637** | **0.94868** | **0.08682** | 6.12 | 7.99 |
| AniMender Fast ×2 | 34.558 | 0.94799 | 0.08725 | 4.38 | 5.75 |
| AniSD i4 | 34.011 | 0.94218 | 0.09844 | 18.56 | 21.44 |
| Anime4K UL | 34.000 | 0.94014 | 0.09709 | 7.39 | 9.32 |
| ArtCNN C4F32 | 33.646 | 0.93489 | 0.09952 | 11.17 | 13.99 |
| Ani4K v2 | 33.350 | 0.93660 | 0.11473 | 18.36 | 21.27 |
| EWA LanczosSharp | 33.185 | 0.93156 | 0.12954 | 1.38 | 1.63 |
| Bilinear | 32.611 | 0.92890 | 0.14245 | **0.42** | **0.55** |
| NNEDI3 | 31.841 | 0.92596 | 0.11117 | 6.86 | 8.73 |

![九種方法的 LPIPS 與 GPU 渲染耗時，越靠左上越好](assets/lpips.zh-TW.png)

- **畫質**取自《魔女之旅》《契約之吻》《夜晚的水母不會游泳》各三集，共 569 組對齊的連續雙幀樣本。從 540p 串流擷取 96×96 區塊，拼成 1920×1080 影像後以 libplacebo 放大兩倍，再取每個區塊中央的 120×120 像素與 1080p 參考畫面比對。三部作品等權平均，LPIPS 使用 AlexNet。NNEDI3 在此設定下約有半像素偏移，保留原始輸出計分。
- **耗時**取自九段 1080p 影片，輪替測試順序，每段暖機後取 36 幀，合併每種方法的 324 幀計算 P50、P95。計時涵蓋 mpv 全部 GPU 渲染階段，排除解碼、啟動與顯示。沒有原生 4K 參考畫面，圖中的畫質分數只代表 540p → 1080p。
- **設定**採用 mpv 0.42.0、gpu-next、Vulkan（RADV）、`cscale=ewa_lanczos`。雙線性插值使用 `scale=bilinear`，其他方法使用 `scale=ewa_lanczossharp`。AniMender 使用 [v1.0.1 正式版](https://github.com/ribeye0/AniMender/releases/tag/v1.0.1) 的 GLSL 檔。

</details>

<details>
<summary>《魔女之旅》· 雙線性插值與 Quality ×2</summary>

![《魔女之旅》第 5 集，兩種方法升頻到 4K 後的相同區域](assets/ashen.png)

*第 5 集，灰白髮絲與眼睫。兩邊都取自相同的 768×480 區域。* [比較九種方法](https://ribeye0.github.io/AniMender/?lang=zh-TW)

</details>

<details>
<summary>v1.0.0 播放效能 · RX 9070 XT 與 RTX 5090</summary>

每幀 GPU 渲染耗時，單位為毫秒（P50 / P95）。Fast ×1 維持 1080p，兩款 ×2 輸出 4K。

| 顯示卡 | Fast ×1 | Fast ×2 | Quality ×2 |
|---|---:|---:|---:|
| RX 9070 XT | 4.15 / 5.42 | 4.37 / 5.78 | 6.23 / 8.02 |
| RTX 5090 | 3.34 / 6.59 | 3.62 / 7.17 | 5.55 / 6.00 |

測試環境為 Linux、mpv 0.42.0、gpu-next 與 Vulkan。每組測試四輪，暖機後各取 120 幀，共 480 幀。RX 9070 XT 使用動畫片段，RTX 5090 使用雲端虛擬桌面與合成影片，兩列不宜直接比較。首次編譯 Shader 的時間另計，空快取時可能比早期版本久。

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
