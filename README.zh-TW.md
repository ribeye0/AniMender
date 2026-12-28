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

**Quality ×2** 在三檔解析度的平均 PSNR、SSIM 與 LPIPS 都排名第一。**Fast ×2** 的 PSNR 低 0.045–0.087 dB，三檔的 GPU 渲染耗時中位數都更低。

[依解析度、作品與集數查看結果](https://ribeye0.github.io/AniMender/?lang=zh-TW&res=540#benchmark)

《魔女之旅》《契約之吻》《夜晚的水母不會游泳》各三集。569 組連續雙幀中有 530 組通過三檔解析度的對齊檢查，所有方法都用這批樣本計分，三部作品等權平均。P50、P95 為 RX 9070 XT 暖機後的每幀 GPU 渲染耗時，每種方法每檔計時 324 幀。各檔參考畫面的處理方式不同，請在同一解析度內比較。

<details>
<summary>360p → 720p</summary>

以 Lanczos3 將 1080p BD 縮至 720p 作為參考。 [查看逐集結果](https://ribeye0.github.io/AniMender/?lang=zh-TW&res=360#benchmark)

| 方法 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
|---|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | **32.383** | **0.93047** | **0.09169** | 1.023 | 1.171 |
| Anime4K UL | 32.375 | 0.92469 | 0.09349 | 1.203 | 1.258 |
| AniMender Fast ×2 | 32.302 | 0.92957 | 0.09239 | 0.663 | 0.922 |
| ArtCNN C4F32 | 31.901 | 0.91669 | 0.09981 | 1.669 | 2.138 |
| AniSD i4 | 31.880 | 0.92271 | 0.10347 | 2.726 | 3.468 |
| Ani4K v2 | 31.196 | 0.91371 | 0.12818 | 2.514 | 3.274 |
| EWA LanczosSharp | 31.076 | 0.90775 | 0.14376 | 0.166 | 0.197 |
| Bilinear | 30.603 | 0.90504 | 0.15971 | **0.055** | **0.071** |
| NNEDI3 | 30.027 | 0.90275 | 0.11902 | 0.847 | 1.070 |

</details>

<details>
<summary>540p → 1080p</summary>

直接將 1080p 輸出與 1080p BD 比對。 [查看逐集結果](https://ribeye0.github.io/AniMender/?lang=zh-TW&res=540#benchmark)

| 方法 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
|---|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | **35.258** | **0.95283** | **0.08101** | 1.776 | 2.336 |
| AniMender Fast ×2 | 35.172 | 0.95223 | 0.08155 | 1.244 | 1.709 |
| AniSD i4 | 34.623 | 0.94686 | 0.09227 | 5.041 | 6.916 |
| Anime4K UL | 34.613 | 0.94488 | 0.09081 | 1.862 | 2.464 |
| ArtCNN C4F32 | 34.233 | 0.93976 | 0.09286 | 3.181 | 4.155 |
| Ani4K v2 | 33.897 | 0.94130 | 0.10836 | 5.131 | 7.050 |
| EWA LanczosSharp | 33.714 | 0.93628 | 0.12290 | 0.366 | 0.434 |
| Bilinear | 33.075 | 0.93337 | 0.13628 | **0.120** | **0.144** |
| NNEDI3 | 32.263 | 0.93062 | 0.10470 | 1.779 | 2.517 |

</details>

<details>
<summary>720p → 1440p · 代理評估</summary>

**代理評估。** 以 Lanczos3 將 1440p 輸出縮回 1080p 與 BD 比對。沒有原生 1440p 參考畫面，無法驗證超過 1080p 的細節。 [查看逐集結果](https://ribeye0.github.io/AniMender/?lang=zh-TW&res=720#benchmark)

| 方法 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
|---|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | **38.929** | **0.97071** | **0.04728** | 3.659 | 3.853 |
| AniMender Fast ×2 | 38.884 | 0.97054 | 0.04733 | 2.523 | 2.764 |
| AniSD i4 | 38.267 | 0.96646 | 0.05208 | 8.856 | 11.391 |
| Anime4K UL | 38.241 | 0.96538 | 0.05217 | 4.031 | 4.272 |
| ArtCNN C4F32 | 37.888 | 0.96260 | 0.05028 | 5.605 | 6.880 |
| Ani4K v2 | 37.805 | 0.96479 | 0.05542 | 8.851 | 10.901 |
| EWA LanczosSharp | 37.575 | 0.96164 | 0.05889 | 0.642 | 0.771 |
| Bilinear | 36.582 | 0.95954 | 0.07425 | **0.204** | **0.237** |
| NNEDI3 | 35.000 | 0.95528 | 0.05477 | 3.728 | 4.271 |

</details>

### 三部作品的 540p 畫質與 4K 播放耗時

[《夜晚的水母不會游泳》九種 720p → 1440p 升頻畫面](https://ribeye0.github.io/AniMender/?lang=zh-TW&input=720&scene=7&left=anime4k_ul&right=quality)

![九種方法的 RGB PSNR 與 GPU 渲染耗時，越靠左上越好](assets/psnr.zh-TW.png)

在 RX 9070 XT 播放 1080p → 4K 時，**Fast ×2** 的每幀 GPU 渲染耗時中位數為 **4.35 ms**，**Quality ×2** 為 **6.16 ms**。圖中的畫質分數沿用上方的 540p → 1080p 實測，因為沒有原生 4K 參考畫面。

[對照 4K 畫面與數據](https://ribeye0.github.io/AniMender/?lang=zh-TW#playback)

<details>
<summary>完整數據、LPIPS 與測試設定</summary>

| 方法 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
|---|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | **35.258** | **0.95283** | **0.08101** | 6.16 | 7.87 |
| AniMender Fast ×2 | 35.172 | 0.95223 | 0.08155 | 4.35 | 5.71 |
| AniSD i4 | 34.623 | 0.94686 | 0.09227 | 18.49 | 22.14 |
| Anime4K UL | 34.613 | 0.94488 | 0.09081 | 7.42 | 9.39 |
| ArtCNN C4F32 | 34.233 | 0.93976 | 0.09286 | 11.59 | 13.72 |
| Ani4K v2 | 33.897 | 0.94130 | 0.10836 | 18.37 | 21.34 |
| EWA LanczosSharp | 33.714 | 0.93628 | 0.12290 | 1.39 | 1.84 |
| Bilinear | 33.075 | 0.93337 | 0.13628 | **0.42** | **0.54** |
| NNEDI3 | 32.263 | 0.93062 | 0.10470 | 6.71 | 8.75 |

![九種方法的 LPIPS 與 GPU 渲染耗時，越靠左上越好](assets/lpips.zh-TW.png)

- **畫質**採用相同的 530 組雙幀樣本。以 libplacebo 將附帶周圍像素的 96×96 區塊放大兩倍，取中央 120×120 像素與 1080p BD 比對。LPIPS 使用 AlexNet。NNEDI3 在此設定下約有半像素偏移，保留原始輸出計分。
- **耗時**取自九段 1080p 影片，輪替測試順序，每段暖機後取 36 幀，合併每種方法的 324 幀計算 P50、P95。計時涵蓋 mpv 全部 GPU 渲染階段，排除解碼、啟動與顯示。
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
