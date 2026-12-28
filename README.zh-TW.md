# AniMender

**AniMender 是一套用於 mpv 的動畫修復與升頻模型。** 播放 1080p 動畫時，可即時修復串流壓縮造成的輪廓斷線與髮絲模糊。每支 GLSL Shader 都內含模型權重，播放時無需安裝 Python。

**[下載 Fast ×2 · 499 KB](https://github.com/ribeye0/AniMender/releases/download/v1.0.0/AniMender-Fast-x2.glsl)** · [三款合集](https://github.com/ribeye0/AniMender/releases/download/v1.0.0/AniMender-v1.0.0-GLSL.zip) · [快速開始](#快速開始) · [模型架構](#模型架構) · [效能與畫質](#效能與畫質) · [English](README.md)

**v1.1.0 RC2 預覽** · 對照圖與九種升頻方法的測試使用候選版。上方下載與下方安裝說明適用於正式版 v1.0.0。

![《夜晚的水母不會游泳》中央瀏海特寫。左上為 Bilinear，右上為 Anime4K UL，左下為 ArtCNN C4F32，右下為 AniMender Quality ×2。](assets/bangs.png)

*《夜晚的水母不會游泳》第 4 集。* 同一幀從 1080p 升頻至 4K，將眉間的瀏海放大 2 倍，對照髮梢的尖角與斜線。

**與 v1.1.0 RC2 Quality ×2 拖曳比較** · [Bilinear](https://ribeye0.github.io/AniMender/?lang=zh-TW&view=bangs&left=bilinear) · [Anime4K UL](https://ribeye0.github.io/AniMender/?lang=zh-TW&view=bangs&left=anime4k_ul) · [ArtCNN C4F32](https://ribeye0.github.io/AniMender/?lang=zh-TW&view=bangs&left=artcnn)

## 快速開始

使用支援 `gpu-next` 的 mpv 播放 **1920×1080 SDR** 動畫。下載 Fast ×2 後，在檔案所在目錄執行以下指令，將 `video.mkv` 換成影片路徑。

```bash
mpv --vo=gpu-next --fullscreen --glsl-shaders=./AniMender-Fast-x2.glsl "video.mkv"
```

| 模型 | 輸出 | 適用情境 |
|---|---|---|
| [Fast ×2](https://github.com/ribeye0/AniMender/releases/download/v1.0.0/AniMender-Fast-x2.glsl) | 3840×2160 | 1440p 或 4K 播放的首選，GPU 負擔較低 |
| [Quality ×2](https://github.com/ribeye0/AniMender/releases/download/v1.0.0/AniMender-Quality-x2.glsl) | 3840×2160 | GPU 有餘裕時，優先保留細節 |
| [Fast ×1](https://github.com/ribeye0/AniMender/releases/download/v1.0.0/AniMender-Fast-x1.glsl) | 1920×1080 | 原尺寸修復，後續縮放交給 mpv |

**×2 啟用條件**　輸入必須為 1920×1080，寬、高都須放大至少 **1.3×**。扣除 mpv 加上的黑邊後，有效畫面至少要有 **2496×1404**。低於門檻時，手動載入的 ×2 會跳過運算，Auto 則切換至 Fast ×1。

兩款 ×2 都先輸出 4K。在 1440p 螢幕上，mpv 用 `dscale` 縮小，超過 4K 時則用 `scale` 放大。手動載入會覆蓋本次播放的 Shader 清單。

**色彩相容性**　AniMender 主要以 BT.709 SDR 動畫訓練及驗證。其他 SDR 片源也能使用，畫質尚未完整評估。模型未針對 HDR 最佳化，手動載入時請避開 HDR 影片。

<details>
<summary>Linux 安裝與自動切換</summary>

1. 將 [AniMender-v1.0.0-GLSL.zip](https://github.com/ribeye0/AniMender/releases/download/v1.0.0/AniMender-v1.0.0-GLSL.zip) 解壓到 `~/.config/mpv/shaders/`。可用 [SHA256SUMS](https://github.com/ribeye0/AniMender/releases/download/v1.0.0/SHA256SUMS) 核對下載檔。
2. 將 [mpv.conf](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.0/examples/mpv/mpv.conf) 的 `[animender-auto]` 段落附加到自己的 `mpv.conf`，把 [animender.lua](https://raw.githubusercontent.com/ribeye0/AniMender/4c0afa567b01633c24e501e4c1a0b1c9f5d8cbe9/examples/mpv/animender.lua) 放在同一目錄。
3. 執行 `mpv --profile=animender-auto "video.mkv"`。需安裝支援 Lua 的 mpv、`ffprobe` 和 `sha256sum`。

Auto 會依顯示尺寸，在 Fast ×1 和 Fast ×2 之間切換。支援色彩標記完整的本機 1080p SDR 影片（8 或 10 位元、4:2:0），包括 BT.601、BT.709、BT.2020 SDR 和 sRGB。偵測到 HDR（如 PQ、HLG 或 Dolby Vision）或已有其他 Shader 時，Auto 不會介入。

| [快捷鍵](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.0/examples/mpv/input.conf) | 功能 |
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

- **更新 Auto**　替換 [animender.lua](https://raw.githubusercontent.com/ribeye0/AniMender/4c0afa567b01633c24e501e4c1a0b1c9f5d8cbe9/examples/mpv/animender.lua) 並重開 mpv。原有的 v1.0.0 Shader 可繼續使用，升級模型時再一併替換三支 Shader。
- **還原備份**　先還原備份中的三支 Shader，再還原配套的 `animender.lua`。
- **切換全螢幕時卡頓**　加入 [mpv.conf](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.0/examples/mpv/mpv.conf) 的 `[animender-fullscreen]` 段落，試用 `--profile=animender-auto,animender-fullscreen`。退出全螢幕後，視窗可能維持較大尺寸。
- **預熱 Vulkan 快取**　Linux 使用者可下載 [prime_shaders.py](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.0/scripts/prime_shaders.py)，執行 `python3 prime_shaders.py ~/.config/mpv/shaders`。工具會短暫播放兩次全螢幕黑畫面，確認能讀回快取。預熱 ×2 仍須達到啟用門檻。

</details>

## 模型架構

![單幀推論、EdgeRepConv 卷積核融合與三款模型的輸出層](assets/pipeline.svg)

訓練資料來自逐幀對齊的串流版與高畫質片源。推論時，模型將每組 2×2 像素重排到通道維度，讓主要運算在 960×540 上完成。兩款 ×2 都學習修正雙線性插值的結果，輸出層分別採用 1×1（Fast）和 3×3（Quality）卷積。

匯出時，EdgeRepConv 的多個分支會合併為單一卷積。每幀共執行八個 GPU 運算階段。

[模型](animender/model.py) · [GLSL 匯出](animender/export.py) · [畫質評估](animender/sr_evaluate.py)

## 效能與畫質

### 九種升頻方法比較 · v1.1.0 RC2

![九種方法的 RGB PSNR 與 GPU 渲染耗時，越靠左上越好](assets/psnr.zh-TW.png)

在三部動畫的 540p → 1080p 配對測試中，**Quality ×2** 的 RGB PSNR 比 ArtCNN C4F32 高 **1.175 dB**，比 Anime4K UL 高 **0.821 dB**。在 RX 9070 XT 播放 1080p → 4K 時，Quality ×2 的每幀 GPU 渲染耗時中位數為 **8.28 ms**，介於 Anime4K UL 和 ArtCNN 之間。Fast ×2 為 **4.21 ms**。

<details>
<summary>完整數據、LPIPS 與測試設定</summary>

| 方法 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
|---|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | **34.821** | **0.94960** | **0.08428** | 8.28 | 8.62 |
| AniMender Fast ×2 | 34.558 | 0.94799 | 0.08725 | 4.21 | 4.33 |
| AniSD i4 | 34.011 | 0.94218 | 0.09844 | 18.06 | 18.74 |
| Anime4K UL | 34.000 | 0.94014 | 0.09709 | 7.14 | 7.38 |
| ArtCNN C4F32 | 33.646 | 0.93489 | 0.09952 | 11.13 | 12.68 |
| Ani4K v2 | 33.350 | 0.93660 | 0.11473 | 18.08 | 18.47 |
| EWA LanczosSharp | 33.185 | 0.93156 | 0.12954 | 1.05 | 1.37 |
| Bilinear | 32.611 | 0.92890 | 0.14245 | **0.31** | **0.42** |
| NNEDI3 | 31.841 | 0.92596 | 0.11117 | 6.34 | 6.96 |

![九種方法的 LPIPS 與 GPU 渲染耗時，越靠左上越好](assets/lpips.zh-TW.png)

- **畫質**取自《魔女之旅》《契約之吻》《夜晚的水母不會游泳》各三集，共 569 組對齊的連續雙幀樣本。540p 串流以 libplacebo 放大兩倍，在每個區塊中央取 120×120，對照 1080p 參考畫面。三部作品等權平均，LPIPS 使用 AlexNet。NNEDI3 在此設定下約有半像素偏移，保留原始輸出計分。
- **耗時**取自相同九段 1080p 影片，輪替測試順序，每段暖機後取 36 幀，合併每種方法的 324 幀計算 P50、P95。計時涵蓋 mpv 全部 GPU 渲染階段，排除解碼、啟動與顯示。沒有原生 4K 參考畫面，圖中的畫質分數只代表 540p → 1080p。
- **設定**採用 mpv 0.42.0、gpu-next、Vulkan（RADV）、`cscale=ewa_lanczos`。雙線性插值使用 `scale=bilinear`，其他方法使用 `scale=ewa_lanczossharp`。AniMender 使用 v1.1.0 RC2 的單幀 Shader，關閉時序增強。

</details>

<details>
<summary>《魔女之旅》· 雙線性插值與 Quality ×2</summary>

![《魔女之旅》第 5 集，兩種方法升頻到 4K 後的相同區域](assets/ashen.png)

*第 5 集，灰白髮絲與眼睫。兩邊都取自相同的 768×480 區域。* [比較九種方法](https://ribeye0.github.io/AniMender/?lang=zh-TW)

</details>

### v1.0.0 播放效能

每幀 GPU 渲染耗時，單位為毫秒（P50 / P95）。Fast ×1 維持 1080p，兩款 ×2 輸出 4K。

| 顯示卡 | Fast ×1 | Fast ×2 | Quality ×2 |
|---|---:|---:|---:|
| RX 9070 XT | 4.15 / 5.42 | 4.37 / 5.78 | 6.23 / 8.02 |
| RTX 5090 | 3.34 / 6.59 | 3.62 / 7.17 | 5.55 / 6.00 |

測試環境為 Linux、mpv 0.42.0、gpu-next 與 Vulkan。每組測試四輪，暖機後各取 120 幀，共 480 幀。RX 9070 XT 使用動畫片段，RTX 5090 使用雲端虛擬桌面與合成影片，兩列不宜直接比較。首次編譯 Shader 的時間另計，空快取時可能比早期版本久。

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
