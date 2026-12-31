# AniMender

**為 mpv 設計的即時動畫修復與升頻模型**。支援高度 360p 以上的 SDR 影片，不限寬高比。模型權重內嵌於 GLSL，播放時不需要 Python。

**[v1.2.0](https://github.com/ribeye0/AniMender/releases/tag/v1.2.0)** · [下載 Fast ×2 · 642 KB](https://github.com/ribeye0/AniMender/releases/download/v1.2.0/AniMender-Fast-x2.glsl) · [九種方法互動比較](https://ribeye0.github.io/AniMender/?lang=zh-TW) · [快速開始](#快速開始) · [模型架構](#模型架構) · [效能與畫質](#效能與畫質) · [English](README.md)

![《夜晚的水母不會游泳》瀏海特寫，依序為 Bilinear、Anime4K UL、ArtCNN C4F32 和 Quality ×2](assets/bangs.png)

*《夜晚的水母不會游泳》第 4 集，1080p → 4K，局部放大 2 倍。* 看眉間的髮梢與斜線，拖曳比較 Quality ×2 與 [Bilinear](https://ribeye0.github.io/AniMender/?lang=zh-TW&view=bangs&left=bilinear) · [Anime4K UL](https://ribeye0.github.io/AniMender/?lang=zh-TW&view=bangs&left=anime4k_ul) · [ArtCNN C4F32](https://ribeye0.github.io/AniMender/?lang=zh-TW&view=bangs&left=artcnn)

## 快速開始

日常播放先用 **Fast ×2**。看 360p、540p 動畫或特別在意細線閃動時，試試 **Quality ×2**。兩款都在有效畫面寬、高各放大至少 **1.3×** 時啟用。黑邊不計入放大倍率。

| 模式 | 適合的情境 |
|---|---|
| [Fast ×2](https://github.com/ribeye0/AniMender/releases/download/v1.2.0/AniMender-Fast-x2.glsl) | 沿用 v1.0.1 的 Quality ×2，留更多 GPU 時間給其他濾鏡 |
| [Quality ×2](https://github.com/ribeye0/AniMender/releases/download/v1.2.0/AniMender-Quality-x2.glsl) | 加強細節，利用近期影格抑制線條明暗跳動 |
| [Restore ×1](https://github.com/ribeye0/AniMender/releases/download/v1.2.0/AniMender-Restore-x1.glsl) | 原尺寸播放，修復結果與原圖各占一半 |

下載 Fast ×2，在檔案所在目錄執行。手動載入會取代現有 Shader 清單，請使用 SDR 影片。

```sh
mpv --vo=gpu-next --fullscreen --glsl-shaders=./AniMender-Fast-x2.glsl "video.mkv"
```

<details>
<summary>Linux 安裝與自動切換</summary>

1. 備份原設定。將 [三支 Shader 的 ZIP 檔](https://github.com/ribeye0/AniMender/releases/download/v1.2.0/AniMender-v1.2.0-GLSL.zip) 解壓縮至 `~/.config/mpv/shaders/`，把同版 [animender.lua](https://raw.githubusercontent.com/ribeye0/AniMender/v1.2.0/examples/mpv/animender.lua) 放入 `~/.config/mpv/`。
2. 將 [mpv.conf](https://raw.githubusercontent.com/ribeye0/AniMender/v1.2.0/examples/mpv/mpv.conf) 中的 `[animender-auto]` 與 `[animender-quality-x2]` 加入自己的設定。需要支援 Lua 的 mpv、`ffprobe` 和 `sha256sum`。
3. 執行 `mpv --profile=animender-auto "video.mkv"`。Auto 預設使用 Fast ×2，放大不足時使用 Restore ×1。按 **F6** 切換 Quality、**F8** 切換原尺寸修復、**F9** 暫停套用。

**升降版** · 從 v1.1.0 升級時，請同步更新三支 Shader、[animender.lua](https://raw.githubusercontent.com/ribeye0/AniMender/v1.2.0/examples/mpv/animender.lua) 和上述兩個 profile，再重啟 mpv。Quality 需要新版腳本在跳轉或換檔時重設歷史。新版腳本也接受完整的 v1.1.0 和 v1.0.1 套件。回退時請還原同一版本的整套設定與 Shader。

Auto 支援本機 8／10 位元 4:2:0 影片，包括 BT.601、BT.709、BT.2020 SDR。缺少色彩標記時預設為 SDR，偵測到 PQ、HLG 或 Dolby Vision 時會旁路。首次載入可能需要數秒編譯。

[下載校驗碼](https://github.com/ribeye0/AniMender/releases/download/v1.2.0/SHA256SUMS) · [自訂按鍵](https://raw.githubusercontent.com/ribeye0/AniMender/v1.2.0/examples/mpv/input.conf) · [Vulkan 快取預熱工具](https://raw.githubusercontent.com/ribeye0/AniMender/v1.2.0/scripts/prime_shaders.py)

</details>

## 模型架構

![兩種運算網格、卷積合併、重建頭與時序修正](assets/pipeline.svg)

**Quality ×2** 在輸入解析度上處理十個卷積區塊，再依動作與局部對比調整銳化強度。遇到切鏡會重設歷史。輸入超過 2,073,600 像素時，停用跨幀處理。

**Fast ×2 與 Restore ×1** 把每組 2×2 像素打包到通道，在長寬各減半的網格上運算六個區塊。兩款升頻模型都以雙線性插值為底，預測所需的細節修正。

[重建 GLSL](scripts/build_startup.py) · `python -m scripts.build_startup`

## 效能與畫質

**Quality ×2** 在 360p、540p 的 PSNR、SSIM 與 LPIPS 均為九種方法最佳。720p 回縮測試中，兩者 PSNR 只差 0.01 dB，Fast 的 LPIPS 略低。

表中耗時為每幀完整 GPU 渲染的 **P50 / P95**，單位為毫秒。

| 升頻 | 模式 | PSNR ↑ | LPIPS ↓ | 靜邊 ΔY ↓ | RX 9070 XT | RTX 4070 Ti |
|---|---|---:|---:|---:|---:|---:|
| 360p → 720p | Quality | 32.966 | 0.08088 | 0.1082 | 3.04 / 3.95 | 2.53 / 2.57 |
| 360p → 720p | Fast | 32.383 | 0.09169 | 0.1605 | 0.87 / 1.17 | 0.95 / 0.96 |
| 540p → 1080p | Quality | 35.601 | 0.07631 | 0.1037 | 6.12 / 7.70 | 5.42 / 5.49 |
| 540p → 1080p | Fast | 35.258 | 0.08101 | 0.1396 | 1.78 / 2.26 | 1.87 / 1.90 |
| 720p → 1440p | Quality | 38.939 | 0.04767 | 0.1157 | 10.28 / 11.83 | 9.36 / 9.47 |
| 720p → 1440p | Fast | 38.929 | 0.04728 | 0.1492 | 2.81 / 3.76 | 2.99 / 3.07 |
| 1080p → 4K | Quality | — | — | 0.1231 | 21.44 / 24.24 | 19.29 / 19.44 |
| 1080p → 4K | Fast | — | — | 0.1531 | 6.00 / 7.87 | 6.35 / 6.60 |

720p 輸出回縮後與 BD 比較。1080p → 4K 缺少原生 4K 參考，請看實際畫面。

![540p 直接對照 BD 的畫質與渲染耗時](assets/psnr.zh-TW.png)

[切換作品、解析度、GPU 及 Shader 計時](https://ribeye0.github.io/AniMender/?lang=zh-TW#benchmark)

<details>
<summary>360p → 720p · 九種方法</summary>

| 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 靜邊 ΔY ↓ | 殘差 ΔY | RX 9070 XT | RTX 4070 Ti |
|---|---:|---:|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | 32.966 | 0.93599 | 0.08088 | 0.1082 | 0.6654 | 3.04 / 3.95 | 2.53 / 2.57 |
| AniMender Fast ×2 | 32.383 | 0.93047 | 0.09169 | 0.1605 | 0.6260 | 0.87 / 1.17 | 0.95 / 0.96 |
| AniSD i4 | 31.880 | 0.92271 | 0.10347 | 0.1153 | 0.6235 | 2.46 / 3.27 | 1.59 / 1.61 |
| Anime4K UL | 32.375 | 0.92469 | 0.09349 | 0.1276 | 0.2756 | 0.94 / 1.25 | 0.52 / 0.53 |
| ArtCNN C4F32 | 31.901 | 0.91669 | 0.09981 | 0.1660 | 0.0850 | 1.47 / 2.08 | 2.51 / 2.54 |
| Ani4K v2 | 31.196 | 0.91371 | 0.12818 | 0.1175 | 0.6090 | 2.45 / 3.27 | 1.59 / 1.63 |
| EWA LanczosSharp | 31.076 | 0.90775 | 0.14376 | 0.0849 | 0.3034 | 0.14 / 0.24 | 0.12 / 0.12 |
| Bilinear | 30.603 | 0.90504 | 0.15971 | 0.0673 | 0.6506 | 0.05 / 0.07 | 0.04 / 0.04 |
| NNEDI3 | 30.027 | 0.90275 | 0.11902 | 0.0900 | 1.0358 | 0.80 / 1.06 | 0.52 / 0.52 |

</details>

<details>
<summary>540p → 1080p · 九種方法</summary>

| 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 靜邊 ΔY ↓ | 殘差 ΔY | RX 9070 XT | RTX 4070 Ti |
|---|---:|---:|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | 35.601 | 0.95542 | 0.07631 | 0.1037 | 0.5459 | 6.12 / 7.70 | 5.42 / 5.49 |
| AniMender Fast ×2 | 35.258 | 0.95283 | 0.08101 | 0.1396 | 0.5062 | 1.78 / 2.26 | 1.87 / 1.90 |
| AniSD i4 | 34.623 | 0.94686 | 0.09227 | 0.1114 | 0.5098 | 5.26 / 7.06 | 3.34 / 3.40 |
| Anime4K UL | 34.613 | 0.94488 | 0.09081 | 0.1179 | 0.2334 | 1.84 / 2.44 | 1.29 / 1.31 |
| ArtCNN C4F32 | 34.233 | 0.93976 | 0.09286 | 0.1522 | 0.0798 | 3.21 / 4.10 | 5.65 / 5.67 |
| Ani4K v2 | 33.897 | 0.94130 | 0.10836 | 0.1140 | 0.4534 | 4.95 / 7.03 | 3.34 / 3.37 |
| EWA LanczosSharp | 33.714 | 0.93628 | 0.12290 | 0.0851 | 0.2164 | 0.28 / 0.44 | 0.24 / 0.24 |
| Bilinear | 33.075 | 0.93337 | 0.13628 | 0.0696 | 0.4870 | 0.09 / 0.12 | 0.07 / 0.08 |
| NNEDI3 | 32.263 | 0.93062 | 0.10470 | 0.0885 | 0.8154 | 2.04 / 2.47 | 1.10 / 1.10 |

![LPIPS · 540p → 1080p](assets/lpips.zh-TW.png)

</details>

<details>
<summary>720p → 1440p · 九種方法</summary>

| 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 靜邊 ΔY ↓ | 殘差 ΔY | RX 9070 XT | RTX 4070 Ti |
|---|---:|---:|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | 38.939 | 0.97115 | 0.04767 | 0.1157 | 0.4799 | 10.28 / 11.83 | 9.36 / 9.47 |
| AniMender Fast ×2 | 38.929 | 0.97071 | 0.04728 | 0.1492 | 0.4548 | 2.81 / 3.76 | 2.99 / 3.07 |
| AniSD i4 | 38.267 | 0.96646 | 0.05208 | 0.1285 | 0.4896 | 8.79 / 10.68 | 6.57 / 6.81 |
| Anime4K UL | 38.241 | 0.96538 | 0.05217 | 0.1333 | 0.2209 | 3.28 / 4.25 | 2.29 / 2.35 |
| ArtCNN C4F32 | 37.888 | 0.96260 | 0.05028 | 0.1702 | 0.0854 | 5.12 / 6.86 | 10.18 / 12.76 |
| Ani4K v2 | 37.805 | 0.96479 | 0.05542 | 0.1258 | 0.3951 | 8.56 / 10.34 | 6.35 / 6.61 |
| EWA LanczosSharp | 37.575 | 0.96164 | 0.05889 | 0.0984 | 0.1840 | 0.52 / 0.67 | 0.45 / 0.48 |
| Bilinear | 36.582 | 0.95954 | 0.07425 | 0.0801 | 0.3970 | 0.15 / 0.21 | 0.12 / 0.13 |
| NNEDI3 | 35.000 | 0.95528 | 0.05477 | 0.1042 | 0.6996 | 2.90 / 3.95 | 1.91 / 1.92 |

</details>

<details>
<summary>1080p → 4K · 九種方法</summary>

| 方法 | 回縮 MAE | 靜邊 ΔY ↓ | 殘差 ΔY | RX 9070 XT | RTX 4070 Ti |
|---|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | 0.709 | 0.1231 | 0.4194 | 21.44 / 24.24 | 19.29 / 19.44 |
| AniMender Fast ×2 | 0.682 | 0.1531 | 0.3967 | 6.00 / 7.87 | 6.35 / 6.60 |
| AniSD i4 | 0.768 | 0.1436 | 0.4365 | 18.54 / 21.62 | 16.31 / 16.70 |
| Anime4K UL | 0.368 | 0.1514 | 0.2055 | 7.26 / 9.24 | 5.37 / 6.14 |
| ArtCNN C4F32 | 0.199 | 0.1995 | 0.0883 | 11.39 / 13.50 | 21.25 / 21.31 |
| Ani4K v2 | 0.668 | 0.1455 | 0.3448 | 18.57 / 21.93 | 16.06 / 16.46 |
| EWA LanczosSharp | 0.326 | 0.1221 | 0.1476 | 1.05 / 1.75 | 0.93 / 0.93 |
| Bilinear | 0.634 | 0.1019 | 0.2975 | 0.31 / 0.50 | 0.26 / 0.26 |
| NNEDI3 | 1.124 | 0.1260 | 0.5502 | 6.78 / 8.66 | 4.27 / 4.29 |

</details>

**量測方式** · 《魔女之旅》《契約之吻》《夜晚的水母不會游泳》各三集。

- 單幀畫質從 569 組中選取 530 組對齊的串流與 BD 局部樣本，關閉歷史，三部作品等權。360p 將 BD 縮至 720p，540p 直接對照，720p 將輸出縮至 1080p。縮放使用 Lanczos3。
- 連續畫面採九段原生串流，每段 16 幀。靜邊 ΔY 是近靜止邊緣的亮度變化，八段有足夠樣本。回縮 MAE 比較 2×2 輸出均值與輸入亮度，殘差 ΔY 衡量這項修正的幀間變化。兩者均可能受平滑程度影響。
- mpv 0.42.0、gpu-next、Vulkan（AMD 使用 RADV），`cscale=ewa_lanczos`，Bilinear 使用 `scale=bilinear`，其餘使用 `scale=ewa_lanczossharp`。每段暖機後計時 36 幀。1080p 每種方法、每張卡各 324 幀，其餘各 108 幀。RTX 4070 Ti 為副卡。NNEDI3 保留約半像素偏移。

![《魔女之旅》第 5 集，灰白髮絲與眼睫](assets/ashen.png)

## 授權條款

本專案採用 [MIT 授權條款](LICENSE)。動畫截圖的著作權歸各權利人所有，不適用 MIT 授權條款。
