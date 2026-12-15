# AniMender

**在 mpv 載入一支 Shader，就能在 1440p 或 4K 螢幕上升頻播放 1080p 動畫。** 我用同一部動畫的串流版和高畫質版本配對訓練，讓模型修復壓縮造成的輪廓斷線與髮絲模糊。Fast ×2 連同權重只有 257 KB，播放時直接在 GPU 上執行。

[下載 Shader](https://github.com/ribeye0/AniMender/releases) · [互動式 4K 畫質比較](https://ribeye0.github.io/AniMender/?lang=zh-TW) · [模型架構](#模型架構) · [快速開始](#快速開始) · [實測數據](#實測數據) · [English](README.md)

<table>
  <thead>
    <tr>
      <th align="center" width="50%">Bilinear ×2</th>
      <th align="center" width="50%">Quality ×2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" width="50%"><img src="assets/fringe-4k-bilinear.png" alt="《契約之吻》第 5 集，瀏海與眉毛 · Bilinear" width="100%" /></td>
      <td align="center" width="50%"><img src="assets/fringe-4k-quality.png" alt="《契約之吻》第 5 集，瀏海與眉毛 · Quality" width="100%" /></td>
    </tr>
  </tbody>
</table>

*《契約之吻》第 5 集。* 可以留意瀏海和眉毛交疊的地方。兩張圖取自同一個 1080p 影格，放大到 4K 後再裁切。

<details>
<summary>另外兩組畫面與 mpv 縮放設定</summary>

<table>
  <thead>
    <tr>
      <th align="center" width="50%">Bilinear ×2</th>
      <th align="center" width="50%">Quality ×2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" width="50%"><img src="assets/witch-4k-bilinear.png" alt="《魔女之旅》第 5 集，灰白髮絲 · Bilinear" width="100%" /></td>
      <td align="center" width="50%"><img src="assets/witch-4k-quality.png" alt="《魔女之旅》第 5 集，灰白髮絲 · Quality" width="100%" /></td>
    </tr>
    <tr>
      <td align="center" width="50%"><img src="assets/flare-4k-bilinear.png" alt="《契約之吻》第 12 集，光束 · Bilinear" width="100%" /></td>
      <td align="center" width="50%"><img src="assets/flare-4k-quality.png" alt="《契約之吻》第 12 集，光束 · Quality" width="100%" /></td>
    </tr>
  </tbody>
</table>

依序是《魔女之旅》第 5 集和《契約之吻》第 12 集。可以比較灰白髮絲，以及光束旁的眼睛輪廓。

每組都從 4K 畫面的相同位置裁出 1536×864。左側用 mpv 的雙線性插值（`scale=bilinear`）放大，右側由 Quality ×2 直接輸出 4K。兩側都用 `cscale=ewa_lanczos` 重建色度。

</details>

## 模型架構

![AniMender 的殘差網路、邊緣卷積核融合與三款模型的輸出層](assets/pipeline.svg)

*圖 1　(a) 單幀推論流程。(b) 每個區塊將訓練出的卷積核、恆等映射與三個帶有可學習權重的邊緣濾波器合併。(c) 三款模型的輸出層，k × k 為卷積核大小，C 為通道數，r 為像素重排倍率。*

訓練前，我先把串流版和高畫質版本的同一個鏡頭逐幀對齊。模型把每組 2×2 像素重排到不同通道，保留所有輸入像素，讓大部分運算在 960×540 上完成。兩款 ×2 都以雙線性插值為底圖，學習哪些地方需要修正。Fast ×2 最後一層用 1×1 卷積，Quality ×2 則用 3×3。

匯出時，我把每個訓練區塊的多條卷積分支合併成一層，再把權重寫進 GLSL。播放時每幀只需八個 GPU 運算階段，無需安裝 Python。

[模型程式碼](animender/model.py) · [GLSL 匯出](animender/export.py) · [升頻畫質評估](animender/sr_evaluate.py)

## 快速開始

使用 1440p 或 4K 螢幕的話，先從 [Releases](https://github.com/ribeye0/AniMender/releases) 下載 **AniMender-Fast-x2.glsl**。在 Shader 所在目錄執行以下指令，將 `video.mkv` 換成影片路徑。

```bash
mpv --vo=gpu-next --fullscreen --glsl-shaders=./AniMender-Fast-x2.glsl "video.mkv"
```

| Shader | 怎麼選 |
|---|---|
| [Fast ×2](GLSL/AniMender-Fast-x2.glsl) | 在 1440p 或 4K 螢幕上建議先試這款，模型較輕量。 |
| [Quality ×2](GLSL/AniMender-Quality-x2.glsl) | 想試上方截圖的效果就選這款。模型較大，配對驗證的 PSNR 比 Fast ×2 高 0.117 dB。 |
| [Fast ×1](GLSL/AniMender-Fast-x1.glsl) | 在 1080p 原尺寸修復，放大交給你慣用的 mpv 縮放器。適合視窗播放。 |

**什麼時候會啟用 ×2？** 兩款升頻模型都需要 1920×1080 片源，且寬、高各放大至少 **1.3×**。扣除 mpv 加上的黑邊後，有效畫面至少要有 **2496×1404**。

即使使用 1440p 螢幕，模型也會先算出 3840×2160，再由 mpv 依你的 `dscale` 設定縮小。4K 可直接顯示模型輸出，超過 4K 則由 mpv 依 `scale` 設定繼續放大。

請使用 **BT.709 SDR** 影片。手動載入會取代本次播放的 Shader 清單，不會檢查 HDR。低於門檻時，手動載入的 ×2 會跳過運算，由 mpv 處理縮放。

<details>
<summary>安裝三款 Shader、儲存設定或自動切換</summary>

將 `AniMender-v1.0.0-GLSL.zip` 解壓到 mpv 設定目錄下的 `shaders/`，Linux 通常是 `~/.config/mpv/shaders/`。把 [mpv.conf 範例](examples/mpv/mpv.conf)中需要的段落附加到自己的設定檔末尾，日後就能用 `mpv --profile=animender-fast-x2 --fullscreen "video.mkv"` 播放。

在 Linux 播放本機影片時，可將 [animender.lua](examples/mpv/animender.lua) 放在 **mpv.conf 旁邊**，加入 `[animender-auto]` 段落，再以 `--profile=animender-auto` 啟用。需要支援 Lua 的 mpv、ffprobe 和 sha256sum。符合條件的影片放大到 1.3× 時，預設啟用 Fast ×2。低於門檻會切回 Fast ×1，再放大時會恢復原先選擇的 ×2 模型。若已載入其他 Shader，腳本會保留原清單。升級時請一起更新 Lua 腳本和 Shader，以通過檔案校驗。

[快捷鍵](examples/mpv/input.conf) · F6 切換 Quality ×2 · F7 確認無標記的影片為已知的 BT.709 SDR · F8 切換 Fast ×1 · F9 暫停或恢復處理。

我平常用 `scale=ewa_lanczossharp` 放大、`cscale=ewa_lanczossharp` 重建色度、`dscale=mitchell` 縮小。範例不會改動這些設定。

</details>

## 實測數據

### 升頻畫質

上方截圖沒有原生 4K 參考片源，所以我用 **540p → 1080p** 的配對資料，量測升頻結果與高畫質版本的差距。驗證集涵蓋兩部作品共 24 集、2,825 組連續雙幀，兩部作品各占一半權重。

| 方法 | RGB PSNR ↑ | SSIM ↑ |
|---|---:|---:|
| Bilinear | 33.016 dB | 0.946714 |
| Bicubic | 33.870 dB | 0.949372 |
| Fast ×2 | 35.369 dB | 0.964106 |
| Quality ×2 | **35.486 dB** | **0.964755** |

另外，我用兩部未參與訓練的作品測試 Fast ×1 的 1080p 原尺寸修復效果。**25 集的平均 PSNR 都有提升**，兩部作品平均增加 **0.468 dB**。

### Fast ×1 播放效能

| 1080p 輸入，23.976 fps | 每幀 GPU 耗時（P50） | 最高單輪 P95 |
|---|---:|---:|
| Fast ×1 → 1080p | 16.47 ms | 18.31 ms |
| mpv EWA Lanczos → 4K | 1.40 ms | 1.41 ms |
| Fast ×1 ＋ EWA Lanczos → 4K | 17.17 ms | 19.05 ms |

RX 9070 XT · Linux · mpv 0.42.0 · gpu-next / Vulkan · 軟體解碼。每組各跑三輪，每輪暖機至少 30 秒再量測 5 分鐘。表中取三輪 P50 的中位數和最高的 P95。正式量測期間皆未掉幀，Fast ×1 搭配 4K 縮放有兩輪在暖機時各掉了 1 幀。

測速時使用 `--no-config --scale=ewa_lanczos`，排除個人設定的影響。兩款 ×2 的長時間播放效能仍待驗證。

## 授權條款

AniMender 採用 [MIT 授權條款](LICENSE)。

動畫截圖的著作權歸各自的權利人所有，不適用 MIT 授權條款。
