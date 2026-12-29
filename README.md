# AniMender

**Real-time anime restoration and upscaling for mpv.** AniMender supports any SDR resolution from 360p up, regardless of aspect ratio. Each model ships as a single GLSL shader with embedded weights. Playback requires no Python runtime.

**[Download Fast ×2 · 616 KB](https://github.com/ribeye0/AniMender/releases/download/v1.1.0/AniMender-Fast-x2.glsl)** · [All three shaders](https://github.com/ribeye0/AniMender/releases/download/v1.1.0/AniMender-v1.1.0-GLSL.zip) · [Quick start](#quick-start) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [繁體中文](README.zh-TW.md)

![Close-up of the bangs in Jellyfish Can’t Swim in the Night. Top row, Bilinear and Anime4K UL. Bottom row, ArtCNN C4F32 and AniMender Quality ×2.](assets/bangs.png)

*Jellyfish Can’t Swim in the Night, episode 4.* The same frame upscaled from 1080p to 4K, shown at 2× zoom. Compare the tips and diagonal edges of the bangs.

**Compare with v1.1.0 Quality ×2** · [Bilinear](https://ribeye0.github.io/AniMender/?lang=en&view=bangs&left=bilinear) · [Anime4K UL](https://ribeye0.github.io/AniMender/?lang=en&view=bangs&left=anime4k_ul) · [ArtCNN C4F32](https://ribeye0.github.io/AniMender/?lang=en&view=bangs&left=artcnn)

## Quick start

Use mpv with `gpu-next` and an **SDR** video. Download Fast ×2 and run this from the shader directory, replacing `video.mkv` with your video path.

```bash
mpv --vo=gpu-next --fullscreen --glsl-shaders=./AniMender-Fast-x2.glsl "video.mkv"
```

| Model | Output | Use case |
|---|---|---|
| [Fast ×2](https://github.com/ribeye0/AniMender/releases/download/v1.1.0/AniMender-Fast-x2.glsl) | 2× | Recommended for 1440p and 4K playback with lower GPU cost |
| [Quality ×2](https://github.com/ribeye0/AniMender/releases/download/v1.1.0/AniMender-Quality-x2.glsl) | 2× | Prioritize fine detail when you have GPU headroom |
| [Restore ×1](https://github.com/ribeye0/AniMender/releases/download/v1.1.0/AniMender-Restore-x1.glsl) | 1× | Blend the restored image 50/50 with the source at native size |

Fast ×2 and Quality ×2 activate when **both width and height reach at least 1.3×** the source dimensions, excluding black bars added by mpv. Below that threshold, Auto uses Restore ×1.

**Color support** — AniMender was trained and evaluated primarily on BT.709 SDR anime. Other SDR sources can also work. Their image quality has not been fully evaluated. The models are not optimized for HDR. Manual loading replaces the current shader list. Skip HDR videos in this mode.

<details>
<summary>Linux installation and automatic switching</summary>

1. Extract [AniMender-v1.1.0-GLSL.zip](https://github.com/ribeye0/AniMender/releases/download/v1.1.0/AniMender-v1.1.0-GLSL.zip) into `~/.config/mpv/shaders/`. Verify downloads against [SHA256SUMS](https://github.com/ribeye0/AniMender/releases/download/v1.1.0/SHA256SUMS).
2. Append the `[animender-auto]` section from [mpv.conf](https://raw.githubusercontent.com/ribeye0/AniMender/v1.1.0/examples/mpv/mpv.conf) to your config and save [animender.lua](https://raw.githubusercontent.com/ribeye0/AniMender/v1.1.0/examples/mpv/animender.lua) beside `mpv.conf`.
3. Run `mpv --profile=animender-auto "video.mkv"`. Auto requires Lua-enabled mpv, `ffprobe` and `sha256sum`.

Auto switches between Restore ×1 and Fast ×2 based on display size. It supports local SDR files at least 360 pixels tall (8- or 10-bit 4:2:0), including BT.601, BT.709, BT.2020 SDR and sRGB. Auto assumes SDR when color tags are missing or incomplete. It skips detected HDR content (including PQ, HLG and Dolby Vision) and leaves existing shader lists alone.

| [Key bindings](https://raw.githubusercontent.com/ribeye0/AniMender/v1.1.0/examples/mpv/input.conf) | Action |
|---|---|
| F6 | Toggle Quality ×2 |
| F8 | Toggle between Restore ×1 and automatic selection |
| F9 | Toggle bypass |

The profiles preserve your scaling settings. A typical setup uses `scale=ewa_lanczossharp`, `cscale=ewa_lanczossharp` and `dscale=mitchell`.

</details>

<details>
<summary>Upgrades, rollback and startup</summary>

Close mpv and back up your files. For manual loading, replace only the shader you use. Auto checks all three shaders and disables itself if files are missing, modified or from different builds.

- **Update Auto** — Replace [animender.lua](https://raw.githubusercontent.com/ribeye0/AniMender/v1.1.0/examples/mpv/animender.lua) and the complete shader bundle, then restart mpv. The new script also accepts the complete v1.0.1 bundle. The old script cannot load the new bundle.
- **Fast ×1 is now Restore ×1.** Update the profiles in `mpv.conf` to keep using `animender-fast-x1`, or use `animender-restore-x1`. For custom shader paths, change `AniMender-Fast-x1.glsl` to `AniMender-Restore-x1.glsl`.
- **Roll back** — Restore all three shaders from your backup, then restore the matching `animender.lua`.
- **Fullscreen stutter** — Add the `[animender-fullscreen]` section from [mpv.conf](https://raw.githubusercontent.com/ribeye0/AniMender/v1.1.0/examples/mpv/mpv.conf) and try `--profile=animender-auto,animender-fullscreen`. The window may stay large after exiting fullscreen.
- **Vulkan cache** — On Linux, download [prime_shaders.py](https://raw.githubusercontent.com/ribeye0/AniMender/v1.1.0/scripts/prime_shaders.py) and run `python3 prime_shaders.py ~/.config/mpv/shaders`. Two brief fullscreen black clips warm the cache and verify reuse. The ×2 size threshold still applies.

</details>

## Architecture

![Single-frame inference, EdgeRepConv kernel fusion and the three output heads](assets/pipeline.svg)

**Quality ×2** uses N32-303 as of v1.1.0. Six blocks process 32 channels at the input resolution. A 3×3 convolution predicts four RGB corrections per input pixel. Each GPU thread reads the features once and writes a 2×2 output block.

**Restore ×1 and Fast ×2** keep their existing weights and pack 2×2 pixel groups into channels to halve both spatial dimensions. Restore ×1 clips the corrected RGB values before blending. Fast ×2 unrolls channel loops without changing the weights. Both ×2 models add corrections to a bilinear upscale. The exporter folds each EdgeRepConv block into one convolution. All three models use eight GPU passes per frame.

[Model](animender/model.py) · [GLSL export](animender/export.py) · [Quality evaluation](animender/sr_evaluate.py) · [Rebuild the shaders](scripts/build_startup.py)

## Benchmarks

**Restore ×1** raised 1080p PSNR from 40.63 to 41.23 dB in a separate 24-episode restoration test. Median GPU render time at native 1080p was 3.72 ms on the RX 9070 XT.

### Nine upscalers by resolution · v1.1.0

**Quality ×2** ranked first in mean PSNR and SSIM at all three input sizes. It gained **0.336, 0.200 and 0.161 dB** over v1.0.1 at 360p, 540p and 720p respectively. **Fast ×2** had slightly lower LPIPS in the 720p proxy test.

[Compare by resolution, title and episode](https://ribeye0.github.io/AniMender/?lang=en&res=540#benchmark)

We sampled three episodes each of *Wandering Witch*, *Engage Kiss* and *Jellyfish Can’t Swim in the Night*. Of 569 frame pairs, 530 passed alignment checks at every resolution. All methods used these same pairs. Each title carries equal weight. P50 and P95 cover 324 warm frames per method and resolution on the RX 9070 XT. We retimed Fast ×2 after the final optimization. For the other eight methods we kept the previous measurements on the same GPU, clips and timestamps. Compare methods within a resolution because the reference processing differs.

<details>
<summary>360p → 720p</summary>

We downscaled the 1080p Blu-ray to 720p with Lanczos3. [View by episode](https://ribeye0.github.io/AniMender/?lang=en&res=360#benchmark)

| Method | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
|---|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | **32.719** | **0.93351** | **0.08826** | 1.717 | 2.269 |
| Anime4K UL | 32.375 | 0.92469 | 0.09349 | 1.021 | 1.259 |
| AniMender Fast ×2 | 32.302 | 0.92957 | 0.09239 | 0.848 | 0.905 |
| ArtCNN C4F32 | 31.901 | 0.91669 | 0.09981 | 1.876 | 2.466 |
| AniSD i4 | 31.880 | 0.92271 | 0.10347 | 2.516 | 3.281 |
| Ani4K v2 | 31.196 | 0.91371 | 0.12818 | 3.223 | 3.273 |
| EWA LanczosSharp | 31.076 | 0.90775 | 0.14376 | 0.186 | 0.252 |
| Bilinear | 30.603 | 0.90504 | 0.15971 | **0.067** | **0.070** |
| NNEDI3 | 30.027 | 0.90275 | 0.11902 | 0.904 | 1.064 |

</details>

<details>
<summary>540p → 1080p</summary>

We compared the 1080p output directly with the 1080p Blu-ray. [View by episode](https://ribeye0.github.io/AniMender/?lang=en&res=540#benchmark)

| Method | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
|---|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | **35.458** | **0.95415** | **0.08032** | 3.620 | 4.758 |
| AniMender Fast ×2 | 35.172 | 0.95223 | 0.08155 | 1.593 | 1.643 |
| AniSD i4 | 34.623 | 0.94686 | 0.09227 | 5.076 | 6.633 |
| Anime4K UL | 34.613 | 0.94488 | 0.09081 | 1.891 | 2.458 |
| ArtCNN C4F32 | 34.233 | 0.93976 | 0.09286 | 3.514 | 4.655 |
| Ani4K v2 | 33.897 | 0.94130 | 0.10836 | 5.171 | 6.631 |
| EWA LanczosSharp | 33.714 | 0.93628 | 0.12290 | 0.365 | 0.432 |
| Bilinear | 33.075 | 0.93337 | 0.13628 | **0.119** | **0.143** |
| NNEDI3 | 32.263 | 0.93062 | 0.10470 | 1.884 | 2.438 |

</details>

<details>
<summary>720p → 1440p · proxy evaluation</summary>

**Proxy evaluation.** We downscaled the 1440p output to 1080p with Lanczos3 for comparison with the Blu-ray. Without a native 1440p reference, we cannot verify detail beyond 1080p. [View by episode](https://ribeye0.github.io/AniMender/?lang=en&res=720#benchmark)

| Method | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
|---|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | **39.090** | **0.97107** | 0.04755 | 6.370 | 8.104 |
| AniMender Fast ×2 | 38.884 | 0.97054 | **0.04733** | 2.092 | 2.717 |
| AniSD i4 | 38.267 | 0.96646 | 0.05208 | 8.786 | 10.766 |
| Anime4K UL | 38.241 | 0.96538 | 0.05217 | 3.338 | 4.244 |
| ArtCNN C4F32 | 37.888 | 0.96260 | 0.05028 | 5.730 | 7.874 |
| Ani4K v2 | 37.805 | 0.96479 | 0.05542 | 8.822 | 11.393 |
| EWA LanczosSharp | 37.575 | 0.96164 | 0.05889 | 0.639 | 0.717 |
| Bilinear | 36.582 | 0.95954 | 0.07425 | **0.191** | **0.235** |
| NNEDI3 | 35.000 | 0.95528 | 0.05477 | 3.371 | 4.403 |

</details>

### Three titles · 540p image quality and 4K playback time

[Compare Jellyfish 720p → 1440p screenshots across all nine methods](https://ribeye0.github.io/AniMender/?lang=en&input=720&scene=7&left=anime4k_ul&right=quality)

![RGB PSNR versus GPU render time for nine methods. Higher and further left is better.](assets/psnr.png)

At 1080p → 4K on the RX 9070 XT, median GPU render time was **4.29 ms for Fast ×2** and **12.99 ms for Quality ×2**. The charts use 540p → 1080p quality scores because these clips have no native 4K reference.

[Compare 4K crops and results](https://ribeye0.github.io/AniMender/?lang=en#playback)

<details>
<summary>All nine methods and test settings</summary>

| Method | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
|---|---:|---:|---:|---:|---:|
| AniMender Quality ×2 | **35.458** | **0.95415** | **0.08032** | 12.99 | 15.26 |
| AniMender Fast ×2 | 35.172 | 0.95223 | 0.08155 | 4.29 | 5.67 |
| AniSD i4 | 34.623 | 0.94686 | 0.09227 | 18.99 | 21.93 |
| Anime4K UL | 34.613 | 0.94488 | 0.09081 | 7.47 | 9.38 |
| ArtCNN C4F32 | 34.233 | 0.93976 | 0.09286 | 12.01 | 14.56 |
| Ani4K v2 | 33.897 | 0.94130 | 0.10836 | 19.17 | 21.82 |
| EWA LanczosSharp | 33.714 | 0.93628 | 0.12290 | 1.38 | 1.99 |
| Bilinear | 33.075 | 0.93337 | 0.13628 | **0.41** | **0.55** |
| NNEDI3 | 32.263 | 0.93062 | 0.10470 | 6.80 | 8.65 |

![LPIPS versus median GPU time. Lower is better for both metrics.](assets/lpips.png)

- **Image quality** uses the same 530 frame pairs. We upscaled 96×96 patches with surrounding pixels using libplacebo and compared each central 120×120 crop with the 1080p Blu-ray. LPIPS uses AlexNet. We scored NNEDI3 as rendered, including a roughly half-pixel offset in this setup.
- **Timing** uses nine 1080p clips with matching timestamps across methods. P50 and P95 pool 36 warm frames per clip, 324 per method, across all mpv GPU render passes. This excludes decoding, startup and presentation.
- **Settings** use mpv 0.42.0, gpu-next, Vulkan (RADV) and `cscale=ewa_lanczos`. Bilinear uses `scale=bilinear`. All other methods use `scale=ewa_lanczossharp`. Both AniMender shaders come from [v1.1.0](https://github.com/ribeye0/AniMender/releases/tag/v1.1.0).

</details>

<details>
<summary>Wandering Witch · Bilinear and Quality ×2</summary>

![Wandering Witch episode 5, matching crops from two 4K renders](assets/ashen.png)

*Episode 5, ashen hair and eyelashes. Both sides show the same 768×480 region.* [Compare all nine methods](https://ribeye0.github.io/AniMender/?lang=en)

</details>

## License

AniMender is licensed under the [MIT License](LICENSE). Anime screenshots belong to their respective copyright holders and are excluded from the MIT License.
