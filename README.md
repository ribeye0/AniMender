# AniMender

**Real-time anime restoration and upscaling for mpv.** AniMender supports any SDR resolution from 360p up, regardless of aspect ratio. Each model ships as a single GLSL shader with embedded weights. Playback requires no Python runtime.

**[Download Fast ×2 · 499 KB](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-Fast-x2.glsl)** · [All three shaders](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-v1.0.1-GLSL.zip) · [Quick start](#quick-start) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [繁體中文](README.zh-TW.md)

![Close-up of the bangs in Jellyfish Can’t Swim in the Night. Top row, Bilinear and Anime4K UL. Bottom row, ArtCNN C4F32 and AniMender Quality ×2.](assets/bangs.png)

*Jellyfish Can’t Swim in the Night, episode 4.* The same frame upscaled from 1080p to 4K, shown at 2× zoom. Compare the tips and diagonal edges of the bangs.

**Compare with v1.0.1 Quality ×2** · [Bilinear](https://ribeye0.github.io/AniMender/?lang=en&view=bangs&left=bilinear) · [Anime4K UL](https://ribeye0.github.io/AniMender/?lang=en&view=bangs&left=anime4k_ul) · [ArtCNN C4F32](https://ribeye0.github.io/AniMender/?lang=en&view=bangs&left=artcnn)

## Quick start

Use mpv with `gpu-next` and an **SDR** video. Download Fast ×2 and run this from the shader directory, replacing `video.mkv` with your video path.

```bash
mpv --vo=gpu-next --fullscreen --glsl-shaders=./AniMender-Fast-x2.glsl "video.mkv"
```

| Model | Output | Use case |
|---|---|---|
| [Fast ×2](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-Fast-x2.glsl) | 2× | Recommended for 1440p and 4K playback with lower GPU cost |
| [Quality ×2](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-Quality-x2.glsl) | 2× | Prioritize fine detail when you have GPU headroom |
| [Fast ×1](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-Fast-x1.glsl) | 1× | Restore at native size and leave scaling to mpv |

Fast ×2 and Quality ×2 activate when **both width and height reach at least 1.3×** the source dimensions, excluding black bars added by mpv. Below that threshold, Auto uses Fast ×1.

**Color support** — AniMender was trained and evaluated primarily on BT.709 SDR anime. Other SDR sources can also work. Their image quality has not been fully evaluated. The models are not optimized for HDR. Manual loading replaces the current shader list. Skip HDR videos in this mode.

<details>
<summary>Linux installation and automatic switching</summary>

1. Extract [AniMender-v1.0.1-GLSL.zip](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-v1.0.1-GLSL.zip) into `~/.config/mpv/shaders/`. Verify downloads against [SHA256SUMS](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/SHA256SUMS).
2. Append the `[animender-auto]` section from [mpv.conf](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/examples/mpv/mpv.conf) to your config and save [animender.lua](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/examples/mpv/animender.lua) beside `mpv.conf`.
3. Run `mpv --profile=animender-auto "video.mkv"`. Auto requires Lua-enabled mpv, `ffprobe` and `sha256sum`.

Auto switches between Fast ×1 and Fast ×2 based on display size. It supports local SDR files at least 360 pixels tall (8- or 10-bit 4:2:0), including BT.601, BT.709, BT.2020 SDR and sRGB. Auto assumes SDR when color tags are missing or incomplete. It skips detected HDR content (including PQ, HLG and Dolby Vision) and leaves existing shader lists alone.

| [Key bindings](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/examples/mpv/input.conf) | Action |
|---|---|
| F6 | Toggle Quality ×2 |
| F8 | Toggle between Fast ×1 and automatic selection |
| F9 | Toggle bypass |

The profiles preserve your scaling settings. A typical setup uses `scale=ewa_lanczossharp`, `cscale=ewa_lanczossharp` and `dscale=mitchell`.

</details>

<details>
<summary>Upgrades, rollback and startup</summary>

Close mpv and back up your files. For manual loading, replace only the shader you use. Auto checks all three shaders and disables itself if files are missing, modified or from different builds.

- **Update Auto** — Replace [animender.lua](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/examples/mpv/animender.lua) and the complete shader bundle, then restart mpv. Older shader bundles keep their original size limits.
- **Roll back** — Restore all three shaders from your backup, then restore the matching `animender.lua`.
- **Fullscreen stutter** — Add the `[animender-fullscreen]` section from [mpv.conf](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/examples/mpv/mpv.conf) and try `--profile=animender-auto,animender-fullscreen`. The window may stay large after exiting fullscreen.
- **Vulkan cache** — On Linux, download [prime_shaders.py](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/scripts/prime_shaders.py) and run `python3 prime_shaders.py ~/.config/mpv/shaders`. Two brief fullscreen black clips warm the cache and verify reuse. The ×2 size threshold still applies.

</details>

## Architecture

![Single-frame inference, EdgeRepConv kernel fusion and the three output heads](assets/pipeline.svg)

Training uses aligned frames from streaming and higher-quality releases. At inference, each model moves 2×2 pixel groups into the channel dimension, halving each spatial dimension (960×540 for 1080p input, before padding). Both ×2 models predict corrections to a bilinear upscale. Fast uses a 1×1 output convolution and Quality uses 3×3.

The exporter folds each EdgeRepConv block into one convolution. Inference takes eight GPU compute passes per frame.

[Model](animender/model.py) · [GLSL export](animender/export.py) · [Quality evaluation](animender/sr_evaluate.py)

## Benchmarks

### Nine upscalers by resolution · v1.0.1

**Quality ×2** led the nine methods in average PSNR, SSIM and LPIPS at all three resolutions. **Fast ×2** trailed by 0.045–0.087 dB in PSNR and had a lower median GPU render time at every resolution.

[Compare by resolution, title and episode](https://ribeye0.github.io/AniMender/?lang=en&res=540#benchmark)

We sampled three episodes each of *Wandering Witch*, *Engage Kiss* and *Jellyfish Can’t Swim in the Night*. Of 569 frame pairs, 530 passed alignment checks at every resolution. All methods used these same pairs. Each title carries equal weight. P50 and P95 cover 324 warm frames per method and resolution on the RX 9070 XT. Compare methods within a resolution because the reference processing differs.

<details>
<summary>360p → 720p</summary>

We downscaled the 1080p Blu-ray to 720p with Lanczos3. [View by episode](https://ribeye0.github.io/AniMender/?lang=en&res=360#benchmark)

| Method | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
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

We compared the 1080p output directly with the 1080p Blu-ray. [View by episode](https://ribeye0.github.io/AniMender/?lang=en&res=540#benchmark)

| Method | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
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
<summary>720p → 1440p · proxy evaluation</summary>

**Proxy evaluation.** We downscaled the 1440p output to 1080p with Lanczos3 for comparison with the Blu-ray. Without a native 1440p reference, we cannot verify detail beyond 1080p. [View by episode](https://ribeye0.github.io/AniMender/?lang=en&res=720#benchmark)

| Method | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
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

### Three titles · 540p image quality and 4K playback time

[Compare Jellyfish 720p → 1440p screenshots across all nine methods](https://ribeye0.github.io/AniMender/?lang=en&input=720&scene=7&left=anime4k_ul&right=quality)

![RGB PSNR versus GPU render time for nine methods. Higher and further left is better.](assets/psnr.png)

At 1080p → 4K on the RX 9070 XT, median GPU time per frame was **4.35 ms** for **Fast ×2** and **6.16 ms** for **Quality ×2**. The charts use the 540p → 1080p quality scores above because these scenes have no native 4K reference.

[Compare 4K crops and results](https://ribeye0.github.io/AniMender/?lang=en#playback)

<details>
<summary>All nine methods and test settings</summary>

| Method | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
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

![LPIPS versus median GPU time. Lower is better for both metrics.](assets/lpips.png)

- **Image quality** uses the same 530 frame pairs. We upscaled 96×96 patches with surrounding pixels using libplacebo and compared each central 120×120 crop with the 1080p Blu-ray. LPIPS uses AlexNet. We scored NNEDI3 as rendered, including a roughly half-pixel offset in this setup.
- **Timing** uses nine 1080p clips with the method order rotated for each clip. P50 and P95 pool 36 warm frames per clip, 324 per method, across all mpv GPU render passes. This excludes decoding, startup and presentation.
- **Settings** use mpv 0.42.0, gpu-next, Vulkan (RADV) and `cscale=ewa_lanczos`. Bilinear uses `scale=bilinear`. All other methods use `scale=ewa_lanczossharp`. Both AniMender shaders come from the [v1.0.1 release](https://github.com/ribeye0/AniMender/releases/tag/v1.0.1).

</details>

<details>
<summary>Wandering Witch · Bilinear and Quality ×2</summary>

![Wandering Witch episode 5, matching crops from two 4K renders](assets/ashen.png)

*Episode 5, ashen hair and eyelashes. Both sides show the same 768×480 region.* [Compare all nine methods](https://ribeye0.github.io/AniMender/?lang=en)

</details>

<details>
<summary>v1.0.0 playback · RX 9070 XT and RTX 5090</summary>

GPU rendering time per frame in milliseconds (P50 / P95). Fast ×1 stays at 1080p. Both ×2 models output 4K.

| GPU | Fast ×1 | Fast ×2 | Quality ×2 |
|---|---:|---:|---:|
| RX 9070 XT | 4.15 / 5.42 | 4.37 / 5.78 | 6.23 / 8.02 |
| RTX 5090 | 3.34 / 6.59 | 3.62 / 7.17 | 5.55 / 6.00 |

Each cell covers 480 frames across four runs after warm-up on Linux with mpv 0.42.0, gpu-next and Vulkan. The RX 9070 XT ran anime footage. The RTX 5090 ran synthetic video on a cloud virtual display. The rows aren’t directly comparable. Timings exclude startup, which can take longer than the earlier build with an empty shader cache.

</details>

<details>
<summary>Validation and sustained Fast ×1 playback on a development build</summary>

**540p → 1080p quality** — 2,825 aligned frame pairs from 24 episodes, weighted equally across two titles.

| Method | RGB PSNR ↑ | SSIM ↑ |
|---|---:|---:|
| Bilinear | 33.016 dB | 0.946714 |
| Bicubic | 33.870 dB | 0.949372 |
| Fast ×2 | 35.369 dB | 0.964106 |
| Quality ×2 | **35.486 dB** | **0.964755** |

In a separate 1080p restoration test, Fast ×1 improved mean PSNR in all 25 held-out episodes. The average gain across both titles was **0.468 dB**.

| 1080p input at 23.976 fps | GPU time per frame (P50) | Worst run P95 |
|---|---:|---:|
| Fast ×1 → 1080p | 16.47 ms | 18.31 ms |
| mpv EWA Lanczos → 4K | 1.40 ms | 1.41 ms |
| Fast ×1 + EWA Lanczos → 4K | 17.17 ms | 19.05 ms |

RX 9070 XT, mpv 0.42.0, Vulkan, software decoding, `--no-config --scale=ewa_lanczos`. Each row covers three five-minute runs after at least 30 seconds of warm-up. No frames dropped during measurement. Two 4K Fast ×1 runs each dropped one frame during warm-up. The sustained test used [build aad9a21](https://github.com/ribeye0/AniMender/tree/aad9a21abeacb57e93408efbe384ac5c39c8fd47) and covers Fast ×1 only.

</details>

## License

AniMender is licensed under the [MIT License](LICENSE). Anime screenshots belong to their respective copyright holders and are excluded from the MIT License.
