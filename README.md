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

**Quality ×2** led all three tests in average PSNR, SSIM and LPIPS. **Fast ×2** trailed by just 0.06–0.08 dB in PSNR and had a lower median GPU render time on the RX 9070 XT at every resolution.

[Compare by resolution, title and episode](https://ribeye0.github.io/AniMender/?lang=en&res=540#benchmark)

Of 379 frame pairs from three episodes each of *Wandering Witch* and *Engage Kiss*, 344 passed alignment checks at all three resolutions. Each title carries equal weight. P50 and P95 cover 216 warm frames per method at each resolution. Compare methods within a resolution because the reference processing differs.

<details>
<summary>360p → 720p</summary>

We downscaled the 1080p Blu-ray reference to 720p with Lanczos3. Quality ×2 beat Anime4K UL in four of six episodes, with an overall PSNR lead of 0.356 dB. [View by episode](https://ribeye0.github.io/AniMender/?lang=en&res=360#benchmark)

| Method | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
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

We compared the output directly with the 1080p Blu-ray reference. Quality ×2 averaged 1.050 dB above ArtCNN C4F32. [View by episode](https://ribeye0.github.io/AniMender/?lang=en&res=540#benchmark)

| Method | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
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
<summary>720p → 1440p · proxy evaluation</summary>

**Proxy evaluation.** We downscaled the 1440p output to 1080p with Lanczos3 for comparison with the Blu-ray. Without a native 1440p reference, we cannot verify detail beyond 1080p. [View by episode](https://ribeye0.github.io/AniMender/?lang=en&res=720#benchmark)

| Method | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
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

### Three titles · 540p image quality and 4K playback time

The three-title test also includes *Jellyfish Can’t Swim in the Night*. [Compare its 720p → 1440p screenshots across all nine methods](https://ribeye0.github.io/AniMender/?lang=en&input=720&scene=7&left=anime4k_ul&right=quality)

![RGB PSNR versus GPU render time for nine methods. Higher and further left is better.](assets/psnr.png)

Across three titles at 540p → 1080p, **Quality ×2** scored **0.991 dB** higher in RGB PSNR than ArtCNN C4F32 and **0.637 dB** higher than Anime4K UL. At 1080p → 4K on the RX 9070 XT, its median GPU render time was **6.12 ms** per frame. Fast ×2 took **4.38 ms**.

[Compare 4K crops and results](https://ribeye0.github.io/AniMender/?lang=en#playback)

<details>
<summary>All nine methods and test settings</summary>

| Method | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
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

![LPIPS versus median GPU time. Lower is better for both metrics.](assets/lpips.png)

- **Image quality** uses 569 aligned two-frame samples from three episodes each of *Wandering Witch*, *Engage Kiss* and *Jellyfish Can’t Swim in the Night*. We tiled 96×96 patches from the 540p streams into 1920×1080 images, upscaled them 2× with libplacebo and compared each central 120×120 crop with its 1080p reference. Titles carry equal weight. LPIPS uses AlexNet. We scored NNEDI3 as rendered, including a roughly half-pixel offset in this setup.
- **Timing** uses nine 1080p clips with the method order rotated for each clip. P50 and P95 pool 36 warm frames per clip, 324 per method, across all mpv GPU render passes. This excludes decoding, startup and presentation. We have no native 4K reference, so quality scores refer only to 540p → 1080p.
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
