# AniMender

**Real-time anime restoration and upscaling for mpv.** Play SDR video at any aspect ratio from 360p up. Each GLSL shader contains its own weights. Playback requires no Python runtime.

**[v1.2.0](https://github.com/ribeye0/AniMender/releases/tag/v1.2.0)** · [Download Fast ×2 · 642 KB](https://github.com/ribeye0/AniMender/releases/download/v1.2.0/AniMender-Fast-x2.glsl) · [Compare nine methods](https://ribeye0.github.io/AniMender/?lang=en) · [Quick start](#quick-start) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [繁體中文](README.zh-TW.md)

![Bangs in Jellyfish Can’t Swim in the Night with Bilinear, Anime4K UL, ArtCNN C4F32 and AniMender Quality ×2](assets/bangs.png)

*Jellyfish Can’t Swim in the Night, episode 4, 1080p → 4K at 2× zoom.* Inspect the tapered ends of the bangs. Compare Quality ×2 with [Bilinear](https://ribeye0.github.io/AniMender/?lang=en&view=bangs&left=bilinear) · [Anime4K UL](https://ribeye0.github.io/AniMender/?lang=en&view=bangs&left=anime4k_ul) · [ArtCNN C4F32](https://ribeye0.github.io/AniMender/?lang=en&view=bangs&left=artcnn)

## Quick start

Start with **Fast ×2** for everyday playback. Try **Quality ×2** for 360p or 540p streams and scenes with flickering linework. Both activate when the displayed image reaches **1.3×** the source in both width and height, excluding letterboxing.

| Mode | When to use it |
|---|---|
| [Fast ×2](https://github.com/ribeye0/AniMender/releases/download/v1.2.0/AniMender-Fast-x2.glsl) | The original v1.0.1 Quality ×2, with GPU headroom for other filters |
| [Quality ×2](https://github.com/ribeye0/AniMender/releases/download/v1.2.0/AniMender-Quality-x2.glsl) | Recover detail and use recent frames to stabilize linework |
| [Restore ×1](https://github.com/ribeye0/AniMender/releases/download/v1.2.0/AniMender-Restore-x1.glsl) | At native size, blend equal parts of the source and restoration |

Download Fast ×2 and run mpv from the shader directory. Manual loading replaces the current shader list. Use an SDR video.

```sh
mpv --vo=gpu-next --fullscreen --glsl-shaders=./AniMender-Fast-x2.glsl "video.mkv"
```

<details>
<summary>Linux installation and automatic switching</summary>

1. Back up your settings. Extract [all three shaders](https://github.com/ribeye0/AniMender/releases/download/v1.2.0/AniMender-v1.2.0-GLSL.zip) to `~/.config/mpv/shaders/` and the matching [animender.lua](https://raw.githubusercontent.com/ribeye0/AniMender/v1.2.0/examples/mpv/animender.lua) to `~/.config/mpv/`.
2. Append `[animender-auto]` and `[animender-quality-x2]` from [mpv.conf](https://raw.githubusercontent.com/ribeye0/AniMender/v1.2.0/examples/mpv/mpv.conf) to your config. Auto needs mpv with Lua, `ffprobe` and `sha256sum`.
3. Run `mpv --profile=animender-auto "video.mkv"`. Auto selects Fast ×2 when upscaling and Restore ×1 below the threshold. Toggle Quality with **F6**, native restoration with **F8** and bypass with **F9**.

**Upgrades and rollback** · When upgrading from v1.1.0, replace all three shaders, [animender.lua](https://raw.githubusercontent.com/ribeye0/AniMender/v1.2.0/examples/mpv/animender.lua) and both profiles above. Restart mpv. Quality uses the script to reset history on seeks and file changes. The new script also accepts complete v1.1.0 and v1.0.1 sets. To roll back, restore the matching configuration and shaders together.

Auto supports local 8- or 10-bit 4:2:0 video, including BT.601, BT.709 and BT.2020 SDR. It assumes SDR for missing tags and skips detected PQ, HLG and Dolby Vision. Initial shader compilation can take several seconds.

[Checksums](https://github.com/ribeye0/AniMender/releases/download/v1.2.0/SHA256SUMS) · [Key bindings](https://raw.githubusercontent.com/ribeye0/AniMender/v1.2.0/examples/mpv/input.conf) · [Vulkan cache warm-up tool](https://raw.githubusercontent.com/ribeye0/AniMender/v1.2.0/scripts/prime_shaders.py)

</details>

## Architecture

![Feature grids, kernel fusion, reconstruction heads and temporal refinement](assets/pipeline.svg)

**Quality ×2** runs ten convolutional blocks at input resolution. Motion and local contrast guide sharpening. Scene changes reset history. Temporal processing is disabled above 2,073,600 input pixels.

**Fast ×2 and Restore ×1** pack 2×2 neighborhoods into channels and process six blocks at half width and height. Both upscalers predict corrections to a bilinear base.

[Rebuild the shaders](scripts/build_startup.py) · `python -m scripts.build_startup`

## Benchmarks

**Quality ×2** led all nine methods on PSNR, SSIM and LPIPS at 360p and 540p. In the 720p proxy test, the two modes were within about 0.01 dB of each other and Fast scored slightly better on LPIPS.

GPU times are **P50 / P95** in milliseconds per frame for the full render.

| Scale | Mode | PSNR ↑ | LPIPS ↓ | Still-edge ΔY ↓ | RX 9070 XT | RTX 4070 Ti |
|---|---|---:|---:|---:|---:|---:|
| 360p → 720p | Quality | 32.966 | 0.08088 | 0.1082 | 3.04 / 3.95 | 2.53 / 2.57 |
| 360p → 720p | Fast | 32.383 | 0.09169 | 0.1605 | 0.87 / 1.17 | 0.95 / 0.96 |
| 540p → 1080p | Quality | 35.601 | 0.07631 | 0.1037 | 6.12 / 7.70 | 5.42 / 5.49 |
| 540p → 1080p | Fast | 35.258 | 0.08101 | 0.1396 | 1.78 / 2.26 | 1.87 / 1.90 |
| 720p → 1440p | Quality | 38.939 | 0.04767 | 0.1157 | 10.28 / 11.83 | 9.36 / 9.47 |
| 720p → 1440p | Fast | 38.929 | 0.04728 | 0.1492 | 2.81 / 3.76 | 2.99 / 3.07 |
| 1080p → 4K | Quality | — | — | 0.1231 | 21.44 / 24.24 | 19.29 / 19.44 |
| 1080p → 4K | Fast | — | — | 0.1531 | 6.00 / 7.87 | 6.35 / 6.60 |

720p scores use downscaled output. The 1080p streams have no native 4K reference. Inspect the actual crops for detail.

![540p Blu-ray comparison and GPU render time](assets/psnr.png)

[Explore titles, resolutions, GPUs and shader-only time](https://ribeye0.github.io/AniMender/?lang=en#benchmark)

<details>
<summary>360p → 720p · All nine methods</summary>

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Still-edge ΔY ↓ | Residual ΔY | RX 9070 XT | RTX 4070 Ti |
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
<summary>540p → 1080p · All nine methods</summary>

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Still-edge ΔY ↓ | Residual ΔY | RX 9070 XT | RTX 4070 Ti |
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

![LPIPS · 540p → 1080p](assets/lpips.png)

</details>

<details>
<summary>720p → 1440p · All nine methods</summary>

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Still-edge ΔY ↓ | Residual ΔY | RX 9070 XT | RTX 4070 Ti |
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
<summary>1080p → 4K · All nine methods</summary>

| Method | Round-trip MAE | Still-edge ΔY ↓ | Residual ΔY | RX 9070 XT | RTX 4070 Ti |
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

**Test setup** · Three episodes each of Wandering Witch, Engage Kiss and Jellyfish Can’t Swim in the Night.

- Single-frame scores use 530 of 569 stream and Blu-ray patch pairs that passed alignment with history disabled and equal title weights. We downscaled the reference for 360p, compared directly at 540p and downscaled the output for 720p. Both resizes use Lanczos3.
- Nine native stream clips supply 16 frames each. Still-edge ΔY measures luma changes near stationary edges, with enough samples in eight clips. Round-trip MAE compares 2×2 output means with input luma. Residual ΔY measures changes in that correction. Smoothing can lower these values.
- mpv 0.42.0, gpu-next, Vulkan (RADV on AMD) and `cscale=ewa_lanczos`. Bilinear uses `scale=bilinear`. All other methods use `scale=ewa_lanczossharp`. We timed 36 warm frames per clip. Each method ran for 324 timed frames per GPU at 1080p and 108 at each lower resolution. The RTX 4070 Ti was a secondary card. NNEDI3 retains its observed half-pixel offset.

![Ashen hair and eyelashes in Wandering Witch, episode 5](assets/ashen.png)

## License

AniMender is licensed under the [MIT License](LICENSE). Anime screenshots belong to their respective copyright holders and are excluded from the MIT License.
