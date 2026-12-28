# AniMender

**Real-time restoration and upscaling for 1080p anime in mpv.** AniMender repairs gaps in outlines and restores fine hair detail lost to streaming compression. Each model ships as a single GLSL shader with embedded weights. Playback requires no Python runtime.

**[Download Fast ×2 · 499 KB](https://github.com/ribeye0/AniMender/releases/download/v1.0.0/AniMender-Fast-x2.glsl)** · [All three shaders](https://github.com/ribeye0/AniMender/releases/download/v1.0.0/AniMender-v1.0.0-GLSL.zip) · [Quick start](#quick-start) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [繁體中文](README.zh-TW.md)

**v1.1.0 RC2 preview** · The screenshots and nine-method benchmark use the release candidate. Downloads and setup instructions cover the stable v1.0.0 release.

![Close-up of the bangs in Jellyfish Can’t Swim in the Night. Top row, Bilinear and Anime4K UL. Bottom row, ArtCNN C4F32 and AniMender Quality ×2.](assets/bangs.png)

*Jellyfish Can’t Swim in the Night, episode 4.* The same frame upscaled from 1080p to 4K, shown at 2× zoom. Compare the tips and diagonal edges of the bangs.

**Compare with v1.1.0 RC2 Quality ×2** · [Bilinear](https://ribeye0.github.io/AniMender/?lang=en&view=bangs&left=bilinear) · [Anime4K UL](https://ribeye0.github.io/AniMender/?lang=en&view=bangs&left=anime4k_ul) · [ArtCNN C4F32](https://ribeye0.github.io/AniMender/?lang=en&view=bangs&left=artcnn)

## Quick start

Use mpv with `gpu-next` and a **1920×1080 SDR** video. Download Fast ×2 and run this from the shader directory, replacing `video.mkv` with your video path.

```bash
mpv --vo=gpu-next --fullscreen --glsl-shaders=./AniMender-Fast-x2.glsl "video.mkv"
```

| Model | Output | Use case |
|---|---|---|
| [Fast ×2](https://github.com/ribeye0/AniMender/releases/download/v1.0.0/AniMender-Fast-x2.glsl) | 3840×2160 | Recommended for 1440p and 4K playback with lower GPU cost |
| [Quality ×2](https://github.com/ribeye0/AniMender/releases/download/v1.0.0/AniMender-Quality-x2.glsl) | 3840×2160 | Prioritize fine detail when you have GPU headroom |
| [Fast ×1](https://github.com/ribeye0/AniMender/releases/download/v1.0.0/AniMender-Fast-x1.glsl) | 1920×1080 | Restore at native size and leave scaling to mpv |

**Both ×2 models require 1920×1080 input and at least 1.3× enlargement on each axis.** The active picture must reach **2496×1404**, excluding black bars added by mpv. Below that threshold, a manually loaded ×2 shader stays inactive. Auto switches to Fast ×1.

Both upscalers render at 4K. On a 1440p display, mpv downsamples with `dscale`. Above 4K, it enlarges the output with `scale`. Manual loading replaces the shader list for the session.

**Color support** — AniMender was trained and evaluated primarily on BT.709 SDR anime. Other SDR sources can also work. Their image quality has not been fully evaluated. The models are not optimized for HDR. Skip HDR videos when loading shaders manually.

<details>
<summary>Linux installation and automatic switching</summary>

1. Extract [AniMender-v1.0.0-GLSL.zip](https://github.com/ribeye0/AniMender/releases/download/v1.0.0/AniMender-v1.0.0-GLSL.zip) into `~/.config/mpv/shaders/`. Verify downloads against [SHA256SUMS](https://github.com/ribeye0/AniMender/releases/download/v1.0.0/SHA256SUMS).
2. Append the `[animender-auto]` section from [mpv.conf](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.0/examples/mpv/mpv.conf) to your config and save [animender.lua](https://raw.githubusercontent.com/ribeye0/AniMender/4c0afa567b01633c24e501e4c1a0b1c9f5d8cbe9/examples/mpv/animender.lua) beside `mpv.conf`.
3. Run `mpv --profile=animender-auto "video.mkv"`. Auto requires Lua-enabled mpv, `ffprobe` and `sha256sum`.

Auto switches between Fast ×1 and Fast ×2 based on display size. It supports local 1080p SDR files (8- or 10-bit 4:2:0) with complete color tags, including BT.601, BT.709, BT.2020 SDR and sRGB. Auto skips detected HDR content (including PQ, HLG and Dolby Vision) and leaves existing shader lists alone.

| [Key bindings](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.0/examples/mpv/input.conf) | Action |
|---|---|
| F6 | Toggle Quality ×2 |
| F7 | Confirm SDR when color tags are missing or incomplete. Use only if you know the file is SDR. Resets per file and cannot override HDR protection |
| F8 | Toggle between Fast ×1 and automatic selection |
| F9 | Toggle bypass |

The profiles preserve your scaling settings. A typical setup uses `scale=ewa_lanczossharp`, `cscale=ewa_lanczossharp` and `dscale=mitchell`.

</details>

<details>
<summary>Upgrades, rollback and startup</summary>

Close mpv and back up your files. For manual loading, replace only the shader you use. Auto checks all three shaders and disables itself if files are missing, modified or from different builds.

- **Update Auto** — Replace [animender.lua](https://raw.githubusercontent.com/ribeye0/AniMender/4c0afa567b01633c24e501e4c1a0b1c9f5d8cbe9/examples/mpv/animender.lua) and restart mpv. Keep your v1.0.0 shaders. When upgrading models, replace all three together.
- **Roll back** — Restore all three shaders from your backup, then restore the matching `animender.lua`.
- **Fullscreen stutter** — Add the `[animender-fullscreen]` section from [mpv.conf](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.0/examples/mpv/mpv.conf) and try `--profile=animender-auto,animender-fullscreen`. The window may stay large after exiting fullscreen.
- **Vulkan cache** — On Linux, download [prime_shaders.py](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.0/scripts/prime_shaders.py) and run `python3 prime_shaders.py ~/.config/mpv/shaders`. Two brief fullscreen black clips warm the cache and verify reuse. The ×2 size threshold still applies.

</details>

## Architecture

![Single-frame inference, EdgeRepConv kernel fusion and the three output heads](assets/pipeline.svg)

Training uses aligned frames from streaming and higher-quality releases. At inference, each model moves 2×2 pixel groups into the channel dimension, so most computation runs at 960×540. Both ×2 models predict corrections to a bilinear upscale. Fast uses a 1×1 output convolution and Quality uses 3×3.

The exporter folds each EdgeRepConv block into one convolution. Inference takes eight GPU compute passes per frame.

[Model](animender/model.py) · [GLSL export](animender/export.py) · [Quality evaluation](animender/sr_evaluate.py)

## Benchmarks

### Nine upscalers · v1.1.0 RC2

![RGB PSNR versus GPU render time for nine methods. Higher and further left is better.](assets/psnr.png)

Across three titles at 540p → 1080p, **Quality ×2** scored **1.175 dB** higher in RGB PSNR than ArtCNN C4F32 and **0.821 dB** higher than Anime4K UL. At 1080p → 4K on the RX 9070 XT, its median GPU render time was **8.28 ms** per frame, between Anime4K UL and ArtCNN. Fast ×2 took **4.21 ms**.

<details>
<summary>Full results, LPIPS and test settings</summary>

| Method | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | P50 ↓ (ms) | P95 ↓ (ms) |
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

![LPIPS versus GPU render time. Lower values appear at the upper left.](assets/lpips.png)

- **Image quality** uses 569 aligned two-frame samples from three episodes each of *Wandering Witch*, *Engage Kiss* and *Jellyfish Can’t Swim in the Night*. We packed 540p stream patches into tiles, upscaled them 2× with libplacebo and compared each central 120×120 crop with its 1080p reference. Titles carry equal weight. LPIPS uses AlexNet. We scored NNEDI3 as rendered, including a roughly half-pixel offset in this setup.
- **Timing** uses nine 1080p clips with the method order rotated for each clip. P50 and P95 pool 36 warm frames per clip, 324 per method, across all mpv GPU render passes. This excludes decoding, startup and presentation. We have no native 4K reference, so quality scores refer only to 540p → 1080p.
- **Settings** use mpv 0.42.0, gpu-next, Vulkan (RADV) and `cscale=ewa_lanczos`. Bilinear uses `scale=bilinear`. All other methods use `scale=ewa_lanczossharp`. Both AniMender shaders use the single-frame v1.1.0 RC2 builds with temporal enhancement off.

</details>

<details>
<summary>Wandering Witch · Bilinear and Quality ×2</summary>

![Wandering Witch episode 5, matching crops from two 4K renders](assets/ashen.png)

*Episode 5, ashen hair and eyelashes. Both sides show the same 768×480 region.* [Compare all nine methods](https://ribeye0.github.io/AniMender/?lang=en)

</details>

### v1.0.0 playback

GPU rendering time per frame in milliseconds (P50 / P95). Fast ×1 stays at 1080p. Both ×2 models output 4K.

| GPU | Fast ×1 | Fast ×2 | Quality ×2 |
|---|---:|---:|---:|
| RX 9070 XT | 4.15 / 5.42 | 4.37 / 5.78 | 6.23 / 8.02 |
| RTX 5090 | 3.34 / 6.59 | 3.62 / 7.17 | 5.55 / 6.00 |

Each cell covers 480 frames across four runs after warm-up on Linux with mpv 0.42.0, gpu-next and Vulkan. The RX 9070 XT ran anime footage. The RTX 5090 ran synthetic video on a cloud virtual display. The rows aren’t directly comparable. Timings exclude startup, which can take longer than the earlier build with an empty shader cache.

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
