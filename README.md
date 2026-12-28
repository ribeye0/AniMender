# AniMender

**Real-time anime restoration and upscaling for mpv.** AniMender works with SDR video at least 360 pixels tall, at any aspect ratio. Each model ships as a single GLSL shader with embedded weights. Playback requires no Python runtime.

**[Download Fast ×2 · 499 KB](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-Fast-x2.glsl)** · [All three shaders](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-v1.0.1-GLSL.zip) · [Quick start](#quick-start) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [繁體中文](README.zh-TW.md)

![Close-up of the bangs in Jellyfish Can’t Swim in the Night. Top row, Bilinear and Anime4K UL. Bottom row, ArtCNN C4F32 and AniMender Quality ×2.](assets/bangs.png)

*Jellyfish Can’t Swim in the Night, episode 4.* The same frame upscaled from 1080p to 4K, shown at 2× zoom. Compare the tips and diagonal edges of the bangs.

**Compare with Quality ×2** · [Bilinear](https://ribeye0.github.io/AniMender/?lang=en&view=bangs&left=bilinear) · [Anime4K UL](https://ribeye0.github.io/AniMender/?lang=en&view=bangs&left=anime4k_ul) · [ArtCNN C4F32](https://ribeye0.github.io/AniMender/?lang=en&view=bangs&left=artcnn)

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

**Both ×2 models activate at 1.3× or more on each axis.** Multiply each input dimension by 1.3 and round up to a whole pixel. The threshold excludes black bars added by mpv. Below it, a manually loaded ×2 shader stays inactive and Auto uses Fast ×1.

| Example SDR input | Minimum active picture | ×2 output |
|---|---|---|
| 640×360 | 832×468 | 1280×720 |
| 854×480 | 1111×624 | 1708×960 |
| 960×540 | 1248×702 | 1920×1080 |
| 1280×720 | 1664×936 | 2560×1440 |
| 1920×800 | 2496×1040 | 3840×1600 |
| 1920×1080 | 2496×1404 | 3840×2160 |
| 2560×1440 | 3328×1872 | 5120×2880 |

Input sizes are detected during playback. At high resolutions, available GPU memory and texture size limits determine whether the shader can run.

On a 1080p screen, 540p scales directly to 1080p. A 720p source scales to 1440p first, then mpv downsamples it with `dscale`. For displays larger than the model output, mpv enlarges it with `scale`. Manual loading replaces the shader list for the session.

**Color support** — AniMender was trained and evaluated primarily on BT.709 SDR anime. Other SDR sources can also work. Their image quality has not been fully evaluated. The models are not optimized for HDR. Skip HDR videos when loading shaders manually.

<details>
<summary>Linux installation and automatic switching</summary>

1. Extract [AniMender-v1.0.1-GLSL.zip](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/AniMender-v1.0.1-GLSL.zip) into `~/.config/mpv/shaders/`. Verify downloads against [SHA256SUMS](https://github.com/ribeye0/AniMender/releases/download/v1.0.1/SHA256SUMS).
2. Append the `[animender-auto]` section from [mpv.conf](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/examples/mpv/mpv.conf) to your config and save [animender.lua](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/examples/mpv/animender.lua) beside `mpv.conf`.
3. Run `mpv --profile=animender-auto "video.mkv"`. Auto requires Lua-enabled mpv, `ffprobe` and `sha256sum`.

Auto switches between Fast ×1 and Fast ×2 based on display size. It supports local SDR files at least 360 pixels tall (8- or 10-bit 4:2:0) with complete color tags, including BT.601, BT.709, BT.2020 SDR and sRGB. Auto skips detected HDR content (including PQ, HLG and Dolby Vision) and leaves existing shader lists alone.

| [Key bindings](https://raw.githubusercontent.com/ribeye0/AniMender/v1.0.1/examples/mpv/input.conf) | Action |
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

v1.0.1 retains the v1.0.0 weights. The results below use the indicated builds and resolutions. We checked playback at the new sizes without repeating all performance benchmarks.

### v1.0.0 playback

GPU rendering time per frame in milliseconds (P50 / P95). Fast ×1 stays at 1080p. Both ×2 models output 4K.

| GPU | Fast ×1 | Fast ×2 | Quality ×2 |
|---|---:|---:|---:|
| RX 9070 XT | 4.15 / 5.42 | 4.37 / 5.78 | 6.23 / 8.02 |
| RTX 5090 | 3.34 / 6.59 | 3.62 / 7.17 | 5.55 / 6.00 |

Each cell covers 480 frames across four runs after warm-up on Linux with mpv 0.42.0, gpu-next and Vulkan. The RX 9070 XT ran anime footage. The RTX 5090 ran synthetic video on a cloud virtual display. The rows aren’t directly comparable. Timings exclude startup, which can take longer than the earlier build with an empty shader cache.

### Nine-upscaler comparison

![PSNR versus GPU time for nine upscalers. Higher and further left is better.](assets/psnr.png)

In this separate RX 9070 XT test, Fast ×2 took **4.48 ms** per frame. Quality ×2 took **6.13 ms** and scored **0.079 dB** higher in PSNR. The chart uses RADV development shaders. Fast ×2 matches v1.0.0. Quality ×2 retains the same weights with a revised loop in v1.0.0.

<details>
<summary>LPIPS, test data and rendering settings</summary>

![LPIPS versus GPU time for nine upscalers. Lower and further left is better.](assets/lpips.png)

- **Quality** — 569 aligned frame pairs at 540p → 1080p. We sampled three episodes each from *Wandering Witch*, *Engage Kiss* and *Jellyfish Can’t Swim in the Night*, weighting each title equally. These scenes have no native 4K reference.
- **Timing** — 1080p to 4K, 324 frames per method across nine clips after warm-up. Ani4K v2 and NNEDI3 ran separately with identical settings. NNEDI3 shows a roughly half-pixel offset that affects PSNR. Scores use unshifted outputs.
- **Rendering** — Bilinear uses `scale=bilinear`. Other methods use `scale=ewa_lanczossharp`. All use `cscale=ewa_lanczos`.

</details>

<details>
<summary>Wandering Witch · Bilinear and Quality ×2</summary>

![Wandering Witch episode 5, matching 4K crops from bilinear scaling and AniMender Quality ×2](assets/ashen.png)

*Wandering Witch, episode 5. Both sides show the same 768×480 crop after upscaling from 1080p to 4K.* [Compare nine upscalers](https://ribeye0.github.io/AniMender/?lang=en)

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
