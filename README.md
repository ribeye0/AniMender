# AniMender

**Upscale 1080p anime for 1440p or 4K displays with a single mpv shader.** I trained AniMender on paired anime releases to repair broken outlines and blurred hair strands in compressed video. Fast ×2 runs on your GPU during playback and fits in a 257 KB file, weights included.

[Download shaders](https://github.com/ribeye0/AniMender/releases) · [Compare 9 upscalers](https://ribeye0.github.io/AniMender/?lang=en) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Benchmarks](#benchmarks) · [繁體中文](README.zh-TW.md)

![Wandering Witch episode 5, matching 4K crops from Bilinear and Quality ×2](assets/ashen.png)

*Wandering Witch, episode 5.* Look at the tips of the ashen hair and the eyelashes. Both sides show the same 768×480 crop of a 1080p frame rendered at 4K.

[Compare nine upscalers across nine scenes from three titles →](https://ribeye0.github.io/AniMender/?lang=en)

## How it works

![AniMender residual network, edge kernel fusion and reconstruction heads](assets/pipeline.svg)

*Figure 1. (a) Single-frame inference. (b) Each block combines a learned kernel, an identity connection and three edge filters with learned weights. (c) The output layer uses a k × k kernel, C channels and pixel shuffle factor r.*

I aligned the same shots across streaming and higher-quality releases. Each model rearranges 2×2 pixel groups into channels, so most of the work happens on a 960×540 grid while retaining every input pixel. The ×2 models learn corrections to a bilinear upscale. Fast ×2 uses a 1×1 final convolution and Quality ×2 uses 3×3.

At export, I fold each block into a single convolution and embed the weights in GLSL. Playback takes eight GPU compute passes and requires no Python runtime.

[Model](animender/model.py) · [GLSL export](animender/export.py) · [Upscaling evaluation](animender/sr_evaluate.py)

## Quick start

Download **AniMender-Fast-x2.glsl** from [Releases](https://github.com/ribeye0/AniMender/releases). From the shader directory, run this with your video path on a 1440p or 4K display.

```bash
mpv --vo=gpu-next --fullscreen --glsl-shaders=./AniMender-Fast-x2.glsl "video.mkv"
```

| Shader | When to use it |
|---|---|
| [Fast ×2](GLSL/AniMender-Fast-x2.glsl) | Start here for 1440p or 4K playback. It’s the lighter of the two upscalers. |
| [Quality ×2](GLSL/AniMender-Quality-x2.glsl) | Try the larger model used in the screenshots. Its larger output kernel costs more GPU time. |
| [Fast ×1](GLSL/AniMender-Fast-x1.glsl) | Restore at 1080p and keep your preferred mpv scaler. Useful for windowed playback. |

**When does ×2 run?** Both upscalers require 1920×1080 input and at least **1.3×** enlargement on both axes. The active picture must be **2496×1404** or larger, excluding black bars added by mpv.

Both models render 3840×2160 even on a 1440p display. At 1440p, mpv downsamples with your `dscale` filter. At 4K the model output fits directly. Above 4K, mpv enlarges it with `scale`.

Use **BT.709 SDR** footage. Manual loading replaces the shader list for this session and skips HDR checks. Below the threshold a manually loaded ×2 shader stays inactive, leaving scaling to mpv.

<details>
<summary>Install all three, save a profile or switch automatically</summary>

Extract `AniMender-v1.0.0-GLSL.zip` into the `shaders/` folder in your mpv config directory, usually `~/.config/mpv/shaders/` on Linux. Append the sections you want from [mpv.conf](examples/mpv/mpv.conf) to your own file. Run `mpv --profile=animender-fast-x2 --fullscreen "video.mkv"`.

For local files on Linux, put [animender.lua](examples/mpv/animender.lua) **beside mpv.conf**, include the `[animender-auto]` section and use `--profile=animender-auto`. This requires Lua-enabled mpv, ffprobe and sha256sum. For supported videos, Auto uses Fast ×2 from 1.3× up. Below that it switches to Fast ×1 and restores your selected ×2 model when the picture grows again. It leaves an existing shader list alone. When upgrading, update the Lua script and shaders together so their checksums match.

[Keys](examples/mpv/input.conf) · F6 toggles Quality ×2 · F7 confirms known BT.709 SDR for untagged video · F8 toggles Fast ×1 · F9 toggles bypass.

My everyday settings are `scale=ewa_lanczossharp`, `cscale=ewa_lanczossharp` and `dscale=mitchell`. The profiles leave those choices to you.

</details>

## Benchmarks

![PSNR vs. GPU time for nine upscalers. Higher and further left is better.](assets/psnr.png)

On the RX 9070 XT, Fast ×2 took **4.48 ms** per frame at the median. Quality ×2 took **6.13 ms** and gained **0.079 dB** in the paired test. These short runs used RADV-optimized development shaders. The v1.0.0 downloads may have different timings.

<details>
<summary>Perceptual quality, test conditions and mpv settings</summary>

![LPIPS vs. GPU time for nine upscalers. Lower values are better on both axes.](assets/lpips.png)

- **Quality** uses 569 consecutive frame pairs from nine episodes. I upscaled 540p streams to 1080p, compared them with aligned higher-quality releases and averaged the three titles equally. There is no native 4K reference.
- **Timing** covers GPU rendering from 1080p to 2160p over nine short clips, with 324 frames per method after warm-up. I measured Ani4K v2 and NNEDI3 separately with the same settings. NNEDI3 shows a roughly half-pixel shift here, which affects PSNR. The plots use unmodified outputs.
- **Screenshots** use mpv 0.42.0, gpu-next and Vulkan with `scale=bilinear` for Bilinear, `scale=ewa_lanczossharp` otherwise and `cscale=ewa_lanczos` throughout. The two AniMender upscalers use the release weights with the optimized RADV export.

</details>

<details>
<summary>Separate v1.0.0 validation set and sustained Fast ×1 playback tests</summary>

### Upscaling quality

I used **540p → 1080p** pairs to measure how closely each method matched a higher-quality release. The validation set covers 2,825 consecutive frame pairs from 24 episodes, weighting both titles equally. There’s no native 4K reference for the screenshots.

| Method | RGB PSNR ↑ | SSIM ↑ |
|---|---:|---:|
| Bilinear | 33.016 dB | 0.946714 |
| Bicubic | 33.870 dB | 0.949372 |
| Fast ×2 | 35.369 dB | 0.964106 |
| Quality ×2 | **35.486 dB** | **0.964755** |

In a separate 1080p restoration test, Fast ×1 improved average PSNR on **all 25 held-out episodes**. The mean gain across the two titles was **0.468 dB**.

### Fast ×1 playback

| 1080p input at 23.976 fps | GPU time per frame (P50) | Worst run P95 |
|---|---:|---:|
| Fast ×1 → 1080p | 16.47 ms | 18.31 ms |
| mpv EWA Lanczos → 4K | 1.40 ms | 1.41 ms |
| Fast ×1 + EWA Lanczos → 4K | 17.17 ms | 19.05 ms |

RX 9070 XT · Linux · mpv 0.42.0 · gpu-next / Vulkan · software decoding. Each row shows the median frame time (P50) and worst P95 across three 5-minute runs. No frames dropped during measurement. Two 4K Fast ×1 runs each dropped one frame during warm-up (30+ seconds).

I used `--no-config --scale=ewa_lanczos` for playback tests. Both ×2 models still need a sustained playback benchmark.

</details>

## License

AniMender is licensed under the [MIT License](LICENSE).

Anime screenshots belong to their respective copyright holders and are excluded from the MIT License.
