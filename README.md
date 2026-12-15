# AniMender

**Upscale 1080p anime for 1440p or 4K displays with a single mpv shader.** I trained AniMender on paired anime releases to repair broken outlines and blurred hair strands in compressed video. Fast ×2 runs on your GPU during playback and fits in a 257 KB file, weights included.

[Download shaders](https://github.com/ribeye0/AniMender/releases) · [Interactive 4K comparison](https://ribeye0.github.io/AniMender/?lang=en) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Benchmarks](#benchmarks) · [繁體中文](README.zh-TW.md)

<table>
  <thead>
    <tr>
      <th align="center" width="50%">Bilinear ×2</th>
      <th align="center" width="50%">Quality ×2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" width="50%"><img src="assets/fringe-4k-bilinear.png" alt="Engage Kiss, episode 5, dark fringe · Bilinear" width="100%" /></td>
      <td align="center" width="50%"><img src="assets/fringe-4k-quality.png" alt="Engage Kiss, episode 5, dark fringe · Quality" width="100%" /></td>
    </tr>
  </tbody>
</table>

*Engage Kiss, episode 5.* Look at the hair crossing the eyebrow. Both crops show the same 1080p frame rendered at 4K.

<details>
<summary>Two more scenes and the mpv settings</summary>

<table>
  <thead>
    <tr>
      <th align="center" width="50%">Bilinear ×2</th>
      <th align="center" width="50%">Quality ×2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" width="50%"><img src="assets/witch-4k-bilinear.png" alt="Wandering Witch, episode 5, ashen hair · Bilinear" width="100%" /></td>
      <td align="center" width="50%"><img src="assets/witch-4k-quality.png" alt="Wandering Witch, episode 5, ashen hair · Quality" width="100%" /></td>
    </tr>
    <tr>
      <td align="center" width="50%"><img src="assets/flare-4k-bilinear.png" alt="Engage Kiss, episode 12, bright flare · Bilinear" width="100%" /></td>
      <td align="center" width="50%"><img src="assets/flare-4k-quality.png" alt="Engage Kiss, episode 12, bright flare · Quality" width="100%" /></td>
    </tr>
  </tbody>
</table>

*Wandering Witch*, episode 5, and *Engage Kiss*, episode 12. Compare the ashen strands of hair and the eye contour beside the flare.

For each pair I cropped the same 1536×864 area from the 4K output. The left uses mpv’s `scale=bilinear`. Quality ×2 produces 4K directly on the right. Both use `cscale=ewa_lanczos` for chroma.

</details>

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
| [Quality ×2](GLSL/AniMender-Quality-x2.glsl) | Try the larger model used in the screenshots. It scored 0.117 dB higher than Fast ×2 in paired validation. |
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

## License

AniMender is licensed under the [MIT License](LICENSE).

Anime screenshots belong to their respective copyright holders and are excluded from the MIT License.
