"""Offline gpu-next readback on a dedicated 3840x2160 Wayland display."""

import argparse, os, subprocess, tempfile, re
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from animender import dataset
from animender.model import SuperResolution, SR_VARIANTS
from animender.export import shader, load_model
from animender.sr_player import options
from animender.sr_sources import BASE, index, thumb_path
from animender.sr_native import select_three
from animender.experiments.p4_video import OPTIONS, gpu_name, passes_ok


def capture(
    out,
    tag,
    path,
    glsl=None,
    pts=None,
    window=True,
    small=False,
    guard=False,
    subtitle=None,
):
    log = out / (tag + ".log")
    cmd = [
        "mpv",
        *OPTIONS,
        "--target-trc=bt.1886",
        "--vf=format=gamma=bt.1886:primaries=bt.709",
    ]
    if guard:
        cmd = options(path, glsl) + [
            "--no-audio",
            "--no-sub",
            "--osd-level=0",
            "--no-osc",
        ]
    elif glsl:
        cmd += ["--glsl-shader=" + str(glsl)]
    cmd += [
        "--pause",
        "--script=scripts/mpv/p4_capture.lua",
        "--log-file=" + str(log),
        "--fullscreen" if window and not small else "--geometry=1920x1080",
    ]
    if subtitle:
        cmd += ["--sub-file=" + str(subtitle), "--sid=1", "--sub-pos=92"]
    if pts is not None:
        cmd += [
            "--hr-seek=yes",
            "--rebase-start-time=no",
            f"--start={pts / 1e6 - 0.001:.6f}",
        ]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        f = Path(tmp) / "snap"
        subprocess.run(
            [*cmd, "--", str(path)],
            env=dict(
                os.environ,
                P4_CAPTURE=str(f.resolve()),
                P4_COUNT="1",
                P4_MODE="window" if window else "video",
            ),
            check=True,
            timeout=15,
            stdout=subprocess.DEVNULL,
        )
        stamp = dataset.read(f.with_suffix(".jsonl"))
        if pts is not None and abs(stamp["pts"] * 1e6 - pts) > 2:
            raise ValueError("wrong PTS")
        pixels = (
            np.fromfile(f.with_suffix(".raw"), "<u2")
            .reshape(stamp["h"], stamp["w"], 4)[..., :3]
            .copy()
        )
    stamp["gpu"] = gpu_name(log)
    stamp["textures"] = re.findall(
        r"creating (\d+x\d+)x0 texture", log.read_text(errors="replace")
    )
    dataset.atomic(out / (tag + ".json"), stamp)
    return pixels, stamp


def chart():
    y, x = np.indices((1080, 1920))
    img = np.stack([x * 255 // 1919, y * 255 // 1079, (x + y) % 256], axis=-1).astype(
        np.uint8
    )
    img[10:400, 10:900] = ((x + y) % 2)[10:400, 10:900, None] * 255
    img[400:650, 700:1200] = [30, 120, 230]
    img[500, 855] = 255
    img[700:, :][(x[700:] + 2 * y[700:]) % 25 == 0] = 0
    img[0] = [255, 0, 0]
    img[-1] = [0, 255, 0]
    img[:, 0] = [0, 0, 255]
    img[:, -1] = 255
    return img


def make(out, variant, kind, device):
    torch.manual_seed(42)
    m = SuperResolution(variant)
    if kind in ("zero", "phase"):
        with torch.no_grad():
            m.layers[-1].weight.zero_()
            if kind == "phase":
                m.layers[-1].bias.copy_(
                    torch.linspace(-0.15, 0.15, m.layers[-1].out_channels)
                )
    if kind == "fit":
        # A synthetic integration check only. Never use these weights for model ranking.
        m.to(device)
        y = torch.rand(2, 3, 96, 96, device=device)
        x = F.avg_pool2d(y, 2)
        opt = torch.optim.AdamW(m.parameters(), lr=0.0002)
        for _ in range(8):
            opt.zero_grad()
            loss = F.l1_loss(m(x), y)
            loss.backward()
            opt.step()
        m.cpu()
    point = out / f"{variant}-{kind}.pt"
    glsl = point.with_suffix(".glsl")
    torch.save(
        dict(
            config=dict(variant=variant, purpose="integration-" + kind),
            ema=m.state_dict(),
        ),
        point,
    )
    model = load_model(point)
    glsl.write_text(shader(model))
    save_folded(model, point)
    return model, glsl


def save_folded(model, point):
    """Keep the exact FP32 deployment kernels alongside the encoded FP16 shader."""
    path = point.with_suffix(".fused.pt")
    state = model.deploy().state_dict()
    torch.save(
        dict(
            variant=model.variant,
            purpose="integration",
            source=dataset.filehash(point),
            deployed=state,
        ),
        path,
    )
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    m = SuperResolution(model.variant).deploy()
    m.load_state_dict(loaded["deployed"])
    for name, x in m.state_dict().items():
        torch.testing.assert_close(x, state[name], rtol=0, atol=0)
    return path


def compare(out, tag, src, pts, original, model, glsl, device):
    pixels, stamp = capture(out, tag, src, glsl, pts)
    names = stamp["passes"]
    # 4:2:0 chroma can be upscaled *before* MAIN. Only a later spatial pass
    # would rescale the reconstructed RGB output.
    hooks = [i for i, x in enumerate(names) if "AniMender x2 layer " in x]
    grid = getattr(model, "grid", "960x4320" if model.packed else "1920x8640")
    if (
        not passes_ok(names, glsl)
        or len(hooks) != 8
        or pixels.shape != (2160, 3840, 3)
        or stamp["textures"].count(grid) < 7
        or "3840x2160" not in stamp["textures"]
        or any("scaling" in x or "lanczos" in x for x in names[hooks[0] :])
    ):
        raise ValueError(stamp)
    with torch.no_grad():
        x = (
            torch.from_numpy(original.astype(np.float32) / 65535)
            .permute(2, 0, 1)[None]
            .to(device)
        )
        model = model.to(device)
        actual = model(x)
        fused = model.deploy()(x)
        err = float((actual - fused).abs().max())
        if err > 1e-5:
            raise ValueError("fusion mismatch")
        expected = fused[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        model.cpu()
    diff = np.abs(expected - pixels.astype(np.float32) / 65535)
    border = max(float(np.max(a)) for a in (diff[0], diff[-1], diff[:, 0], diff[:, -1]))
    result = dict(
        fusion=err,
        mae=float(diff.mean()),
        p99=float(np.quantile(diff, 0.99)),
        maximum=float(diff.max()),
        edge_max=border,
        phase_mae=[
            float(diff[y :: model.shuffle, x :: model.shuffle].mean())
            for y in range(model.shuffle)
            for x in range(model.shuffle)
        ],
        passes=names,
        shader=dataset.filehash(glsl),
        output_sha256=__import__("hashlib").sha256(pixels.tobytes()).hexdigest(),
    )
    if pts is not None:
        cv2.imwrite(str(out / (tag + ".png")), pixels[:, :, ::-1])
    print(tag, result["mae"], result["p99"], border, flush=True)
    if not (
        max(result["phase_mae"]) <= 1 / 255
        and result["p99"] <= 2 / 255
        and border <= 4 / 255
    ):
        raise ValueError(result)
    return result


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.allow_tf32 = False
    src = out / "chart.png"
    cv2.imwrite(str(src), chart()[:, :, ::-1])
    report = {}
    native, log = capture(out, "native", src, small=True)
    report["gpu"] = log["gpu"]
    for v in SR_VARIANTS:
        for kind in ["zero", "phase", "random", "fit"]:
            model, glsl = make(out, v, kind, device)
            name = v + "-" + kind
            report[name] = compare(out, name, src, None, native, model, glsl, device)
            dataset.atomic(out / "results.json", report)
    glsl = out / "sr-a-fit.glsl"
    low = out / "720.png"
    cv2.imwrite(str(low), cv2.resize(chart(), (1280, 720)))
    hdr = out / "hdr.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(src),
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-color_trc",
            "smpte2084",
            "-color_primaries",
            "bt2020",
            "-colorspace",
            "bt2020nc",
            str(hdr),
        ],
        check=True,
    )
    for name, path in [("720", low), ("window", src), ("hdr", hdr)]:
        _, s = capture(
            out, name, path, glsl, small=name == "window", guard=name == "hdr"
        )
        if not passes_ok(s["passes"], None) or (s["w"], s["h"]) != (
            (1920, 1080) if name == "window" else (3840, 2160)
        ):
            raise ValueError(s)
        report[name] = s
    dataset.atomic(out / "results.json", report)
    real(out, report, device)


def real(out, report, device):
    for c in dataset.read(BASE / "selection.json")["book"]["clips"]:
        if not c["baseline"]:
            continue
        uid = c["id"]
        row = next(r for r in dataset.rows() if r["id"] == uid)
        path = row["lq_paths"][0]
        root = Path("data/alignment")
        z = index(row, root)
        with np.load(thumb_path(row["hq_path"], root)) as thumb:
            ii = select_three(c, z, thumb["frames"])
        for j, pts in enumerate(z["lq_pts_us"][ii].tolist()):
            name = uid if j == 0 else f"{uid}-frame{j}"
            native, _ = capture(out, name + "-native", path, pts=pts, small=True)
            for label, fx in [
                ("mpv", None),
                ("fast", Path("GLSL/AniMender-Restore-x1.glsl")),
            ]:
                img, s = capture(out, name + "-" + label, path, fx, pts)
                if not passes_ok(s["passes"], fx) or img.shape != (2160, 3840, 3):
                    raise ValueError(s)
                cv2.imwrite(str(out / (name + "-" + label + ".png")), img[:, :, ::-1])
            for kind in ["zero", "fit"]:
                model = load_model(out / f"sr-a-{kind}.pt")
                tag = name + "-" + kind
                glsl = out / f"sr-a-{kind}.glsl"
                report[tag] = compare(out, tag, path, pts, native, model, glsl, device)
                report[tag]["pts_us"] = pts
            if j == 0:
                subtitle = out / "external.srt"
                subtitle.write_text(
                    "1\n00:00:00,000 --> 03:00:00,000\nSubtitle QA 123\n"
                )
                over, s = capture(
                    out, name + "-subtitle", path, glsl, pts, subtitle=subtitle
                )
                clean = cv2.imread(str(out / (tag + ".png")), cv2.IMREAD_UNCHANGED)[
                    :, :, ::-1
                ]
                changed = np.any(over != clean, axis=-1)
                if (
                    not passes_ok(s["passes"], glsl)
                    or changed[:1600].any()
                    or not changed[1600:].any()
                ):
                    raise ValueError("external subtitle check")
                report[name + "-subtitle"] = dict(
                    overlay_pixels=int(changed.sum()), upper_changes=0
                )
    dataset.atomic(out / "results.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output)
