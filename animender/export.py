"""Export a folded EMA checkpoint to a single mpv/libplacebo compute shader."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .model import AniMender, ChannelGate, SuperResolution, SR_VARIANTS


def weight_texture(conv, name, tail):
    # Store one vec4 of output coefficients per input channel and tap.
    w = conv.weight.detach().cpu().numpy()
    b = conv.bias.detach().cpu().numpy()
    outputs, inputs, k, _ = w.shape
    if tail:
        phases = outputs // 3
        w = w.reshape(3, phases, inputs, k, k).transpose(1, 0, 2, 3, 4)
        w = np.pad(w, ((0, 0), (0, 1), (0, 0), (0, 0), (0, 0)))
        b = np.pad(b.reshape(3, phases).T, ((0, 0), (0, 1)))
    else:
        w = w.reshape(-1, 4, inputs, k, k)
        b = b.reshape(-1, 4)
    packed = w.transpose(0, 3, 4, 2, 1).reshape(len(b), -1, 4)
    packed = np.concatenate([b[:, None, :], packed], axis=1).astype("<f2")
    if not np.isfinite(packed).all():
        raise ValueError("Non-finite FP16 weights")
    return f"""//!TEXTURE {name}
//!SIZE {packed.shape[1]} {len(b)}
//!FORMAT rgba16hf
//!FILTER NEAREST
{packed.tobytes().hex()}

"""


# Only 1080p sources. mpv's RPN uses "< !" for an inclusive lower bound.
# The active picture must be at least 1.3x on both axes, excluding player bars.
SR_WHEN = (
    "HOOKED.w 1920 = HOOKED.h 1080 = * "
    "OUTPUT.w 2496 < ! * OUTPUT.h 1404 < ! *"
)


def stage(layer, index, tail, packed, scale=1):
    gate = isinstance(layer, ChannelGate)
    conv = layer.project if gate else layer
    k = conv.kernel_size[0]
    step = 2 if packed else 1
    shuffle = step * scale
    prev = f"AM{index - 1}"
    weights = f"AMW{index}"
    lines = [
        "//!HOOK MAIN",
        f"//!DESC AniMender V1 layer {index}",
        "//!BIND HOOKED",
        f"//!BIND {weights}",
    ]
    if scale == 2:
        lines[1] = f"//!DESC AniMender x2 layer {index}"
        lines.append("//!WHEN " + SR_WHEN)
        if tail:
            lines.extend(["//!WIDTH HOOKED.w 2 *", "//!HEIGHT HOOKED.h 2 *"])
    if index:
        lines.append(f"//!BIND {prev}")
    if not tail:
        lines.append(f"//!SAVE AM{index}")
        for dim, planes, axis in [("WIDTH", 1, "w"), ("HEIGHT", 8, "h")]:
            size = f"HOOKED.{axis}"
            if packed:
                size += f" HOOKED.{axis} 2 % + 2 /"
            lines.append(f"//!{dim} {size} {planes} *")
    lines.extend(
        [
            "//!COMPONENTS 4",
            "//!COMPUTE 8 8",
            "void hook() {",
            "    ivec2 outPos = ivec2(gl_GlobalInvocationID.xy);",
            "    ivec2 src = ivec2(HOOKED_size);",
            f"    ivec2 size = (src + {step - 1}) / {step};",
        ]
    )
    if tail:
        limit = "src" if scale == 1 else "src * 2"
        lines += [
            f"    if (any(greaterThanEqual(outPos, {limit}))) return;",
            f"    ivec2 p = outPos / {shuffle};",
            f"    int group = (outPos.y % {shuffle}) * {shuffle} + outPos.x % {shuffle};",
        ]
    else:
        lines += [
            "    if (outPos.x >= size.x || outPos.y >= size.y*8) return;",
            "    int group = outPos.y / size.y;",
            "    ivec2 p = ivec2(outPos.x, outPos.y % size.y);",
        ]
    lines += [
        f"    vec4 sum = texelFetch({weights}, ivec2(0, group), 0);",
        f"    for (int tap = 0; tap < {k * k}; ++tap) {{",
        f"        ivec2 q = p + ivec2(tap % {k}, tap / {k}) - {k // 2};",
        "        if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size))) continue;",
        f"        int base = 1 + tap * {conv.in_channels};",
    ]
    if not index:
        lines += [
            f"        for (int phase = 0; phase < {step * step}; ++phase) {{",
            f"            ivec2 pixel = q*{step} + ivec2(phase % {step}, phase / {step});",
            "            vec3 rgb = texelFetch(HOOKED_raw, min(pixel, src-1), 0).rgb * HOOKED_mul;",
        ]
        if scale == 2:
            lines.append("            rgb = clamp(rgb, 0.0, 1.0);")
        for c in range(3):
            lines.append(
                f"            sum += rgb[{c}] * texelFetch({weights}, ivec2(base+phase+{c * step * step}, group), 0);"
            )
    else:
        lines += [
            "        for (int block = 0; block < 8; ++block) {",
            f"            vec4 value = texelFetch({prev}_raw, q + ivec2(0, block*size.y), 0);",
        ]
        for c in range(4):
            lines.append(
                f"            sum += value[{c}] * texelFetch({weights}, ivec2(base+block*4+{c}, group), 0);"
            )
    lines += ["        }", "    }"]
    if tail and scale == 2:
        lines += [
            "    vec2 pos = (vec2(outPos) + 0.5) * 0.5 - 0.5;",
            "    vec2 f = fract(pos);",
            "    ivec2 p0 = ivec2(floor(pos));",
            "    ivec2 hi = min(p0 + 1, src - 1);",
            "    ivec2 lo = max(p0, ivec2(0));",
            "    vec4 tl = clamp(texelFetch(HOOKED_raw, lo, 0) * HOOKED_mul, 0.0, 1.0);",
            "    vec4 tr = clamp(texelFetch(HOOKED_raw, ivec2(hi.x,lo.y), 0) * HOOKED_mul, 0.0, 1.0);",
            "    vec4 bl = clamp(texelFetch(HOOKED_raw, ivec2(lo.x,hi.y), 0) * HOOKED_mul, 0.0, 1.0);",
            "    vec4 br = clamp(texelFetch(HOOKED_raw, hi, 0) * HOOKED_mul, 0.0, 1.0);",
            "    vec4 original = mix(mix(tl,tr,f.x),mix(bl,br,f.x),f.y);",
            "    vec4 result = vec4(clamp(original.rgb + sum.rgb, 0.0, 1.0), original.a);",
        ]
    elif tail:
        lines += [
            "    vec4 original = texelFetch(HOOKED_raw, outPos, 0) * HOOKED_mul;",
            "    vec4 result = vec4(original.rgb + sum.rgb, original.a);",
        ]
    elif gate:
        lines.append(
            f"    vec4 result = texelFetch({prev}_raw, outPos, 0) * (1.0 + tanh(sum));"
        )
    else:
        lines.append("    vec4 result = max(sum, vec4(0));")
    lines += ["    imageStore(out_image, outPos, result);", "}", ""]
    return weight_texture(conv, weights, tail), "\n".join(lines)


def shader(model):
    layers = [
        layer for layer in model.deploy().layers if not isinstance(layer, nn.ReLU)
    ]
    stages = [
        stage(layer, i, i == len(layers) - 1, model.packed, getattr(model, "scale", 1))
        for i, layer in enumerate(layers)
    ]
    return "".join(texture for texture, _ in stages) + "\n".join(
        code for _, code in stages
    )


DEPLOY_MODELS = {"fast": "Fast-x1", "sr-a": "Fast-x2", "sr-b": "Quality-x2"}


def deployment_shader(model, *, target="radv"):
    """Emit a deployment kernel from the CPU EMA, retaining the x2 edge guard."""
    from . import sr_channels

    if target not in ("unrolled", "radv"):
        raise ValueError(f"Unknown deployment target: {target}")
    if model.variant not in DEPLOY_MODELS:
        raise ValueError(f"Unsupported deployment variant: {model.variant}")
    # Fuse on CPU, just like a reloaded EMA. Never move the training module.
    if next(model.parameters()).device.type != "cpu":
        model = deepcopy(model).cpu()
    if model.variant == "fast":
        text = shader(model)
    else:
        from .sr_guard import Guard, guarded_shader

        text = guarded_shader(Guard(model))
    return sr_channels.from_ema(
        text.encode("ascii"), DEPLOY_MODELS[model.variant], compact=target == "radv"
    ).decode("ascii")


def write_radv(model, path):
    """Write the optimized sibling separately from existing reference shaders."""
    out = path.with_suffix(".radv.glsl")
    out.write_bytes(deployment_shader(model).encode("ascii"))
    return out


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    variant = checkpoint["config"]["variant"]
    model = SuperResolution(variant) if variant in SR_VARIANTS else AniMender(variant)
    model.load_state_dict(checkpoint["ema"])
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--target",
        choices=("reference", "radv", "unrolled"),
        default="reference",
        help="Original training reference, compact RADV kernel or unrolled kernel",
    )
    args = parser.parse_args()
    if args.output.exists() and args.output.samefile(args.checkpoint):
        parser.error("Output must differ from the checkpoint")
    model = load_model(args.checkpoint)
    text = (
        shader(model)
        if args.target == "reference"
        else deployment_shader(model, target=args.target)
    )
    args.output.write_bytes(text.encode("ascii"))


if __name__ == "__main__":
    main()
