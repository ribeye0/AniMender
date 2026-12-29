"""Opt-in SR-A, SR-B and N32 inference with replicated context and low-contrast attenuation."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .export import load_model, shader
from .sr_evaluate import luma
from . import sr_phases

# The packed heads keep eight packed pixels of context per side.
# N32 uses the same radius at native resolution.
RADIUS = 8
HALO = 2 * RADIUS
FLOOR = 0.52
FADE = 8
MODES = ("halo", "rgb", "luma", "edge")
LOW, HIGH = 4.0, 12.0


def strength(x):
    """One factor for all four phases of a source pixel, in normalized RGB."""
    y = luma(x)
    span = F.max_pool2d(y, 3, 1, 1) + F.max_pool2d(-y, 3, 1, 1)
    t = ((span * 255 - LOW) / (HIGH - LOW)).clamp(0, 1)
    gain = FLOOR + (1 - FLOOR) * t.square() * (3 - 2 * t)
    return F.interpolate(gain, scale_factor=2, mode="nearest")


def attenuate(x, prediction, base, mode):
    gain = strength(x)
    residual = prediction - base
    if mode == "rgb":
        return base + gain * residual
    if mode not in ("luma", "edge"):
        raise ValueError("unknown attenuation")
    # Equal RGB offsets preserve Cb and Cr until the display clamp.
    adjusted = prediction + (gain - 1) * luma(residual)
    if mode == "luma":
        return adjusted

    def distance(size):
        p = torch.arange(size, device=x.device)
        return torch.minimum(p, size - 1 - p)

    h, w = adjusted.shape[-2:]
    t = (torch.minimum(distance(h)[:, None], distance(w)) / FADE).clamp_max(1)
    factor = t.square() * (3 - 2 * t)
    return torch.lerp(base, adjusted, factor.to(base.dtype))


class Guard(nn.Module):
    def __init__(self, model, *, mode="edge"):
        super().__init__()
        if model.variant not in ("sr-a", "sr-b", "n32"):
            raise ValueError("requires SR-A, SR-B or N32")
        self.model = model
        self.packed = model.packed
        self.shuffle = model.shuffle
        self.halo = HALO if self.packed else sr_phases.RADIUS
        # Width and stacked plane height for the 1080p profiling fixture.
        self.grid = "976x4448" if self.packed else f"{1920+2*self.halo}x{(1080+2*self.halo)*8}"
        if mode not in MODES:
            raise ValueError("unknown guard mode")
        self.mode = mode

    def deploy(self):
        return Guard(self.model.deploy(), mode=self.mode).eval()

    def forward(self, x):
        edge = 2 * self.halo
        wide = self.model(F.pad(x, (self.halo,) * 4, mode="replicate"))
        out = wide[..., edge:-edge, edge:-edge]
        if self.mode == "halo":
            return out
        base = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return attenuate(x, out, base, self.mode)


def guarded_shader(guard):
    """Reuse the frozen P11 emitter, rejecting changes to its geometry."""
    text = shader(guard.model)

    def edit(old, new, n):
        nonlocal text
        if text.count(old) != n:
            raise ValueError("unexpected SR template: " + old)
        text = text.replace(old, new)

    if guard.model.variant == "n32":
        for axis, planes in [("w", 1), ("h", 8)]:
            size = f"HOOKED.{axis}"
            edit(f"{size} {planes} *", f"{size} {2 * guard.halo} + {planes} *", 7)
        edit("size = (src + 0) / 1;", f"size = src + ivec2({2 * guard.halo});", 8)
        edit("p = outPos / 2;", f"p = outPos / 2 + ivec2({guard.halo});", 1)
    else:
        for axis, planes in [("w", 1), ("h", 8)]:
            size = f"HOOKED.{axis} HOOKED.{axis} 2 % + 2 /"
            edit(f"{size} {planes} *", f"{size} {2 * RADIUS} + {planes} *", 7)
        edit("size = (src + 1) / 2;", f"size = (src + 1) / 2 + ivec2({2 * RADIUS});", 8)
        edit("p = outPos / 4;", f"p = outPos / 4 + ivec2({RADIUS});", 1)
    edit("min(pixel, src-1)", f"clamp(pixel - ivec2({guard.halo}), ivec2(0), src-1)", 1)
    if guard.mode != "halo":
        insert = f"""    float ymin = 1.0, ymax = 0.0;
    for (int j = 0; j < 9; ++j) {{
        ivec2 xy = clamp(outPos/2 + ivec2(j%3, j/3) - 1, ivec2(0), src-1);
        vec3 rawRGB = texelFetch(HOOKED_raw, xy, 0).rgb * HOOKED_mul;
        float lum = dot(clamp(rawRGB, 0.0, 1.0), vec3(0.2126,0.7152,0.0722));
        ymin = min(ymin, lum);
        ymax = max(ymax, lum);
    }}
    float gain = mix({FLOOR}, 1.0, smoothstep({LOW}, {HIGH}, 255.0 * (ymax - ymin)));
"""
        if guard.mode == "rgb":
            insert += "    sum.rgb *= gain;\n"
        else:
            insert += "    sum.rgb += vec3((gain-1.0)*dot(sum.rgb,vec3(0.2126,0.7152,0.0722)));\n"
        if guard.mode == "edge":
            insert += f"""    ivec2 dist = min(outPos, src * 2 - 1 - outPos);
    sum.rgb *= smoothstep(0.0, {FADE}.0, float(min(dist.x, dist.y)));
"""
        edit(
            "    vec4 result = vec4(clamp(", insert + "    vec4 result = vec4(clamp(", 1
        )
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=MODES, default="edge")
    args = parser.parse_args()
    args.output.write_text(
        guarded_shader(Guard(load_model(args.checkpoint), mode=args.mode))
    )
