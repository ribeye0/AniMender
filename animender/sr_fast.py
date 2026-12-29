"""Generate the tiled 3x3 reconstruction head for deployment shaders.

A workgroup shares the weights for one subpixel phase. The 1x1 Fast x2
head is already cheaper in its original form and never calls this code.
"""

ROWS = 4
LANES = 64
WEIGHT_COUNT = 1 + 9 * 32


def output_stage(stage, *, restore, native=False):
    """Preserve the original color and residual math after the convolution."""
    directives, _ = stage.split("//!COMPUTE", 1)
    marker = "    vec4 original" if restore else "    vec2 pos"
    finish = (
        "void finishPixel(ivec2 outPos, vec4 sum) {\n"
        "    ivec2 src = ivec2(HOOKED_size);\n" + stage[stage.index(marker):].rstrip()
    )
    lines = [
        f"//!COMPUTE {LANES} {ROWS} {LANES} 1",
        f"shared vec4 weights[{WEIGHT_COUNT}];",
        finish,
    ]
    body = stage.split("ivec2 outPos = ivec2(gl_GlobalInvocationID.xy);", 1)[1]
    lines.append("void scalarPixel(ivec2 outPos) {" + body.rstrip())
    # A whole workgroup produces one subpixel phase. Adjacent tiles
    # interleave their writes at stride 2 (Fast x1 or N32) or 4 (SR-B).
    stride = 2 if restore or native else 4
    lines += [
        "void hook() {",
        "    ivec2 tile = ivec2(gl_WorkGroupID.xy);",
        f"    ivec2 phase = tile % {stride};",
        f"    ivec2 p = tile / {stride} * ivec2({LANES}, {ROWS}) + ivec2(gl_LocalInvocationIndex, 0);",
        f"    ivec2 outPos = p * {stride} + phase;",
        f"    int group = phase.y * {stride} + phase.x;",
    ]
    if restore:
        lines.append("    ivec2 size = (ivec2(HOOKED_size) + 1) / 2;")
    elif native:
        lines += ["    p += 16;", "    ivec2 size = ivec2(HOOKED_size) + ivec2(32);"]
    else:
        lines += ["    p += 8;", "    ivec2 size = (ivec2(HOOKED_size) + 1) / 2 + ivec2(16);"]
    # All lanes must help populate shared memory before any lane returns.
    lines += [
        f"    for (int k = int(gl_LocalInvocationIndex); k < {WEIGHT_COUNT}; k += {LANES})",
        f"        weights[k] = texelFetch(AMW7, ivec2(k, group), 0);",
        "    barrier();",
    ]
    # Only complete phase groups can use interleaved writes. Partial
    # tiles need scalar writes even when just one dimension is odd.
    # Map those workgroups contiguously after the shared-memory barrier.
    if restore:
        fallback = f"any(notEqual(ivec2(HOOKED_size) % ivec2({LANES * 2}, {ROWS * 2}), ivec2(0)))"
    elif native:
        fallback = f"any(greaterThanEqual(tile / 2, ivec2(HOOKED_size) / ivec2({LANES}, {ROWS})))"
    else:
        fallback = (
            "any(greaterThanEqual(tile / 4, "
            f"ivec2(HOOKED_size) / ivec2({LANES * 2}, {ROWS * 2})))"
        )
    lines += [
        f"    if ({fallback}) {{",
        f"        ivec2 origin = ivec2(gl_GlobalInvocationID.xy) * ivec2(1, {ROWS});",
        f"        for (int r = 0; r < {ROWS}; ++r) scalarPixel(origin + ivec2(0, r));",
        "        return;",
        "    }",
    ]
    lines.append("    vec4 bias = weights[0];")
    lines += [f"    vec4 sum{r} = bias;" for r in range(ROWS)]
    lines += [
        "    for (int tap = 0; tap < 9; ++tap) {",
        "        ivec2 q = p + ivec2(tap % 3, tap / 3) - 1;",
    ]
    # Both Quality heads have a feature halo. Fast x1 needs explicit bounds.
    for r in range(ROWS):
        lines.append(f"        ivec2 xy{r} = q + ivec2(0, {r});")
        if restore:
            lines += [
                f"        bool valid{r} = all(lessThan(uvec2(xy{r}), uvec2(size)));",
                f"        xy{r} = clamp(xy{r}, ivec2(0), size - 1);",
            ]
    lines += [
        "        for (int block = 0; block < 8; ++block) {",
        "            int base = 1 + tap * 32 + block * 4;",
    ]
    for k in range(4):
        lines.append(f"            vec4 w{k} = weights[base + {k}];")
    for r in range(ROWS):
        lines.append(
            f"            vec4 v{r} = texelFetch(AM6_raw, xy{r} + ivec2(0, block * size.y), 0);"
        )
        if restore:
            lines.append(f"            if (!valid{r}) v{r} = vec4(0);")
        for k in range(4):
            lines.append(f"            sum{r} += v{r}[{k}] * w{k};")
    lines += ["        }", "    }"]
    for r in range(ROWS):
        lines.append(f"    finishPixel(outPos + ivec2(0, {stride * r}), sum{r});")
    return directives + "\n".join(lines + ["}", ""])
