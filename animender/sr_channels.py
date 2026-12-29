"""Deployment shader export. Accumulate all 32 channels at one spatial position."""

import hashlib
import re
import struct

from . import sr_fast, sr_phases

BASE_SHA256 = "8220161c4f42f4672949cf5d62be162544867c6b966110ff07eec957973c6419"
QUALITY_SHA256 = "e99c7c043efbe0e3dfba71d7f1fd8d4b6c0331d409a3190a399191641e4da2ec"
RESTORE_SHA256 = "bc1c592723d116217d8350a4950b61411a0d0980acf11fb03e1581fc6044b22b"
MODELS = {
    "Fast-x2": BASE_SHA256,
    "Quality-x2": QUALITY_SHA256,
    "Restore-x1": RESTORE_SHA256,
}

# Use the same integer comparisons as mpv Auto, including the exact 1.3x boundary.
RESTORE_WHEN = "HOOKED.h 360 < !"
SR_WHEN = (
    RESTORE_WHEN + " OUTPUT.w 10 * HOOKED.w 13 * < ! *"
    " OUTPUT.h 10 * HOOKED.h 13 * < ! *"
)
_REFERENCE_WHEN = (
    b"HOOKED.w 1920 = HOOKED.h 1080 = * OUTPUT.w 2496 < ! * OUTPUT.h 1404 < ! *"
)

GROUPS = 8
TILE = (8, 8)


def buffer(index, rows, raw):
    """Transpose group-major RGBA16F into feature-major std140 vec4.

    Binary16 weights extend exactly to binary32. The shader reads neighboring
    output groups for each input component. The first eight vectors are biases.
    """
    vectors = list(struct.iter_unpack("<4e", bytes.fromhex(raw)))
    if len(vectors) != rows * GROUPS:
        raise ValueError("weight shape mismatch")
    payload = b"".join(
        struct.pack("<4f", *vectors[group * rows + row])
        for row in range(rows)
        for group in range(GROUPS)
    )
    return f"//!BUFFER AMW{index}\n//!VAR vec4 coeff{index}[{len(vectors)}]\n{payload.hex()}\n\n"


def _stem_fetch(xy, restore, native=False):
    if restore:
        return f"texelFetch(HOOKED_raw, min({xy}, ivec2(HOOKED_size) - 1), 0).rgb * HOOKED_mul"
    halo = sr_phases.RADIUS if native else 16
    return f"clamp(texelFetch(HOOKED_raw, clamp({xy} - {halo}, ivec2(0), ivec2(HOOKED_size) - 1), 0).rgb * HOOKED_mul, 0.0, 1.0)"


def _compact_tap(index, restore):
    """Keep eight accumulators but let the driver unroll the input groups."""
    if index == 0:
        xy = "2 * q + ivec2(b % 2, b / 2)"
        value = _stem_fetch(xy, restore)
        yield "        for (int b = 0; b < 4; ++b) {"
        yield f"            vec3 v = {value};"
        for j in range(GROUPS):
            for c in range(3):
                yield f"            s{j} += v[{c}] * coeff0[tap * 96 + b * 8 + {8 + 32 * c + j}];"
    else:
        yield "        for (int b = 0; b < 8; ++b) {"
        yield f"            vec4 v = texelFetch(AM{index - 1}_raw, q + ivec2(0, b * size.y), 0);"
        yield "            for (int c = 0; c < 4; ++c) {"
        for j in range(GROUPS):
            yield f"                s{j} += v[c] * coeff{index}[tap * 256 + b * 32 + c * 8 + {8 + j}];"
        yield "            }"
    yield "        }"


def convolution(index, restore, *, compact=False, native=False):
    """The spatial grid covers one plane. Each lane writes eight packed planes."""
    w, h = TILE
    stem = index == 0
    phases = 1 if native else 4
    channels = 3 * phases if stem else 32
    size = "(ivec2(HOOKED_size) + 1) / 2"
    if native:
        size = f"ivec2(HOOKED_size) + ivec2({2 * sr_phases.RADIUS})"
    elif not restore:
        size += " + ivec2(16)"
    lines = [
        f"//!COMPUTE {w} {h * GROUPS} {w} {h}",
        "void hook() {",
        "    ivec2 p = ivec2(gl_GlobalInvocationID.xy);",
        f"    ivec2 size = {size};",
        "    if (any(greaterThanEqual(p, size))) return;",
    ]
    for j in range(GROUPS):
        lines.append(f"    vec4 s{j} = coeff{index}[{j}];")
    lines += [
        "    for (int tap = 0; tap < 9; ++tap) {",
        "        ivec2 q = p + ivec2(tap % 3, tap / 3) - 1;",
        "        if (any(greaterThanEqual(uvec2(q), uvec2(size)))) continue;",
    ]
    if compact and not (stem and native):
        lines.extend(_compact_tap(index, restore))
    else:
        # Preserve v1's tap, phase/block and channel order for each accumulator.
        # Expanding the small inner loop is critical on the tested NVIDIA driver.
        for block in range(phases if stem else GROUPS):
            if stem:
                xy = "q" if native else f"2 * q + ivec2({block % 2}, {block // 2})"
                lines.append(f"        vec3 v{block} = {_stem_fetch(xy, restore, native)};")
            else:
                lines.append(
                    f"        vec4 v{block} = texelFetch(AM{index - 1}_raw, q + ivec2(0, {block} * size.y), 0);"
                )
            for j in range(GROUPS):
                for c in range(3 if stem else 4):
                    feature = block + phases * c if stem else block * 4 + c
                    offset = (1 + feature) * GROUPS + j
                    pitch = channels * GROUPS
                    lines.append(
                        f"        s{j} += v{block}[{c}] * coeff{index}[tap * {pitch} + {offset}];"
                    )
    lines.append("    }")
    for j in range(GROUPS):
        lines.append(
            f"    imageStore(out_image, p + ivec2(0, {j} * size.y), max(s{j}, vec4(0)));"
        )
    return "\n".join(lines + ["}", ""])


def optimize(source, model, *, compact=False):
    """Convert only verified reference shaders from aad9a21, never another deployment export."""
    if hashlib.sha256(source).hexdigest() != MODELS.get(model):
        raise ValueError(f"Expected the unmodified reference (aad9a21) {model} shader")
    return from_ema(source, model, compact=compact)


# SHA-256 of each reference exporter output with only FP16 payload lines
# removed. Geometry, padding, scale guards and output math remain locked.
_TEMPLATES = {
    "n32": "95986912697077ceb4cc1254382d197d9fa26079c48e9a694db2366aed165a3b",
    "Restore-x1": "66351eb56747864b27b4879b3ad4598cdfdad56d6a7b4fbb9611a8d7a810a001",
    "Fast-x2": "0a498a91b90580ee533007172f8debe12a77f48890d5736499226363c30d1104",
    "Quality-x2": "8a132ca7f4f69484ba2143e678ce94aab1a93293fed601216a8f627a84a1e4b3",
}
_PAYLOAD = re.compile(rb"(?m)^[0-9a-f]{1000,}$")


def from_ema(source, model, *, compact=True):
    """Specialize a freshly emitted reference shader without stock weights."""
    # Migrate the authenticated legacy template before checking the current layout.
    if model != "Restore-x1" and hashlib.sha256(source).hexdigest() == MODELS.get(model):
        source = source.replace(_REFERENCE_WHEN, SR_WHEN.encode("ascii"))
    layout = _PAYLOAD.sub(b"", source)
    if hashlib.sha256(layout).hexdigest() != _TEMPLATES.get(model):
        raise ValueError("Unexpected EMA shader template")
    # Each RGBA16F texel takes 16 hex digits. Include the output texture,
    # which is used directly rather than passed through buffer().
    shapes = re.findall(rb"(?m)^//!SIZE (\d+) (\d+)$", layout)
    lengths = [16 * int(w) * int(h) for w, h in shapes]
    payloads = _PAYLOAD.findall(source)
    if list(map(len, payloads)) != lengths:
        raise ValueError("Unexpected EMA weight dimensions")
    for payload in payloads:
        words = struct.iter_unpack("<H", bytes.fromhex(payload.decode("ascii")))
        if any((word & 0x7C00) == 0x7C00 for word, in words):
            raise ValueError("Non-finite FP16 weights")
    return _emit(source, model, compact)


def _expand(text, var, expected):
    """Expand channel loops only. Keep the tap order and spatial loop intact."""
    pattern = rf"^( +)for \(int {var} = 0; {var} < (\d+); \+\+{var}\) {{\n(.*?)^\1}}"

    def emit(match):
        indent, count, body = match.groups()
        return "\n".join(
            indent + "{\n" + re.sub(rf"\b{var}\b", str(i), body) + indent + "}"
            for i in range(int(count))
        )

    result, count = re.subn(pattern, emit, text, flags=re.S | re.M)
    if count != expected:
        raise ValueError(f"Unexpected {var} loop count")
    return result


def _emit(source, model, compact):
    native = model == "n32"
    header, *stages = source.decode("ascii").split("//!HOOK MAIN")
    if model == "Restore-x1":
        stages = ["\n//!WHEN " + RESTORE_WHEN + stage for stage in stages]
    for i in range(7):
        rows = (28 if native else 109) if i == 0 else 289
        pattern = rf"//!TEXTURE AMW{i}\n//!SIZE {rows} 8\n//!FORMAT rgba16hf\n//!FILTER NEAREST\n([0-9a-f]+)\n\n"
        header, n = re.subn(
            pattern, lambda m, i=i, rows=rows: buffer(i, rows, m[1]), header
        )
        if n != 1:
            raise ValueError("unexpected texture declaration")
        stages[i] = stages[i].split("//!COMPUTE", 1)[0] + convolution(
            i, model == "Restore-x1", compact=compact or model in ("Restore-x1", "Fast-x2"), native=native
        )
    if native:
        header, stages[7] = sr_phases.specialize(header, stages[7])
    elif model == "Restore-x1":
        header = sr_phases.pack_head(header)
        stages[7] = stages[7].split("//!COMPUTE", 1)[0] + sr_phases.RESTORE_HEAD
    elif model == "Quality-x2":
        stages[7] = sr_fast.output_stage(stages[7], restore=False)
    text = "//!HOOK MAIN".join([header, *stages])
    if not compact and model in ("Restore-x1", "Fast-x2"):
        text = _expand(_expand(text, "c", 6), "b", 7)
    return text.encode("ascii")
