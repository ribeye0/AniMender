"""Emit the native-grid Quality x2 head. One invocation owns a 2x2 output."""

import re
import struct

# Seven 3x3 feature layers and one 3x3 reconstruction layer.
RADIUS = 8


def phase_buffer(raw):
    """Transpose phase-major FP16 RGBA to RGB vectors of four phases each."""
    texels = list(struct.iter_unpack("<4e", bytes.fromhex(raw)))
    if len(texels) != 4 * 289 or any(t[3] for t in texels):
        raise ValueError("Expected four RGB phases with zero padding")
    result = b"".join(
        struct.pack("<4f", *(texels[phase * 289 + row][c] for phase in range(4)))
        for row in range(289)
        for c in range(3)
    )
    return f"//!BUFFER AMW7\n//!VAR vec4 phaseWeight[867]\n{result.hex()}\n\n"


def specialize(header, stage):
    pattern = r"//!TEXTURE AMW7\n//!SIZE 289 4\n//!FORMAT rgba16hf\n//!FILTER NEAREST\n([0-9a-f]+)\n\n"
    header, count = re.subn(pattern, lambda m: phase_buffer(m[1]), header)
    if count != 1:
        raise ValueError("Unexpected N32 head texture")
    directives, body = stage.split("//!COMPUTE", 1)
    # Reuse the exact bilinear, low-contrast and border math from the reference.
    finish = (
        "void finishPixel(ivec2 outPos, vec4 sum) {\n"
        "    ivec2 src = ivec2(HOOKED_size);\n" + body[body.index("    vec2 pos"):].rstrip() + "\n"
    )
    lines = [
        "//!COMPUTE 16 16 8 8", finish, "void hook() {",
        "    ivec2 s = ivec2(gl_GlobalInvocationID.xy);",
        "    ivec2 src = ivec2(HOOKED_size);",
        "    if (any(greaterThanEqual(s,src))) return;",
        "    vec4 red=phaseWeight[0], green=phaseWeight[1], blue=phaseWeight[2];",
        "    for (int tap=0;tap<9;++tap) {",
        f"        ivec2 q=s+{RADIUS - 1}+ivec2(tap%3,tap/3);",
    ]
    # Read each feature vector once. Preserve the reference accumulation order.
    lines += [
        "        for (int block=0;block<8;++block) {",
        f"        vec4 vblock=texelFetch(AM6_raw,q+ivec2(0,block*(src.y+{2 * RADIUS})),0);",
    ]
    for c in range(4):
        for j, channel in enumerate(("red", "green", "blue")):
            index = f"tap*96+block*12+{3 + 3 * c + j}"
            lines.append(f"        {channel}+=vblock[{c}]*phaseWeight[{index}];")
    lines += ["        }", "    }"]
    for i in range(4):
        lines.append(
            f"    finishPixel(s*2+ivec2({i % 2},{i // 2}),vec4(red[{i}],green[{i}],blue[{i}],0.0));"
        )
    return header, directives + "\n".join(lines + ["}", ""])
