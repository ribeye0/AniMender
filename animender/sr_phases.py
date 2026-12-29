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


def pack_head(header):
    pattern = r"//!TEXTURE AMW7\n//!SIZE 289 4\n//!FORMAT rgba16hf\n//!FILTER NEAREST\n([0-9a-f]+)\n\n"
    header, count = re.subn(pattern, lambda m: phase_buffer(m[1]), header)
    if count != 1:
        raise ValueError("Unexpected four-phase head texture")
    return header


def specialize(header, stage):
    header = pack_head(header)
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


# Restore emits four native pixels per packed cell. Clip the full correction
# first so a saturated output still stays halfway to the original color.
RESTORE_HEAD = """//!COMPUTE 16 16 8 8
void finishPixel(ivec2 outPos, vec4 sum) {
    ivec2 src = ivec2(HOOKED_size);
    if (any(greaterThanEqual(outPos,src))) return;
    vec4 original = texelFetch(HOOKED_raw, outPos, 0) * HOOKED_mul;
    vec4 result = vec4(mix(original.rgb, clamp(original.rgb + sum.rgb, 0.0, 1.0), 0.5), original.a);
    imageStore(out_image, outPos, result);
}

void hook() {
    ivec2 src=ivec2(HOOKED_size);
    ivec2 grid=(src+1)/2;
    ivec2 s=ivec2(gl_GlobalInvocationID.xy);
    int a=0;
    if(any(greaterThanEqual(s,grid)))return;
    int base=a*867;
    vec4 y00=phaseWeight[base+0];
    vec4 y01=phaseWeight[base+1];
    vec4 y02=phaseWeight[base+2];
    for(int j=0;j<9;++j){
    ivec2 q=s+-1+ivec2(j%3,j/3);
    if(any(lessThan(q,ivec2(0)))||any(greaterThanEqual(q,grid)))continue;
    for(int k=0;k<8;++k){
    vec4 v=texelFetch(AM6_raw,q+ivec2(0,k*(grid.y+0)),0);
    int i=base+3+j*96+k*12;
    y00+=v[0]*phaseWeight[i+0];
    y01+=v[0]*phaseWeight[i+1];
    y02+=v[0]*phaseWeight[i+2];
    y00+=v[1]*phaseWeight[i+3];
    y01+=v[1]*phaseWeight[i+4];
    y02+=v[1]*phaseWeight[i+5];
    y00+=v[2]*phaseWeight[i+6];
    y01+=v[2]*phaseWeight[i+7];
    y02+=v[2]*phaseWeight[i+8];
    y00+=v[3]*phaseWeight[i+9];
    y01+=v[3]*phaseWeight[i+10];
    y02+=v[3]*phaseWeight[i+11];
    }}
    finishPixel(s*2+ivec2(0,0),vec4(y00[0],y01[0],y02[0],0.0));
    finishPixel(s*2+ivec2(1,0),vec4(y00[1],y01[1],y02[1],0.0));
    finishPixel(s*2+ivec2(0,1),vec4(y00[2],y01[2],y02[2],0.0));
    finishPixel(s*2+ivec2(1,1),vec4(y00[3],y01[3],y02[3],0.0));
}
"""
