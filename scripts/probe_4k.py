"""CPU checks for the proposed AniMender 1080p -> 2160p paths.

Run from the repository root with python -m scripts.probe_4k.
No weights are loaded. Counts are for folded convolutions, not GPU timings.
"""

import torch
from torch import nn
from torch.nn import functional as F

from animender.export import weight_texture
from animender.model import AniMender


@torch.inference_mode()
def probe(name, pack, shuffle, kernel, target_height=2160):
    height, width = 1080, 1920
    h, w = height // pack, width // pack
    out_h, out_w = h * shuffle, w * shuffle
    assert (out_h, out_w) == (target_height, target_height * 16 // 9)
    cin, cout = 3 * pack**2, 3 * shuffle**2
    trunk = AniMender("fast").deploy().layers[2:-1]
    assert sum(isinstance(layer, nn.Conv2d) for layer in trunk) == 6
    tail = nn.Conv2d(32, cout, kernel, padding=kernel // 2)
    model = nn.Sequential(nn.Conv2d(cin, 32, 3, padding=1), nn.ReLU(), trunk, tail)
    mac = h * w * sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Conv2d))
    params = sum(p.numel() for p in model.parameters())

    # Check full-frame integer phase order independently of the convolution.
    src = torch.arange(height * width, dtype=torch.float32).view(1, 1, height, width)
    packed = F.pixel_unshuffle(src, pack)
    for i in range(pack**2):
        y, x = divmod(i, pack)
        assert torch.equal(packed[:, i:i+1], src[:, :, y::pack, x::pack])
    tags = torch.arange(shuffle**2, dtype=torch.float32).view(1, -1, 1, 1)
    result = F.pixel_shuffle(tags.expand(1, -1, h, w), shuffle)
    assert result.shape[-2:] == (out_h, out_w)
    for i in range(shuffle**2):
        y, x = divmod(i, shuffle)
        assert (result[:, :, y::shuffle, x::shuffle] == i).all()

    # Verify the current exporter's RGB-to-RGBA coefficient order on a tiny patch.
    sample = torch.randn(1, 3, 48, 64)
    features = model[:-1](F.pixel_unshuffle(sample, pack))
    residual = F.pixel_shuffle(tail(features), shuffle)
    base = F.interpolate(sample, scale_factor=shuffle / pack, mode="bilinear",
                         align_corners=False)
    assert residual.shape == base.shape and torch.isfinite(residual + base).all()
    tail.weight.zero_()
    tail.bias.copy_(torch.arange(cout))
    line = weight_texture(tail, "test", True).splitlines()[4]
    texture = torch.frombuffer(bytearray.fromhex(line), dtype=torch.float16)
    bias = texture.view(shuffle**2, 1 + 32 * kernel**2, 4)[:, 0]
    assert (bias[:, 3] == 0).all()
    residual = F.pixel_shuffle(tail(features), shuffle)
    for i in range(shuffle**2):
        y, x = divmod(i, shuffle)
        assert (residual[:, :, y::shuffle, x::shuffle] == bias[i, :3].view(1, 3, 1, 1)).all()
    tail.bias.zero_()
    assert torch.equal(base + F.pixel_shuffle(tail(features), shuffle), base)
    print(f"{name}: {w}x{h} -> {out_w}x{out_h}, {params} params, "
          f"{mac / 1e9:.5f} GMAC/frame, {shuffle**2} phases OK")


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(2)
    probe("Restore x1", 2, 2, 3, 1080)
    probe("A", 2, 4, 1)
    probe("B", 2, 4, 3)
    probe("C", 1, 2, 3)
