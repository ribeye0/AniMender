"""Training and fused inference networks share the same RGB residual interface."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ("baseline", "rep", "fast", "quality")


class EdgeRepConv(nn.Module):
    """Independent trainable edge projections with a single deployable kernel."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.projections = nn.Parameter(torch.empty(3, channels, channels))
        nn.init.normal_(self.projections, std=0.005)
        sobel = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        laplace = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
        self.register_buffer("edges", torch.stack([sobel, sobel.T, laplace]))
        self.register_buffer(
            "identity", F.pad(torch.eye(channels)[:, :, None, None], (1, 1, 1, 1))
        )

    def kernel(self):
        # Bias-free 1x1 projections commute with zero padding. Apply the
        # linear branches in kernel space, avoiding three full feature maps.
        edge = (self.projections[..., None, None] * self.edges[:, None, None]).sum(0)
        return self.conv.weight + edge + self.identity

    def forward(self, x):
        return F.conv2d(x, self.kernel(), self.conv.bias, padding=1)

    @torch.no_grad()
    def fuse(self):
        conv = deepcopy(self.conv)
        conv.weight.copy_(self.kernel())
        return conv


class ChannelGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.project = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, x):
        return x * (1 + torch.tanh(self.project(x)))


class AniMender(nn.Module):
    def __init__(self, variant="fast"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown architecture: {variant}")
        self.variant = variant
        self.packed = variant in ("fast", "quality")
        rgb_channels = 12 if self.packed else 3
        layers = [nn.Conv2d(rgb_channels, 32, 3, padding=1), nn.ReLU()]
        for index in range(6):
            conv = (
                nn.Conv2d(32, 32, 3, padding=1)
                if variant == "baseline"
                else EdgeRepConv(32)
            )
            layers.extend([conv, nn.ReLU()])
            if variant == "quality" and index % 2:
                layers.append(ChannelGate(32))
        tail = nn.Conv2d(32, rgb_channels, 3, padding=1)
        nn.init.normal_(tail.weight, std=0.0005)
        nn.init.zeros_(tail.bias)
        self.layers = nn.Sequential(*layers, tail)

    def forward(self, x):
        height, width = x.shape[-2:]
        if not self.packed:
            return x + self.layers(x)
        padded = F.pad(x, (0, width % 2, 0, height % 2), mode="replicate")
        features = self.layers(F.pixel_unshuffle(padded, 2))
        return x + F.pixel_shuffle(features, 2)[..., :height, :width]

    def deploy(self):
        model = deepcopy(self).eval()
        for i, layer in enumerate(model.layers):
            if isinstance(layer, EdgeRepConv):
                model.layers[i] = layer.fuse()
        return model


SR_VARIANTS = {"sr-a": (2, 1), "sr-b": (2, 3), "sr-c": (1, 3)}


class SuperResolution(AniMender):
    """Single-frame RGB x2. Keep the residual unclamped during training."""

    scale = 2

    def __init__(self, variant="sr-a"):
        nn.Module.__init__(self)
        if variant not in SR_VARIANTS:
            raise ValueError(f"Unknown SR architecture: {variant}")
        self.variant = variant
        self.pack, k = SR_VARIANTS[variant]
        self.packed = self.pack == 2
        self.shuffle = self.pack * self.scale
        layers = [nn.Conv2d(3 * self.pack**2, 32, 3, padding=1), nn.ReLU()]
        for _ in range(6):
            layers.extend([EdgeRepConv(32), nn.ReLU()])
        tail = nn.Conv2d(32, 3 * self.shuffle**2, k, padding=k // 2)
        nn.init.normal_(tail.weight, std=0.0005)
        nn.init.zeros_(tail.bias)
        self.layers = nn.Sequential(*layers, tail)

    def forward(self, x):
        h, w = x.shape[-2:]
        base = F.interpolate(
            x, scale_factor=self.scale, mode="bilinear", align_corners=False
        )
        if self.packed:
            x = F.pixel_unshuffle(F.pad(x, (0, w % 2, 0, h % 2), mode="replicate"), 2)
        residual = F.pixel_shuffle(self.layers(x), self.shuffle)
        return base + residual[..., : h * 2, : w * 2]


class N32(SuperResolution):
    """Quality x2 on the native input grid, with a 12-channel RGB phase head."""

    def __init__(self):
        super().__init__("sr-c")
        self.variant = "n32"
