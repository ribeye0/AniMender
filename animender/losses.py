"""Losses operate on gamma-encoded RGB in [0,1], in FP32 even under AMP."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Weights:
    edge: float = 0.1
    ssim: float = 0.1
    frequency: float = 0.0
    chroma: float = 0.0
    temporal: float = 0.0


def gradients(x):
    return x.diff(dim=-2), x.diff(dim=-1)


def ssim_loss(x, y):
    # Use a common valid window, so padded pixels never enter the statistics.
    mean_x, mean_y, xx, yy, xy = F.avg_pool2d(
        torch.cat([x, y, x.square(), y.square(), x * y], dim=1), 7, stride=1
    ).chunk(5, dim=1)
    var = (xx - mean_x.square()).clamp_min(0) + (yy - mean_y.square()).clamp_min(0)
    luminance = (2 * mean_x * mean_y + 0.01**2) / (mean_x.square() + mean_y.square() + 0.01**2)
    structure = (2 * (xy - mean_x * mean_y) + 0.03**2) / (var + 0.03**2)
    return (1 - luminance * structure).mean()


def chroma(rgb):
    r, g, b = rgb.unbind(1)
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return torch.stack(((b - y) / 1.8556, (r - y) / 1.5748), dim=1)


class FrequencyLoss(nn.Module):
    """FDL variant: frozen VGG19, orthonormal FFT, sliced Wasserstein distance."""

    def __init__(self, projections=256):
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19

        self.net = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:30]
        self.net.eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        generator = torch.Generator().manual_seed(42)
        for layer, channels in [(1, 64), (6, 128), (11, 256), (20, 512), (29, 512)]:
            directions = torch.randn(projections, channels, generator=generator)
            self.register_buffer(f"proj_{layer}", F.normalize(directions, dim=1))

    def forward(self, x, y):
        features = (torch.cat([x, y]) - self.mean) / self.std
        losses = []
        for i, layer in enumerate(self.net):
            features = layer(features)
            directions = getattr(self, f"proj_{i}", None)
            if directions is None:
                continue
            spectrum = torch.fft.fft2(features, norm="ortho").flatten(2)
            distance = 0
            for values, weight in [(spectrum.abs(), 1.0), (spectrum.angle(), 0.01)]:
                projected = directions @ values
                predicted, target = projected.sort(dim=-1).values.chunk(2)
                distance = distance + weight * F.l1_loss(predicted, target)
            losses.append(distance)
        return torch.stack(losses).mean()


class RestoreLoss(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weights = weights
        if weights.frequency:
            self.fdl = FrequencyLoss()

    def forward(self, pred, target, temporal_mask=None):
        # B,T,C,H,W. The temporal term learns the HQ change, including motion.
        pred, target = pred.float(), target.float()
        terms = {}
        if self.weights.temporal:
            if pred.shape[1] < 2:
                raise ValueError("Temporal loss requires consecutive frames")
            error = (pred.diff(dim=1) - target.diff(dim=1)).abs().flatten(1).mean(1)
            terms["temporal"] = (
                error.mean() if temporal_mask is None else (error * temporal_mask).mean()
            )
        x, y = pred.flatten(0, 1), target.flatten(0, 1)
        terms["pixel"] = ((x - y).square() + 1e-6).sqrt().mean()
        terms["edge"] = sum(F.l1_loss(a, b) for a, b in zip(gradients(x), gradients(y))) / 2
        terms["ssim"] = ssim_loss(x, y)
        if self.weights.chroma:
            terms["chroma"] = 2 * F.l1_loss(chroma(x), chroma(y))
        if self.weights.frequency:
            terms["frequency"] = self.fdl(x, y)
        total = sum(term * getattr(self.weights, name, 1.0) for name, term in terms.items())
        return total, terms
