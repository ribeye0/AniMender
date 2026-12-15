"""Regression checks for spatial registration, branch folding and phase order."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from animender.export import shader
from animender.losses import RestoreLoss, Weights
from animender.model import AniMender, ChannelGate, EdgeRepConv, VARIANTS
from animender.prepare import candidates, translation


class RestoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def test_fold_including_borders(self):
        layer = EdgeRepConv(4)
        x = torch.rand(2, 4, 19, 17)
        expected = layer.conv(x) + x
        for mixing, edge in zip(layer.projections, layer.edges):
            projection = F.conv2d(x, mixing[:, :, None, None])
            expected = expected + F.conv2d(projection, edge.expand(4, 1, 3, 3), padding=1, groups=4)
        torch.testing.assert_close(layer.fuse()(x), expected, atol=2e-6, rtol=1e-5)

    def test_shapes_counts_and_export(self):
        x = torch.rand(2, 3, 19, 23)
        for name, count in zip(VARIANTS, (57251, 57251, 62444, 65612)):
            model = AniMender(name)
            fused = model.deploy()
            self.assertEqual(sum(p.numel() for p in fused.parameters()), count)
            self.assertEqual(model(x).shape, x.shape)
            torch.testing.assert_close(model(x), fused(x))
            self.assertEqual(shader(model).count("//!COMPUTE"), 11 if name == "quality" else 8)

    def test_pixel_phases_and_gate(self):
        model = AniMender("quality")
        tail = model.layers[-1]
        with torch.no_grad():
            tail.weight.zero_()
            tail.bias.copy_(torch.arange(12))
        x = torch.zeros(1, 3, 7, 5)
        torch.testing.assert_close(model(x)[0, :, :2, :2], torch.arange(12.).reshape(3, 2, 2))
        gate = ChannelGate(3)
        torch.testing.assert_close(gate(x + 1), x + 1)

    def test_temporal_pairs(self):
        z = dict(status=np.array([1, 2, 1, 1, 1, 0]), lq_part=np.array([0, 0, 1, 1, 1, 1]),
                 lq_pts_us=np.array([0, 41000, 0, 41000, 82000, 123000]),
                 lq_frame=np.array([0, 1, 0, 1, 2, 3]), hq_frame=np.array([0, 1, 2, 2, 3, 4]),
                 hq_pts_us=np.array([0, 41000, 82000, 82000, 123000, 164000]))
        np.testing.assert_array_equal(candidates(z), [0, 3])
        criterion = RestoreLoss(Weights(chroma=.05, temporal=.05))
        x = torch.rand(2, 2, 3, 16, 16, requires_grad=True)
        loss, terms = criterion(x, x.detach())
        self.assertEqual(terms["temporal"].item(), 0.)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_no_half_pixel_registration_bias(self):
        rgb = np.random.default_rng(0).integers(0, 65535, (1080, 1920, 3), dtype=np.uint16)
        for dx, dy in [(0, 0), (2, -3)]:
            shift, response = translation(rgb, np.roll(rgb, (dy, dx), axis=(0, 1)))
            self.assertGreater(response, .8)
            np.testing.assert_allclose(shift, [dx, dy], atol=.05)


if __name__ == "__main__":
    unittest.main()
