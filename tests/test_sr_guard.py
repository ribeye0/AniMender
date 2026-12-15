import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from animender.model import SuperResolution
from animender.sr_guard import FLOOR, Guard, guarded_shader, strength


class GuardTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(125)
            self.model = SuperResolution("sr-b").deploy()
            self.x = torch.rand(1, 3, 47, 51)

    @torch.no_grad()
    def test_border_equivalent_to_larger_context(self):
        m = Guard(self.model, mode="halo")
        for x in [self.x, self.x[..., :46, :50], self.x[..., :1, :1]]:
            wide = self.model(F.pad(x, (24,) * 4, mode="replicate"))
            out = m(x)
            self.assertEqual(out.shape[-2:], tuple(2 * i for i in x.shape[-2:]))
            torch.testing.assert_close(
                out, wide[..., 48:-48, 48:-48], atol=2e-6, rtol=0
            )
        torch.testing.assert_close(
            m(self.x)[..., 32:-32, 32:-32],
            self.model(self.x)[..., 32:-32, 32:-32],
            atol=2e-6,
            rtol=0,
        )

    @torch.no_grad()
    def test_gate_limits_and_phase(self):
        for contrast, gain in [
            (0, FLOOR),
            (4, FLOOR),
            (8, (1 + FLOOR) / 2),
            (12, 1.0),
            (100, 1.0),
        ]:
            x = torch.zeros(1, 3, 4, 4)
            x[:, :, 0, 0] = contrast / 255
            target = torch.full((1, 1, 8, 8), FLOOR)
            target[..., :4, :4] = gain
            torch.testing.assert_close(strength(x), target)
        x = torch.full_like(self.x, 0.4)
        y = Guard(self.model, mode="rgb")(x)
        base = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        net = Guard(self.model, mode="halo")
        torch.testing.assert_close(y - base, (net(x) - base) * FLOOR)
        original = net(x)
        adjusted = Guard(self.model, mode="luma")(x)
        change = adjusted - original
        torch.testing.assert_close(change[:, 0], change[:, 1])
        torch.testing.assert_close(change[:, 1], change[:, 2])
        from animender.sr_evaluate import luma

        torch.testing.assert_close(luma(adjusted - base), luma(original - base) * FLOOR)
        stripes = torch.zeros_like(self.x)
        stripes[..., ::2] = 1
        torch.testing.assert_close(
            Guard(self.model, mode="luma")(stripes), net(stripes)
        )

    @torch.no_grad()
    def test_edge_transition(self):
        base = F.interpolate(
            self.x, scale_factor=2, mode="bilinear", align_corners=False
        )
        output = Guard(self.model)(self.x)
        inner = Guard(self.model, mode="luma")(self.x)
        for side in (0, -1):
            torch.testing.assert_close(output[..., side], base[..., side])
            torch.testing.assert_close(output[..., side, :], base[..., side, :])
        torch.testing.assert_close(output[..., 8:-8, 8:-8], inner[..., 8:-8, 8:-8])
        torch.testing.assert_close(
            output[..., 4, 8:-8], ((base + inner) / 2)[..., 4, 8:-8]
        )

    @torch.no_grad()
    def test_zero_residual(self):
        tail = self.model.layers[-1]
        tail.weight.zero_()
        tail.bias.zero_()
        ref = F.interpolate(
            self.x, scale_factor=2, mode="bilinear", align_corners=False
        )
        torch.testing.assert_close(Guard(self.model)(self.x), ref)

    def test_export_geometry(self):
        for mode in ("halo", "luma", "rgb", "edge"):
            text = guarded_shader(Guard(self.model, mode=mode))
            self.assertEqual(text.count("2 / 16 + 8 *"), 7)
            self.assertEqual(text.count("2 / 16 + 1 *"), 7)
            self.assertEqual(text.count("outPos / 4 + ivec2(8)"), 1)
            self.assertEqual(text.count("clamp(pixel - ivec2(16)"), 1)
            self.assertEqual(
                text.count("smoothstep("), int(mode != "halo") + int(mode == "edge")
            )
            self.assertEqual(text.count("//!WHEN"), 8)
            self.assertIn("//!WIDTH HOOKED.w 2 *", text)
        with (
            patch("animender.sr_guard.shader", return_value="unrecognized"),
            self.assertRaises(ValueError),
        ):
            guarded_shader(Guard(self.model))
        with self.assertRaises(ValueError):
            Guard(SuperResolution("sr-c"))

    @torch.no_grad()
    def test_p15_packed_head(self):
        model = SuperResolution("sr-a").deploy()
        net = Guard(model)
        text = guarded_shader(net)
        self.assertEqual(text.count("//!WHEN"), 8)
        self.assertEqual(text.count("2 / 16 + 8 *"), 7)
        self.assertEqual(text.count("smoothstep("), 2)
        self.assertEqual(model.layers[-1].kernel_size, (1, 1))
        for x in (self.x, self.x[..., :46, :50]):
            base = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            out = net(x)
            torch.testing.assert_close(out[..., 0, :], base[..., 0, :])
            wide = model(F.pad(x, (24,) * 4, mode="replicate"))
            torch.testing.assert_close(Guard(model, mode="halo")(x),
                                       wide[..., 48:-48, 48:-48], atol=2e-6, rtol=0)
