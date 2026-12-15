import unittest

import numpy as np
import torch

from animender.sr_defects import opposite, penalty, stable, support


class DefectLossTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.zeros(1, 3, 96, 96)
        self.y = torch.zeros(1, 3, 120, 120)

    def test_adjacent_frame_preserves_geometry_and_ids(self):
        a = np.array([[[22, 3, 1, 0, 6], [4, 13, 0, 1, 7]]])
        b = opposite(a)
        np.testing.assert_array_equal(b[:, :, 2], [[0, 1]])
        np.testing.assert_array_equal(a, opposite(b))
        b[:, :, 2] = 2
        with self.assertRaises(ValueError):
            opposite(b)

    def test_contour_needs_both_scales(self):
        x, y = self.x, self.y
        y[:, :, :, 60:] = 1
        self.assertFalse(support(x, y).any())
        x[:, :, :, 48:] = 1
        m = support(x, y)
        self.assertEqual(tuple(m.shape), (1, 1, 118, 118))
        self.assertEqual(int(m.sum()), 236)
        self.assertTrue(m[:, :, :, 58:60].all())
        self.assertFalse(support(x, y * 0).any())

    def test_contour_gradient_confined_to_support(self):
        x, y = self.x, self.y
        y[:, :, :, 60:] = 1
        x[:, :, :, 48:] = 1
        p = torch.full_like(y, 0.3, requires_grad=True)
        loss, area = penalty("contour", x, p, y)
        loss.backward()
        self.assertAlmostEqual(float(area), 2 / 118)
        self.assertEqual(p.grad[..., :59].abs().sum(), 0)
        self.assertGreater(p.grad[..., 59:61].abs().sum(), 0)

    def test_static_veto_flash_and_disocclusion(self):
        x, y = self.x, self.y
        self.assertTrue(stable(x, x, y, y).all())
        self.assertFalse(stable(x, x + 0.1, y, y).any())
        self.assertFalse(stable(x, x, y, y + 0.1).any())
        a, b = x.clone(), y.clone()
        a[..., 48, 48] = 0.1
        b[..., 20, 20] = 0.1
        m = stable(x, a, y, b)
        self.assertFalse(m[..., 59, 59].any())
        self.assertFalse(m[..., 19, 19].any())
        self.assertTrue(m[..., 90, 90].all())

    def test_hq_change_and_symmetric_gradient(self):
        x, y = self.x, self.y
        y2 = y + 0.005
        self.assertEqual(float(penalty("still", x, y, y, (x, y2, y2))[0]), 0)
        p, q = y.clone().requires_grad_(), y.clone().requires_grad_()
        loss, area = penalty("still", x, p, y, (x, q, y2))
        self.assertEqual(float(area), 1)
        self.assertAlmostEqual(loss.item(), 0.005)
        loss.backward()
        self.assertGreater(p.grad.abs().sum(), 0)
        self.assertTrue(torch.equal(p.grad, -q.grad))

    def test_empty_and_missing_pair(self):
        x, y = self.x, self.y
        loss, area = penalty("still", x, y, y, (x, y, y + 1))
        self.assertEqual((float(loss), float(area)), (0, 0))
        with self.assertRaises(ValueError):
            penalty("still", x, y, y)


class DiagnosticTests(unittest.TestCase):
    def test_window_rejects_spikes_and_gaps(self):
        from scripts.review_defects import windows

        def rows(vals):
            return [{"pts_us": i, "error": v} for i, v in enumerate(vals)]

        data = {"p11": rows([1] * 7), "candidate": rows([1, 9, 3, 5, 3, 2, 1])}
        self.assertEqual(
            windows(data, "candidate", "error"),
            {"start_us": 1, "end_us": 5, "delta": 1},
        )
        data["candidate"][2]["error"] = None
        self.assertIsNone(windows(data, "candidate", "error"))
        data["candidate"][2]["pts_us"] = 19
        with self.assertRaises(ValueError):
            windows(data, "candidate", "error")

    def test_motion_texture(self):
        from scripts.review_defects import side_effects

        target = torch.zeros(2, 3, 192, 192)
        target[1, ..., 50:100, 50:100] = 0.3
        result = side_effects(target, target)
        self.assertEqual(result[0].item(), 0)
        self.assertEqual(result[1].item(), 2500)
        self.assertEqual(result[2].item(), 0)
        damaged = target.clone()
        damaged[1] = 0
        damaged[0, ..., 120, 120] = 1
        m = side_effects(damaged, target)
        self.assertGreater(m[0], 0)
        self.assertGreater(m[2], 0)
