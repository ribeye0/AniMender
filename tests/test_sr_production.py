import unittest

import numpy as np
import torch

from animender.sr_first_resize import mix_order, Synthetic
from animender.sr_production import (
    scene,
    render,
    raster,
    overlay,
    paint,
    example,
    DTYPE,
    NATIVE,
    HELD_FILTER,
    TRAIN_FILTERS,
)
from animender.sr_resize_eval import profiles, metric, vector_canvas, caption


class ProductionTests(unittest.TestCase):
    def test_paired_targets(self):
        spec = dict(scene(328), text="AB", quality=0)
        a, b, y = render(spec)
        for k in NATIVE:
            for f in TRAIN_FILTERS:
                x, t, h = render(dict(spec, side=k, kernel=f))
                self.assertTrue(np.array_equal(x, a))
                self.assertTrue(np.array_equal(y, h))
                self.assertTrue((x != t).any())
                opaque = overlay(spec, 96) == 255
                self.assertTrue(opaque.any())
                self.assertTrue(np.array_equal(x[opaque], t[opaque]))
        self.assertEqual(a.shape, (96, 96, 3))
        self.assertEqual(y.shape, (192, 192, 3))

    def test_no_resize_control(self):
        for quality in [0, 78, 94]:
            a, b, y = render(dict(scene(17), side=96, quality=quality))
            np.testing.assert_array_equal(a, b)
        self.assertNotIn(HELD_FILTER, TRAIN_FILTERS)
        self.assertEqual(scene(1, held=True)["kernel"], HELD_FILTER)
        self.assertFalse(
            np.array_equal(raster(scene(1), 96), raster(scene(1, held=True), 96))
        )

    def test_overlay_integer_safety(self):
        a = np.full((8, 8, 3), 255, np.uint8)
        for n, expected in [(0, 255), (255, 248)]:
            self.assertTrue((paint(a, np.full((8, 8), n, np.uint8)) == expected).all())

    def test_storage_and_adapter(self):
        arr = np.array([example(1), example(2)], DTYPE)
        self.assertEqual(arr[1].tobytes(), np.array(example(2), DTYPE).tobytes())
        for key in ["direct", "stretch"]:
            r = Synthetic(arr, key)[1]
            self.assertEqual(r["hq"].dtype, np.uint16)
            np.testing.assert_array_equal(r["hq"][0] // 257, arr["hq"][1])
            np.testing.assert_array_equal(r["p540"][0] // 257, arr[key][1])
        with self.assertRaises(ValueError):
            Synthetic(arr, "other")

    def test_order(self):
        a = np.arange(5000 * 32 * 5, dtype=np.int32).reshape(5000, 32, 5)
        b = mix_order(a, 92)
        np.testing.assert_array_equal(a[:, :, 3], b[:, :, 3])
        keep = np.arange(32) % 4 != 3
        np.testing.assert_array_equal(a[:, keep], b[:, keep])
        synth = b[:, ~keep].reshape(-1, 5)
        self.assertTrue((synth[:, 2] == 0).all())
        np.testing.assert_array_equal(
            (synth[:, 0] - 92) * 1000 + synth[:, 1], np.arange(40000)
        )

    def test_chart_geometry(self):
        a = caption(vector_canvas(1080, 0))
        b = caption(vector_canvas(1080, 1))
        self.assertEqual(a.shape, (1080, 1920, 3))
        self.assertFalse(np.array_equal(a, b))
        np.testing.assert_array_equal(a[975:], b[975:])
        x = torch.full((2160, 144), 224 / 255)
        x[39:41] = 32 / 255
        # Include a two-pixel stroke in each band.
        for j in range(1, 24):
            x[80 * j + 39 : 80 * j + 41] = 32 / 255
        w, pos, _ = profiles(x)
        torch.testing.assert_close(w, torch.full_like(w, 2))
        torch.testing.assert_close(pos, torch.full_like(pos, 40))
        scores, _ = metric(x, x)
        self.assertEqual(float(scores.sum()), 0)
        z = x.clone()
        z[:80] = 224 / 255
        self.assertAlmostEqual(float(metric(z, x)[0][3]), 1 / 24, places=6)
