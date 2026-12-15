import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from animender.sr_data import native_dtype
from animender.sr_evaluate import center, compare, groups, score, totals
from animender.sr_review import locations, stats
from animender.sr_train import assemble, fixed_json, split_pixels, trace_for


class ScreenData(unittest.TestCase):
    def test_trace(self):
        key = ("pilot", "a")
        inv = SimpleNamespace(
            buffers={key: None},
            sample=lambda seed, count: (("family", i, key, i) for i in range(count)),
        )
        a, meta = trace_for(inv, 64)
        b, _ = trace_for(inv, 64)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(meta["counts"], {"family": 64})
        self.assertEqual(meta["unique_shots"], {"family": 64})
        self.assertEqual(set(a[:, 2]), {0, 1})
        self.assertEqual(set(a[:, 3]), {0, 1})
        np.testing.assert_array_equal(a[:, 1], np.arange(64))

    def test_index_frame_flip_and_normalize(self):
        buf = np.zeros(2, native_dtype([540]))
        buf["p540"][0, 1, :, 0, :] = 65535
        buf["hq"][0, 1, :, :2, :] = 65535
        buf["p540"][1, 0, 0, :, :] = 1000
        ids = np.array(
            [[0, 1, 0, 0, 2], [0, 0, 1, 1, 1], [0, 0, 1, 0, 1], [0, 0, 0, 0, 1]]
        )
        host = torch.empty(4, (192**2 + 96**2) * 3, dtype=torch.uint16)
        raw = assemble([buf], ids, host)
        x, y = split_pixels(raw, torch.tensor([False, True, False, False]))
        self.assertEqual(x.shape, (4, 3, 96, 96))
        self.assertEqual(y.shape, (4, 3, 192, 192))
        self.assertAlmostEqual(x[0, 0, 0, 0].item(), 1000 / 65535)
        self.assertEqual(x[1, 0, 0, -1].item(), 1.0)
        self.assertEqual(y[1, 1, 0, -2].item(), 1.0)
        self.assertTrue(torch.equal(x[1], x[2].flip(-1)))
        self.assertTrue(torch.equal(y[1], y[2].flip(-1)))
        self.assertEqual(y[3].sum().item(), 0.0)

    def test_immutable_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "record.json"
            fixed_json(p, {"order": "first"})
            fixed_json(p, {"order": "first"})
            with self.assertRaises(ValueError):
                fixed_json(p, {"order": "new"})


class ProxyMetrics(unittest.TestCase):
    def test_valid_crop_and_masks(self):
        y = torch.full((2, 3, 192, 192), 0.5)
        y[:, :, :, 96:] = 0.8
        x = y.clone()
        x[:, :, :36, :] = 0
        x[:, :, :, 156:] = 0
        val = totals(x, y)
        for k in ("mse", "line_mae", "flat_chroma", "static_delta"):
            self.assertEqual(val[k].item(), 0.0)
        self.assertAlmostEqual(val["ssim"].item(), 1.0, places=4)
        self.assertGreater(val["line_mae_count"].item(), 0)
        self.assertGreater(val["flat_chroma_count"].item(), 0)
        self.assertEqual(val["static_delta_count"].item(), 118**2)
        x[1, :, 80:90, 95:97] = 0
        for k in ("line_mae", "static_delta"):
            self.assertGreater(totals(x, y)[k].item(), 0.0)
        with self.assertRaises(ValueError):
            center(x[:, :, :96, :96])

    def test_two_level_pooling(self):
        def metrics(n, v):
            return Counter(pairs=n, mse=v * n, ssim=0.8 * n)

        report = groups(
            {
                ("first", "1"): metrics(1, 0.04),
                ("first", "2"): metrics(3, 0.00),
                ("second", "3"): metrics(1, 0.001),
            }
        )
        self.assertAlmostEqual(report["titles"]["first"]["psnr"], 20.0)
        self.assertAlmostEqual(report["macro"]["psnr"], 25.0)
        self.assertIsNone(report["macro"]["line_mae"])

    def test_identical_baseline_is_not_a_win(self):
        x = torch.zeros((2, 2, 3, 96, 96))
        y = torch.zeros((2, 2, 3, 192, 192))
        result = score("bicubic", {("a", "a1"): (x, y), ("b", "b1"): (x, y)})
        methods = {k: result for k in ["bilinear", "bicubic", "sr-a", "sr-b", "sr-c"]}
        self.assertFalse(compare(methods)["sr-b"]["beats_bicubic"])
        del methods["sr-c"]
        with self.assertRaises(ValueError):
            compare(methods)

    def test_static_and_overshoot(self):
        x = torch.full((1, 3, 32, 32), 0.4)
        y = torch.full((1, 3, 64, 64), 0.4)
        _, prior = stats(x, y, y, None)
        a, _ = stats(x, y + 0.1, y, prior)
        self.assertAlmostEqual(a[2].item(), 0.1, places=5)
        self.assertAlmostEqual((a[5] / a[6]).item(), 0.1, places=5)
        self.assertEqual(a[3].item(), 1.0)

    def test_locations_are_in_bounds(self):
        raw = np.zeros((1080, 1920, 3), dtype=np.uint16)
        raw[650:, 750:] = 65535
        boxes = locations(raw)
        self.assertEqual(set(boxes), {"line", "lower"})
        for x, y in boxes.values():
            self.assertTrue(0 <= x <= 1920 - 192 and 0 <= y <= 1080 - 96)
