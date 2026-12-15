import unittest
from dataclasses import asdict

import torch

from animender.losses import Weights
from animender.experiments.p3 import BRANCHES, PRIMARY, validate_config
from animender.experiments.p3_metrics import combine, sums


class P3Test(unittest.TestCase):
    def test_pairing_config(self):
        self.assertEqual(len(PRIMARY), 6)
        source = {"dataset": "D1", "init": "P2"}
        for m in PRIMARY:
            f, c, t = BRANCHES[m]
            config = dict(
                **source,
                variant="fast",
                seed=42,
                frames=2,
                steps=2000,
                batch=16,
                micro=4,
                lr=5e-5,
                interval=500,
                full_interval=500,
                bf16=True,
                partial=False,
                smoke=False,
                weights=asdict(Weights(frequency=f, chroma=c, temporal=t)),
            )
            validate_config(config, source, m, 42, 2000, 4)
            for key, value in (
                ("frames", 1),
                ("seed", 43),
                ("init", "other"),
                ("interval", 100),
                ("smoke", True),
                ("weights", asdict(Weights(edge=0.2))),
            ):
                with self.assertRaises(ValueError):
                    validate_config({**config, key: value}, source, m, 42, 2000, 4)

    def test_motion_and_cut(self):
        target = torch.zeros(2, 2, 3, 8, 8)
        target[:, 1, :, :, 4:] = 1
        valid = torch.tensor([True, False])
        pred = target.clone()
        pred[1, 1] = 0
        clean = combine([sums(pred, target, valid)])
        for key in ("lag_projection", "motion_mae", "patch_bias", "flat_excess"):
            self.assertAlmostEqual(clean[key], 0)
        self.assertEqual(clean["moving_edge_ratio"], 1)
        pred[0, 1] *= 0.75
        lag = combine([sums(pred, target, valid)])
        self.assertAlmostEqual(lag["lag_projection"], 0.25)
        self.assertAlmostEqual(lag["moving_edge_ratio"], 0.75)
        self.assertAlmostEqual(lag["motion_mae"], 0.25)

    def test_false_detail_and_bias(self):
        target = torch.zeros(1, 2, 3, 8, 8)
        pred = target.clone()
        pred[:, :, 2, :, ::2] = 0.1
        stats = sums(pred, target, torch.tensor([True]))
        self.assertGreater(stats["flat_excess"][0].item(), 0)
        self.assertGreater(stats["cb_bias"][0].item(), 0)
        self.assertLess(stats["cr_bias"][0].item(), 0)
        with self.assertRaisesRegex(ValueError, "empty diagnostic mask"):
            combine([stats])

    def test_selection_requires_both_seeds_and_all_target_metrics(self):
        from animender.experiments.p3_select import improved

        def row(c, t):
            return {"benchmark": {"overall": {"chroma_mae": c, "delta_mae": t}}}

        first = {"control": row(2, 2), "C": row(1, 3), "CT": row(1, 1), "T": row(2, 1)}
        second = {"control": row(2, 2), "C": row(1, 3), "CT": row(1, 2)}
        self.assertTrue(improved("C", [first, second]))
        self.assertFalse(improved("CT", [first, second]))
        self.assertFalse(improved("T", [first, second]))
