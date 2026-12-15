"""P0 regressions independent of the training corpus and display."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from animender import cuts, dataset, scenes
from animender.evaluate import report, write
from animender.losses import RestoreLoss, Weights
from animender.overlap import features, matches
from animender.player import combined_ms
from animender.prepare import RECORD
from animender.verify_resume import equal


class QA(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_cross_split(self):
        with patch.object(
            dataset,
            "read",
            return_value={
                "pairs": [
                    dict(id="a", series_id="s", split="train", hq_path="x", lq_paths=["y"]),
                    dict(id="b", series_id="s", split="val", hq_path="z", lq_paths=["k"]),
                ]
            },
        ):
            with self.assertRaisesRegex(ValueError, "crosses"):
                dataset.rows()

    def test_temporal_mask(self):
        x = torch.zeros(2, 2, 3, 12, 12, requires_grad=True)
        y = x.detach().clone()
        y[:, 1] = 1
        _, terms = RestoreLoss(Weights(temporal=1))(x, y, torch.tensor([True, False]))
        self.assertEqual(terms["temporal"].item(), 0.5)
        terms["temporal"].backward()
        self.assertTrue(x.grad[0].abs().sum() > 0)
        self.assertEqual(x.grad[1].abs().sum(), 0)
        self.assertEqual(
            [cuts.classify(*s) for s in [(0.01, 0.02), (0.3, 0.29), (0.9, 0.03)]], [0, 1, 2]
        )

    def test_identity_and_groups(self):
        rng = np.random.default_rng(23)
        z = np.zeros(3, dtype=RECORD)
        z["rgb"] = rng.integers(0, 65535, size=z["rgb"].shape, dtype="uint16")
        z["cut"] = [0, 1, 2]
        z["status"] = [[1, 1], [1, 2], [1, 1]]
        data = SimpleNamespace(shards={"a": z[:1], "b": z[1:]})
        with patch.object(
            dataset, "rows", return_value=[dict(id=k, series_id=k) for k in data.shards]
        ):
            r = report(torch.nn.Identity(), data, "cpu")
        self.assertEqual(r["direct"]["n"], 2)
        self.assertEqual(r["overall"]["motion_n"], 1)
        self.assertEqual(r["overall"]["shift_mae"], 0)
        self.assertIsNone(r["episodes"]["b"]["delta_mae"])
        for key in ("psnr", "edge_mae", "ssim", "chroma_mae", "delta_mae"):
            self.assertEqual(r["overall"][key], r["overall"]["lq_" + key])
        self.assertAlmostEqual(r["macro_psnr"], sum(v["psnr"] for v in r["series"].values()) / 2)
        with TemporaryDirectory() as tmp:
            write(Path(tmp) / "eval", r)
            self.assertIn("episodes", (Path(tmp) / "eval.csv").read_text())
            self.assertEqual(dataset.read(Path(tmp) / "eval.json")["overall"], r["overall"])

    def test_duplicate_window(self):
        a = np.random.default_rng(2).integers(0, 255, size=(42, 576), dtype="uint8")
        f = features(np.arange(len(a)) * 500000, a)
        self.assertEqual(matches([("val", "a", *f), ("val", "b", *f)]), [])
        self.assertTrue(matches([("val", "a", *f), ("train", "b", *f)]))

    def test_rolling_gpu_history(self):
        def row(a, b):
            return {"passes": [dict(desc="a", samples=a), dict(desc="b", samples=b)]}

        _, v = combined_ms([row([1, 2, 3], [10, 20]), row([2, 3, 4], [10, 20, 30])], 1)
        np.testing.assert_allclose(v.sum(axis=0), np.array([22, 33]) * 1e-6)
        with self.assertRaises(ValueError):
            combined_ms([row([1], [1]), row([3], [4])], 0)

    def test_exact_resume_check(self):
        a = {"step": 4, "w": torch.zeros(2)}
        with self.assertRaises(AssertionError):
            equal(a, dict(a, w=torch.ones(2)), "test")
        with self.assertRaises(ValueError):
            equal(a, dict(a, step=5), "test")

    def test_scene_list(self):
        episodes = [dict(id=k, series_id=k, split="val") for k in ("a", "b")]
        clips = [
            dict(id=r["id"], category=kind, duration_s=10)
            for r in episodes for kind in sorted(scenes.CATEGORIES)
        ]
        with (
            TemporaryDirectory() as folder,
            patch.object(dataset, "rows", return_value=episodes),
            patch.object(scenes, "SCENES", Path(folder) / "scenes.json"),
        ):
            dataset.atomic(scenes.SCENES, clips)
            items, rows = scenes.load()
            dataset.atomic(scenes.SCENES, clips[:-1] + [clips[0]])
            with self.assertRaisesRegex(ValueError, "Incomplete scene coverage"):
                scenes.load()
        self.assertEqual(len(items), 12)
        self.assertTrue(
            all(8 <= s["duration_s"] <= 12 and rows[s["id"]]["split"] == "val" for s in items)
        )

    def test_shared_lock(self):
        with TemporaryDirectory() as tmp, dataset.lock(Path(tmp), True):
            with self.assertRaises(BlockingIOError), dataset.lock(Path(tmp)):
                pass
