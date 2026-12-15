import tempfile
import unittest
from pathlib import Path

import torch

from animender.d1 import CONFIGS, D2_CONFIGS
from animender.experiments.p4 import expected, temporal_gate
from animender.experiments.p4_clock import NATIVE, analyze
from animender.experiments.p4_native import Errors
from animender.experiments.p4_video import passes_ok


class P4Tests(unittest.TestCase):
    def test_d2_quota_and_val(self):
        self.assertEqual(D2_CONFIGS["val"], CONFIGS["val"])
        self.assertEqual(D2_CONFIGS["train"], CONFIGS["train"] | {"samples": 256})
        self.assertEqual(CONFIGS["train"]["samples"], 64)
        self.assertEqual(
            162 * D2_CONFIGS["train"]["samples"] + 24 * D2_CONFIGS["val"]["samples"], 42240
        )

    def test_fine_tune(self):
        t = expected("D2", "T", "sha")
        control = expected("D2", "control", "sha")
        self.assertEqual(t, control | {"weights": {**control["weights"], "temporal": 0.05}})
        self.assertEqual(t["frames"], 2)
        self.assertIsNone(expected("D2", "base", None)["init"])
        base = {
            "macro_psnr": 40.1,
            "overall": {"delta_mae": 0.001},
            "gains": [0.1, 0.1],
            "speed_ok": True,
        }
        candidate = base | {"overall": {"delta_mae": 0.00099}}
        self.assertTrue(temporal_gate(base, base, candidate))
        self.assertFalse(temporal_gate(base, base, base))
        for key, value in [("macro_psnr", 40), ("gains", [-0.1, 0.1]), ("speed_ok", False)]:
            self.assertFalse(temporal_gate(base, base, candidate | {key: value}))

    def test_shader_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.glsl"
            p.write_text("//!DESC ArtCNN first\n//!DESC ArtCNN second\n")
            self.assertFalse(passes_ok(["ArtCNN first"], p))
            self.assertTrue(passes_ok(["ArtCNN first", "ArtCNN second"], p))
            self.assertFalse(passes_ok(["ArtCNN second"], None))

    def test_error_histogram(self):
        errors = Errors()
        errors.add(torch.zeros(100))
        errors.add(torch.tensor([0.005]))
        rec = errors.finish()
        self.assertEqual(rec["n"], 101)
        self.assertEqual(rec["p99_upper"], 0)
        self.assertTrue(rec["ok"])
        errors.add(torch.tensor([0.01, 0.01]))
        self.assertFalse(errors.finish()["ok"])

    def test_clocks_and_drops(self):
        rows = []
        for i in range(1, 10):
            t = i * 0.5
            rows.append(
                {
                    "seconds": t,
                    "position": 900 + t * 30 / NATIVE,
                    "speed": 30 / NATIVE,
                    "fps": NATIVE,
                    "context": "test",
                    "dimensions": {
                        "w": 3840,
                        "h": 2160,
                        "ml": 960,
                        "mr": 960,
                        "mt": 540,
                        "mb": 540,
                    },
                    "passes": [{"desc": "a", "samples": list(range(max(0, i * 15 - 40), i * 15))}],
                    "dropped": 1,
                    "decoder_dropped": 0,
                }
            )
        rec, samples = analyze(rows, "native30", None, 1, 3)
        self.assertEqual(len(samples), 90)
        self.assertEqual(rec["dropped"], 0)
        self.assertTrue(rec["ok"])
        rows[7]["dropped"] = 2
        self.assertFalse(analyze(rows, "native30", None, 1, 3)[0]["ok"])
        with self.assertRaises(ValueError):
            analyze(rows, "uhd24", None, 1, 3)
        rows[3]["position"] += 3
        rows[7]["position"] += 3
        with self.assertRaises(ValueError):
            analyze(rows, "native30", None, 1, 3)

    def test_d2_direct_replacement_and_stale_rule(self):
        from unittest.mock import patch

        import numpy as np

        from animender.d2_pairs import substitute

        pts = np.arange(16) * 40000
        z = {
            "lq_pts_us": pts,
            "hq_pts_us": pts + 3000,
            "lq_part": np.zeros(16),
            "status": np.ones(16),
        }
        z["status"][6:9] = 2
        starts = np.array([2, 7, 13])
        rule = {"index": 1, "pts": [280000, 283000], "replacement": [360000, 363000]}
        with patch("animender.d2_pairs.candidates", return_value=np.arange(15)):
            self.assertEqual(substitute(z, starts, [rule]).tolist(), [2, 9, 13])
            self.assertEqual(starts.tolist(), [2, 7, 13])
            with self.assertRaises(ValueError):
                substitute(z, starts, [rule | {"pts": [0, 3000]}])
            z["lq_part"][9:] = 1
            with self.assertRaises(ValueError):
                substitute(z, starts, [rule])

    def test_weakest_scene_partition(self):
        from animender.experiments.p4_diagnose import breakdown

        t = torch.linspace(0.0, 1.0, 300).reshape(1, 3, 10, 10).expand(2, -1, -1, -1)
        row = breakdown(t, {"raw": t + 0.1})
        self.assertAlmostEqual(sum(row["area_" + k] for k in ("strong", "flat", "mid")), 1.0)
        self.assertAlmostEqual(
            sum(row["raw_" + k] for k in ("strong", "flat", "mid")), row["raw_mse"]
        )
        self.assertAlmostEqual(row["raw_bias_mse"], 0.01)

    def test_native_drop_missing_subtitles_and_wrong_score(self):
        from unittest.mock import patch

        from animender.experiments.p4_select import check_native

        clips = []
        for i in range(12):
            errors = {"n": 1920 * 1080 * 3 * 240, "mae": 0.001, "p99_upper": 0.002, "ok": True}
            clips.append(
                dict(
                    id=f"title{i // 6}_s01e01",
                    category="subtitles" if i % 6 == 5 else "detail",
                    frames=240,
                    fold_max=0.0,
                    ok=True,
                    errors=errors,
                    subtitle_errors=errors | {"n": 320 * 192 * 3 * 240} if i % 6 == 5 else None,
                    raw_mse=0.001,
                    output_mse=0.0001,
                )
            )
        native = {
            "clips": clips,
            "ok": True,
            "titles": {name: {"raw": 30.0, "output": 40.0} for name in ("title0", "title1")},
        }
        with patch(
            "animender.experiments.p4_select.dataset.read",
            side_effect=lambda path: clips[int(path.parent.name) - 1],
        ):
            check_native(native, clips)
            native["titles"]["title0"]["raw"] = 29.0
            with self.assertRaises(ValueError):
                check_native(native, clips)
            native["titles"]["title0"]["raw"] = 30.0
            clips[-1]["subtitle_errors"] = None
            with self.assertRaises(ValueError):
                check_native(native, clips)
