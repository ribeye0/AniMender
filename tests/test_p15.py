import unittest
from copy import deepcopy

from animender.experiments.p15_acceptance import ORDER, performance, quality
from animender.sr_scale import CONFIRM, RECIPE, check_budget


class FastX2Tests(unittest.TestCase):
    def test_match_requires_the_entire_trace(self):
        control = dict(
            recipe=dict(RECIPE, steps=CONFIRM, seed=42), arms=["small", "expanded"],
            seals={"full": "sealed"}, orders={"small": {"trace": "abc", "mapping": "def"}},
            reference="p11", auxiliary={}, runtime={"code": {}},
            source={"sr_scale_data": "a", "sr_first_resize": "b"},
        )
        candidate = dict(control, arms=["small"])
        check_budget(candidate, control)
        for key in ("orders", "recipe", "seals", "reference", "arms"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_budget(dict(candidate, **{key: None}), control)
        bad = deepcopy(candidate)
        bad["orders"]["small"]["mapping"] = "changed"
        with self.assertRaises(ValueError):
            check_budget(bad, control)

    def test_one_title_or_temporal_regression_blocks_quality(self):
        scores = {
            name: {"titles": {k: {"psnr": v} for k in ("x", "y")}}
            for name, v in (("sr-a", 34.9), ("sr-b", 35), ("bicubic", 32))
        }
        macro = {"border": 0.0005, "overshoot_fraction": 0.002, "static_delta": 0.0001}
        diag = dict(frames=1152, clips=dict.fromkeys(range(24)),
                    macro={"sr-a": macro.copy(), "sr-b": macro})
        self.assertTrue(quality(scores, diag)["passed"])
        scores["sr-a"]["titles"]["x"]["psnr"] = 34.84
        self.assertFalse(quality(scores, diag)["passed"])
        scores["sr-a"]["titles"]["x"]["psnr"] = 35.0
        diag["macro"]["sr-a"]["static_delta"] *= 1.11
        self.assertFalse(quality(scores, diag)["passed"])

    @staticmethod
    def display_runs():
        return {"amd": [
            dict(mode=k, p95_ms=18 if k == "sr-a" else 20, dropped=0,
                 decoder_dropped=0, gpu="AMD Radeon RX 9070 XT (RADV GFX1201)",
                 warm_drops=2)
            for k in ORDER
        ]}

    def test_display_gpu_only(self):
        runs = self.display_runs()
        result = performance(runs)
        self.assertTrue(result["passed"])
        self.assertEqual(set(result["devices"]), {"amd"})
        self.assertAlmostEqual(result["devices"]["amd"]["gain"], 0.10)
        self.assertEqual(performance(dict(runs, nv=[])), result)
        with self.assertRaises(ValueError):
            performance({"nv": runs["amd"]})
        runs["amd"][1]["gpu"] = "other GPU"
        with self.assertRaises(ValueError):
            performance(runs)

    def test_display_gpu_still_requires_gain_budget_and_complete_runs(self):
        for change in (dict(p95_ms=21), dict(dropped=1), dict(decoder_dropped=1)):
            with self.subTest(change=change):
                runs = self.display_runs()
                runs["amd"][0].update(change)
                self.assertFalse(performance(runs)["passed"])
        runs = self.display_runs()
        runs["amd"][1]["p95_ms"] = 34
        self.assertFalse(performance(runs)["passed"])
        runs["amd"].pop()
        with self.assertRaises(ValueError):
            performance(runs)
