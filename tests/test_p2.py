"""Synthetic P2 checks independent of training data, mpv and CUDA."""

import unittest

import torch

from animender.experiments.p2 import need_repeat, pool
from animender.experiments.p2_review import differences, shifts
from animender.experiments.p2_select import order, speed_ok
from animender.player import playback_rows


def entry(name, scores, ms):
    return {
        "variant": name,
        "sha256": name,
        "macro_psnr": sum(scores) / 2,
        "scores": scores,
        "gains": [x - 39 for x in scores],
        "p95_ms": ms,
        "excluded": [],
    }


class SelectionTests(unittest.TestCase):
    def test_both_titles_and_visual(self):
        a = entry("a", [38, 44], 16)
        b = entry("b", [40, 40], 15)
        self.assertIs(pool([a, b]), b)
        self.assertIsNone(pool([a, b], ["b"]))
        self.assertIsNone(pool([entry("c", [39, 44], 15)]))

    def test_replication(self):
        a = entry("fast", [41, 42], 14)
        b = entry("quality", [41.02, 42.03], 18)
        self.assertTrue(need_repeat(a, b))
        self.assertEqual(order([a, b])["status"], "repeat")
        self.assertEqual(order([a, b], {"fast": a, "quality": b})["model"], "fast")
        c = entry("quality", [41.3, 42.3], 18)
        self.assertEqual(order([a, b], {"fast": a, "quality": c})["model"], "quality")
        self.assertTrue(need_repeat(a, entry("other", [40, 43.5], 30)))
        self.assertEqual(order([a, c])["model"], "quality")
        self.assertEqual(order([a, c | {"excluded": ["speed"]}])["model"], "fast")
        self.assertEqual(order([])["status"], "none")

    def test_unloaded_timer(self):
        valid = {"fps": 23.976, "position": 0.0}
        end = {"passes": []}
        self.assertEqual(playback_rows([valid, end]), [valid])
        for rows in ([end], [valid, end, valid], [valid, {"position": 10.0}]):
            with self.assertRaisesRegex(ValueError, "clock"):
                playback_rows(rows)

    def test_playback(self):
        v = {
            "size": [1920, 1080],
            "fps": 23.976,
            "samples": 209,
            "p95_ms": 15,
            "dropped": 0,
            "decoder_dropped": 0,
        }
        self.assertTrue(speed_ok(v))
        for k, x in (
            ("p95_ms", 33.4),
            ("decoder_dropped", 1),
            ("dropped", 1),
            ("samples", 5),
            ("size", [3840, 2160]),
        ):
            self.assertFalse(speed_ok(v | {k: x}))

    def test_phase_and_static_mask(self):
        x = torch.zeros(3, 3, 8, 8)
        d = x.clone()
        d[1, :, ::2, ::2] = 2
        d[2] = 1
        self.assertEqual(shifts(d).tolist(), [0, 2, 0])
        x[2] = 0.5
        diff, count = differences(x, d)
        self.assertEqual(count.tolist(), [64, 0])
        self.assertEqual(diff.tolist(), [32, 0])
