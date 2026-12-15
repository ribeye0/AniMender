import unittest

import numpy as np

from animender.experiments.p13_diagnostics import inverse_axis
from animender.experiments.p13_render import TITLES, region, rgb8
from animender.experiments.p13_review import tally


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.clips = [
            {"id": str(i), "title": TITLES[i // 6], "lq_pts_us": list(range(120))}
            for i in range(12)
        ]
        self.order = [(i, "edge" if i % 2 else "fast") for i in reversed(range(12))]
        self.diag = {
            str(i): {"lq": {"state": "candidate" if i == 0 else "unknown"}}
            for i in range(12)
        }
        self.votes = [
            {
                "vote": "A" if s == "edge" else "B",
                "issue": "none",
                "frame": None,
                "note": "",
            }
            for _, s in self.order
        ]
        self.ballot = {"version": 1, "id": "mock", "votes": self.votes}

    def count(self):
        return tally(self.ballot, "mock", self.clips, self.order, self.diag)

    def test_balanced_reveal(self):
        r = self.count()
        self.assertEqual(r["decision"], "personal_quality_pass")
        self.assertEqual(r["groups"]["unknown"]["edge"], 11)
        self.assertEqual(r["groups"]["candidate"]["edge"], 1)
        self.assertEqual(r["totals"]["edge"], 12)
        self.assertEqual(r["realtime"], "untested")

    def test_gate(self):
        for i in (0, 1, 6, 7):
            self.votes[i]["vote"] = "tie"
        self.assertEqual(self.count()["decision"], "personal_quality_pass")
        self.votes[8]["vote"] = "unclear"
        self.assertEqual(self.count()["decision"], "retain_fast")

    def test_title_tie(self):
        for i in (0, 1, 2):
            self.votes[i]["vote"] = "B" if self.votes[i]["vote"] == "A" else "A"
        self.assertEqual(self.count()["decision"], "retain_fast")

    def test_defect(self):
        self.votes[0]["issue"] = "unsure"
        self.assertEqual(self.count()["decision"], "inspect_defects")
        self.votes[0].update(issue="A", frame=4, note="line")
        self.assertEqual(self.count()["decision"], "retain_fast")
        self.assertEqual(self.count()["rows"][0]["pts_us"], 4)
        self.votes[0].update(issue="B")
        self.assertEqual(self.count()["decision"], "personal_quality_pass")
        self.votes[0]["frame"] = 120
        with self.assertRaises(ValueError):
            self.count()
        self.votes[0].update(frame=4, note="")
        with self.assertRaises(ValueError):
            self.count()

    def test_invalid(self):
        self.ballot["id"] = "other"
        with self.assertRaises(ValueError):
            self.count()
        self.ballot["id"] = "mock"
        self.votes[1]["vote"] = "C"
        with self.assertRaises(ValueError):
            self.count()
        self.votes.pop()
        with self.assertRaises(ValueError):
            self.count()

    def test_pixels(self):
        a = np.zeros((1080, 1920, 3), dtype=np.uint16)
        for lower in (True, False):
            x, y = region(a, lower)
            self.assertTrue(0 <= x <= 3200 and 0 <= y <= 1776)
        self.assertEqual(
            rgb8(np.array([0, 257, 65535], dtype=np.uint16)).tolist(), [0, 1, 255]
        )
        for k in ("linear", "cubic", "catmull-rom"):
            np.testing.assert_allclose(
                inverse_axis(48, 32, k) @ np.ones(48), np.ones(32), atol=1e-6
            )

    def test_post_vote_report(self):
        from animender.experiments.p13_review import report_html

        self.votes[0].update(note="<script>alert(1)</script>")
        audit = {
            "clips": {
                str(i): {k: [0.0] * 6 for k in ("art", "fast", "edge", "off")}
                for i in range(12)
            }
        }
        page = report_html(self.count(), self.clips, audit, self.diag)
        self.assertNotIn("<script>", page)
        self.assertEqual(page.count("pair.webm"), 12)
        self.assertEqual(page.count(".png"), 144)
