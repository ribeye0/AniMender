"""D1 regressions using synthetic frames and isolated temporary directories."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from animender import d1, d1_sampling, dataset, temporal_review
from animender.d1_crops import check_position
from animender.d1_qa import signature, text_score
from animender.gap_review import boundaries


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.z = {
            "lq_pts_us": np.tile([10, 20, 30, 40, 50], 2),
            "lq_part": np.repeat([0, 1], 5),
            "hq_pts_us": np.tile([10, 120, 130, 140, 150], 2),
            "status": np.array([1, 2, 1, 1, 1] * 2),
            "hq_frame": np.arange(10),
        }
        self.info = {"key": "a"}
        self.rule = {
            "part": 0,
            "key": "a",
            "lq_interval_us": [10, 40],
            "offset_us": [90, 110],
            "expected_frames": 2,
        }

    def test_only_reviewed_frames(self):
        self.assertTrue(temporal_review.quarantine(self.z, self.info, self.rule))
        self.assertFalse(temporal_review.quarantine(self.z, self.info, self.rule))
        self.assertEqual(self.z["status"].tolist(), [1, 0, 0, 1, 1, 1, 2, 1, 1, 1])
        self.assertEqual(self.z["hq_frame"].tolist(), [0, -1, -1, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(
            self.z["hq_pts_us"].tolist(), [10, -1, -1, 140, 150, 10, 120, 130, 140, 150]
        )
        self.assertEqual(
            [self.info[k] for k in ("coverage", "unresolved", "matched", "inferred")],
            [0.8, 2, 7, 1],
        )

    def test_stale_rule(self):
        for change in [{"key": "b"}, {"expected_frames": 1}]:
            with self.assertRaises(ValueError):
                temporal_review.quarantine(self.z, self.info, self.rule | change)
        self.assertTrue(np.all(self.z["status"] > 0))
        temporal_review.quarantine(self.z, self.info, self.rule)
        with self.assertRaisesRegex(ValueError, "conflicting review"):
            temporal_review.quarantine(self.z, self.info, self.rule | {"part": 1})

    def test_direct_only(self):
        self.assertEqual(boundaries(self.z, 0, 30, 41), [0, 4])
        self.assertEqual(boundaries(self.z, 1, 20, 55), [5, None])
        self.assertEqual(boundaries(self.z, 1, 5, 20), [None, 7])


class D1Tests(unittest.TestCase):
    def test_reviewed_crop(self):
        rec = {
            "lq_pts_us": [100, 200],
            "hq_pts_us": [110, 210],
            "xy": np.array([50, 60]),
            "safe_box": np.array([40, 54, 1880, 810]),
        }
        rule = {"pts": [100, 110], "from": [50, 60], "to": [300, 666]}
        check_position(rec, rule, "from")
        for change in [
            {"to": [300, 667]},
            {"to": [39, 60]},
            {"pts": [101, 110]},
            {"from": [40, 60]},
        ]:
            with self.assertRaises(ValueError):
                check_position(rec, rule | change, "from")
        rec["xy"] = np.array([300, 666])
        check_position(rec, rule, "to")

    def test_overlay_and_hash(self):
        image = np.zeros((144, 144, 3), np.uint8)
        overlay = image.copy()
        overlay[75:102, 12:120:5] = 255
        self.assertGreater(text_score(overlay, image), 0)
        self.assertEqual(text_score(overlay, overlay), 0)
        self.assertEqual(text_score(image, overlay), 0)
        frame = np.zeros((2, 2, 144, 144, 3), dtype="uint16")
        key = signature(frame.copy())
        self.assertEqual(signature(frame), key)
        frame[1, 1, -1, -1, -1] = 1
        self.assertNotEqual(signature(frame), key)

    def test_histogram(self):
        clock = np.arange(100) / 24
        self.assertEqual(
            d1_sampling.histogram(clock, [0, 9, 10, 99]), [2, 1, 0, 0, 0, 0, 0, 0, 0, 1]
        )

    def test_rejected_pilot_never_published(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pilot = root / "pilot"
            pilot.mkdir()
            (pilot / "a.npy").write_bytes(b"test")
            dataset.atomic(pilot / "a.json", {})
            rules = pilot / "rules.json"
            dataset.atomic(rules, {})
            row = {"id": "a", "split": "train"}
            with (
                patch.object(dataset, "shard_info", return_value={"seconds": 1}),
                patch.object(d1, "verify", side_effect=ValueError("corrupt")),
                self.assertRaisesRegex(ValueError, "corrupt"),
            ):
                d1.one(row, root, pilot, None, rules_path=rules)
            self.assertEqual(list(root.iterdir()), [pilot])
            with (
                patch.object(dataset, "shard_info", return_value={"seconds": 1}),
                patch.object(d1, "verify"),
            ):
                self.assertEqual(d1.one(row, root, pilot, None, rules_path=rules), 1)
            self.assertEqual((root / "a.npy").read_bytes(), b"test")
            self.assertFalse((root / "a.npy").samefile(pilot / "a.npy"))
