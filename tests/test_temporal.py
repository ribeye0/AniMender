"""Regression cases for edits, duplicated frames, and local PTS resets."""
import unittest

import numpy as np

from animender.alignment.align import timeline
from animender.alignment.temporal import align


class TemporalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(546)
        # Held compositions with a distinct texture on each displayed frame.
        scenes = rng.integers(15, 235, (120, 576), dtype=np.uint8).repeat(8, axis=0)
        self.hq = (scenes * .66 + rng.integers(0, 75, scenes.shape)).astype(np.uint8)
        self.rt = np.arange(len(self.hq)) / 24

    def test_hq_insertion(self):
        truth = np.r_[36:300, 456:840]
        match, _, status, _ = align(self.hq[truth], self.hq, np.arange(len(truth))/24, self.rt)
        valid = status > 0
        self.assertGreater(valid.mean(), .98)
        np.testing.assert_array_equal(match[valid], truth[valid])

    def test_lq_extra_scene(self):
        lq = self.hq[24:888].copy()
        lq[201:471] = np.random.default_rng(11).integers(0, 255, (270, 576))
        match, _, status, _ = align(lq, self.hq, np.arange(len(lq))/24, self.rt)
        self.assertFalse(status[201:471].any())
        np.testing.assert_array_equal(match[471:], np.arange(495, 888))

    def test_repeated_frames_and_split_pts(self):
        truth = np.floor(np.arange(950)*.8).astype(int) + 24
        parts = [(np.rint(np.arange(n)*1e6/30).astype(int)+offset, None)
                 for n, offset in [(470, 22000), (480, 0)]]
        lt = timeline(parts)
        self.assertTrue(np.all(np.diff(lt) > 0))
        match, _, status, _ = align(self.hq[truth], self.hq, lt, self.rt)
        self.assertTrue(status.all())
        np.testing.assert_array_equal(match, truth)

    def test_unrelated_video(self):
        unrelated = np.random.default_rng(12).integers(0, 255, self.hq.shape)
        with self.assertRaisesRegex(ValueError, 'anchors'):
            align(unrelated, self.hq, self.rt, self.rt)


if __name__ == '__main__':
    unittest.main()
