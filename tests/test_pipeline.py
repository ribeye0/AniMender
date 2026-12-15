"""Data pipeline safety, geometry and timestamp regression cases."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from animender.color import resolve, rgb_filter
from animender.decode import decode, windows
from animender.prepare import select
from animender.qa import part_stats
from animender.spatial import SAFE, Registration, active, matrix
from animender.alignment.align import timeline
from animender.alignment.fingerprints import ambiguous_pts


class PipelineTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(2)

    def test_timestamp_quarantine(self):
        for tail, expected in [
            ([0, 42000, 41956, 125000], [1, 2]),
            ([0, 42000, 42000, 125000], [1, 2]),
            ([0, 42000, 84000, 41800], [1, 2, 3]),
        ]:
            pts = np.r_[np.arange(-1000, 0) * 42000, tail] + 42000000
            original = pts.copy()
            np.testing.assert_array_equal(
                np.flatnonzero(ambiguous_pts(pts)), 1000 + np.array(expected)
            )
            self.assertTrue((np.diff(timeline([(pts, None)])) > 0).all())
            np.testing.assert_array_equal(pts, original)
        pts[-1] = 100
        with self.assertRaises(ValueError):
            ambiguous_pts(pts)

    def test_gaps(self):
        pts = np.arange(10) * 40000
        stats = part_stats(pts, pts + 20000, np.array([0, 0, 1, 1, 2, 1, 1, 0, 0, 0]))
        self.assertEqual(stats["longest_gap_s"], 0.12)
        self.assertEqual(stats["gap_count"], 2)
        self.assertEqual(stats["offset_ms_p05_p50_p95"], [20.0, 20.0, 20.0])

    def test_colors(self):
        stream = {"width": 1920, "height": 1080, "pix_fmt": "yuv420p10le"}
        self.assertEqual(resolve(stream)["color_range"], "tv")
        self.assertIn("color_space", resolve(stream)["assumed"])
        stream.update(color_space="smpte170m", color_range="pc", chroma_location="center")
        vf = rgb_filter(stream)
        for option in ("matrixin=smpte170m", "rangein=full", "chromalin=center", "rgb48le"):
            self.assertIn(option, vf)
        with self.assertRaises(ValueError):
            resolve(dict(stream, color_transfer="smpte2084"))

    def test_windows_and_sampling(self):
        idx = np.arange(160)
        z = {
            "lq_part": idx // 80,
            "lq_frame": idx % 80,
            "hq_frame": idx,
            "status": np.ones(160),
            "lq_pts_us": (idx % 80) * 41000,
            "hq_pts_us": idx * 41000 + (idx >= 100) * 6000000,
        }
        self.assertEqual(
            list(windows(z, [0, 1, 2, 78, 80, 97, 102], 3)), [[0, 1, 2], [78], [80, 97], [102]]
        )
        for n in [1, 13, 157]:
            a, _ = select(z, n, 5, "demo", 4)
            b, _ = select(z, n, 5, "demo", 4)
            np.testing.assert_array_equal(a, b)
            self.assertEqual(len(np.unique(a)), n)
            self.assertNotIn(79, a)
            self.assertNotIn(99, a)
            self.assertNotIn(159, a)
        parts, _ = select(z, 1, 5, "demo", per_part=True)
        np.testing.assert_array_equal(z["lq_part"][parts], [0, 1])
        z["lq_pts_us"][-1] = z["lq_pts_us"][-2] + 422
        with self.assertRaises(ValueError):
            select(z, 157, 5, "demo")

    def test_wrong_pts_fails_closed(self):
        with (
            patch(
                "animender.decode.probe",
                return_value={"width": 1920, "height": 1080, "pix_fmt": "yuv420p"},
            ),
            patch("animender.decode.subprocess.run") as run,
        ):

            def wrong(cmd, stdout, **kwargs):
                with open(cmd[cmd.index("-stats_enc_pre") + 1], "wb") as f:
                    f.write(b"123\n")
                stdout.seek(1920 * 1080 * 6)

            run.side_effect = wrong
            with self.assertRaisesRegex(ValueError, "Expected PTS"):
                decode("test", [124])

    def test_bar_detection_and_blank(self):
        blank = np.zeros((1080, 1920, 3), np.uint16)
        a = blank[:, :, 0].copy()
        a[100:980, 80:-80] = 60000
        np.testing.assert_array_equal(active(a), [80, 100, 1840, 980])
        fit = Registration().fit([blank] * 2, [blank] * 2, 0, 0)
        np.testing.assert_array_equal(fit.params, [0, 0, 1])
        self.assertEqual(fit.method, "identity")

    def test_global_scale_and_fallback(self):
        a = np.random.default_rng(42).integers(0, 65535, (1080, 1920, 3), dtype=np.uint16)
        a = cv2.GaussianBlur(a, (11, 11), 2.0)
        expected = [1.3, -2.7, 1.003]
        b = cv2.warpAffine(a, matrix(expected), (1920, 1080))
        a[810:] = 65535
        fit = Registration().fit([a] * 2, [b] * 2, 0, 0)
        np.testing.assert_allclose(fit.params[:2], expected[:2], atol=0.1)
        self.assertAlmostEqual(fit.params[2], expected[2], delta=0.00025)
        self.assertLess(fit.after, fit.before * 0.5)
        box = fit.box.reshape(2, 2)
        self.assertTrue((box[0] >= SAFE[:2]).all() and (box[1] <= SAFE[2:]).all())
        other = np.roll(a, 17, axis=1)
        result = Registration().fit([a] * 2, [other] * 2, 0, 0)
        np.testing.assert_array_equal(result.params, [0, 0, 1])


if __name__ == "__main__":
    unittest.main()
