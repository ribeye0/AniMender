import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from animender import (
    color,
    dataset,
    sr_data,
    sr_geometry as geo,
    sr_controls as controls,
)
from animender.decode import decode
from animender.export import shader, SR_WHEN
from animender.model import SuperResolution
from animender.sr_native import calibration
from animender.sr_player import eligible
from animender.sr_qa import portable
from animender.sr_sources import SIZES
from animender.sr_timing import ranges


class DecodeTests(unittest.TestCase):
    def test_supported_tags(self):
        for h in SIZES:
            meta = dict(width=h * 16 // 9, height=h, pix_fmt="yuv420p")
            self.assertEqual(set(color.resolve(meta)["assumed"]), set(color.DEFAULTS))
            self.assertIn(
                "rangein=full", color.rgb_filter(dict(meta, color_range="pc"))
            )
            self.assertIn(
                "matrixin=bt470bg", color.rgb_filter(dict(meta, color_space="bt470bg"))
            )
            for key, value in [
                ("color_space", "bt2020nc"),
                ("color_range", "bad"),
                ("height", 480),
                ("chroma_location", "bad"),
                ("color_transfer", "smpte2084"),
            ]:
                with self.assertRaises(ValueError):
                    color.resolve({**meta, key: value})

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg needed"
    )
    def test_four_sizes_real_pts(self):
        with tempfile.TemporaryDirectory() as d:
            for h in SIZES:
                w = h * 16 // 9
                p = str(Path(d) / f"{h}.mkv")
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        f"testsrc2=s={w}x{h}:r=25",
                        "-frames:v",
                        "5",
                        "-c:v",
                        "ffv1",
                        "-threads",
                        "2",
                        "-colorspace",
                        "bt709",
                        "-color_trc",
                        "bt709",
                        "-color_primaries",
                        "bt709",
                        "-color_range",
                        "tv",
                        p,
                    ],
                    check=True,
                )
                pts = [160000, 0, 80000, 80000, 40000]
                samples = decode(p, pts)
                self.assertEqual(samples[0].shape, (h, w, 3))
                self.assertEqual(samples[0].dtype, np.uint16)
                self.assertTrue(np.array_equal(samples[2], samples[3]))
                self.assertFalse(np.array_equal(samples[0], samples[1]))
                for j in (0, 1, 4):
                    np.testing.assert_array_equal(decode(p, [pts[j]])[0], samples[j])
            for pts in ([], range(33), [10000]):
                with self.assertRaises(ValueError):
                    decode(p, pts)

    def test_guard(self):
        s = dict(width=1920, height=1080, pix_fmt="yuv420p10le")
        self.assertFalse(eligible(s))
        self.assertTrue(eligible(s, True))
        s.update(color.DEFAULTS)
        self.assertTrue(eligible(s))
        for change in (
            dict(height=720),
            dict(color_transfer="smpte2084"),
            dict(color_space="bt2020nc"),
            dict(color_transfer="arib-std-b67"),
        ):
            self.assertFalse(eligible({**s, **change}, True))


class GeometryTests(unittest.TestCase):
    def test_known_crop_scale_and_phase(self):
        g = np.random.default_rng(111)
        hq = cv2.resize(
            g.integers(0, 65535, (180, 320, 3), dtype=np.uint16),
            (1920, 1080),
            interpolation=cv2.INTER_CUBIC,
        )
        hq[:130] = 0
        hq[-130:] = 0
        self.assertEqual(geo.viewport(hq)[1], 133)
        m = cv2.getRotationMatrix2D((959.5, 539.5), 0, 1.003)
        m[:, 2] += [3.25, -2.5]
        warped = cv2.warpAffine(hq, m, (1920, 1080))
        for s in SIZES:
            lr = cv2.resize(hq, (s * 16 // 9, s), interpolation=cv2.INTER_AREA)
            fit = geo.register(lr, warped)
            for pos in [[959.5, 539.5], [220, 240], [1680, 700]]:
                err = np.linalg.norm(geo.project(pos, fit) - m @ np.r_[pos, 1])
                self.assertLessEqual(err * s / 1080, 0.25)
            self.assertLess(fit["after"], fit["before"] * 0.5)
        with self.assertRaises(ValueError):
            geo.reference(hq, [0, 0], dict(scale=1, dx=0, dy=0))

    def test_overlays(self):
        h = np.full((2, 192, 192, 3), 22000, np.uint16)
        a = controls.reduce_pair(h)
        self.assertIsNotNone(geo.inspect_pair(a, h))
        mask = cv2.putText(np.zeros((96, 96), np.uint8), "TEST", (4, 55), 0, 1, 255, 3)
        a[0][mask > 0] = 60000
        self.assertIsNone(geo.inspect_pair(a, h))
        h[1] = 64000
        self.assertIsNone(geo.inspect_pair(controls.reduce_pair(h), h))
        self.assertEqual(geo.viewport(np.zeros_like(h[0])), (0, 0, 0, 0))

    def test_common_grid(self):
        a = np.random.default_rng(3).integers(
            0, 65535, (2, 192, 192, 3), dtype=np.uint16
        )
        q = dict(
            views={"540": dict(x=120, y=90), "1080": dict(x=240, y=180)},
            fits={s: dict(scale=1, dx=0, dy=0) for s in ("540", "1080")},
        )
        np.testing.assert_array_equal(
            controls.streaming_target({"p1080": a}, q), controls.reduce_pair(a)
        )

    def test_projection(self):
        result = {r["case"]: (r["state"], r["height"]) for r in calibration()}
        for k in ("native", "flat"):
            self.assertEqual(result[k], ("unknown", None))
        for k in ("linear", "overlay", "compressed"):
            self.assertEqual(result[k], ("candidate", 720))
        self.assertEqual(result["cubic"], ("candidate", 810))
        self.assertEqual(result["mixed"], ("mixed", None))


class DataTests(unittest.TestCase):
    def test_invalid_matches(self):
        z = dict(
            status=np.array([1, 1, 2, 1, 1, 1, 1, 1]),
            score=np.ones(8),
            hq_pts_us=np.arange(8) * 40000,
            lq_pts_us=np.arange(8) * 40000,
            hq_frame=np.array([0, 1, 2, 3, 3, 5, 6, 7]),
            lq_frame=np.arange(8),
            lq_part=np.array([0, 0, 0, 0, 0, 0, 1, 1]),
        )
        self.assertEqual(sr_data.direct(z), {0: 0, 6: 6})
        self.assertEqual(ranges([1, 1, 0, 0, 1]), [[0, 2], [4, 5]])
        self.assertEqual(
            list(
                sr_data.windows([6, 0], z["hq_pts_us"], {540: z}, {540: {0: 0, 6: 6}})
            ),
            [[0], [6]],
        )

    def test_incremental(self):
        selection = dict(stages={s: ["a", "b"] for s in sr_data.ORDER})
        self.assertEqual(sr_data.preceding("full", "a", selection), ["pilot", "screen"])
        self.assertEqual(sr_data.preceding("multi", "a", selection), [])
        with patch("animender.sr_data.shutil.disk_usage") as usage:
            usage.return_value.free = 80 * 2**30
            with self.assertRaises(ValueError):
                sr_data.check_space(".", 1)

    def test_move_and_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "a"
            d = root / "pilot"
            d.mkdir(parents=True)
            p = d / "id.npy"
            sr_data.commit(p, np.zeros(2, sr_data.native_dtype([540])), 1)
            dataset.atomic(d / "id.json", {})
            row = dict(
                id="id",
                stage="pilot",
                split="train",
                family="f",
                n=1,
                metadata=dataset.filehash(d / "id.json"),
                sha256=dataset.filehash(p),
            )
            doc = dict(stage="pilot", files=[row])
            key = dataset.digest(doc)
            dataset.atomic(d / "seal.json", dict(**doc, digest=key))
            root = root.rename(Path(tmp) / "moved")
            self.assertEqual(portable(root, "pilot", key), doc)
            with self.assertRaises(ValueError):
                portable(root, "pilot", "foreign")
            p = root / "pilot" / "id.npy"
            with p.open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"x")
            with self.assertRaises(ValueError):
                portable(root, "pilot", key)
            p.write_bytes(b"")
            with self.assertRaises(ValueError):
                portable(root, "pilot", key)


class ModelTests(unittest.TestCase):
    @torch.no_grad()
    def test_odd_edges_fusion_and_phases(self):
        x = torch.rand(1, 3, 11, 15)
        for v, n in [("sr-a", 60560), ("sr-b", 72848), ("sr-c", 59852)]:
            m = SuperResolution(v).eval()
            self.assertEqual(sum(p.numel() for p in m.deploy().parameters()), n)
            self.assertEqual(m(x).shape, (1, 3, 22, 30))
            torch.testing.assert_close(m(x), m.deploy()(x), atol=1e-5, rtol=0)
            m.layers[-1].weight.zero_()
            base = F.interpolate(
                x, scale_factor=2, mode="bilinear", align_corners=False
            )
            torch.testing.assert_close(m(x), base, atol=0, rtol=0)
            b = m.layers[-1].bias
            b.copy_(torch.arange(len(b)) / 100)
            y = m(x) - base
            for i in range(m.shuffle):
                for j in range(m.shuffle):
                    tile = y[:, :, i :: m.shuffle, j :: m.shuffle]
                    phase = b.reshape(3, m.shuffle, m.shuffle)[:, i, j]
                    torch.testing.assert_close(
                        tile, phase[None, :, None, None].expand_as(tile)
                    )
            code = shader(m)
            self.assertEqual(code.count("//!WHEN " + SR_WHEN), 8)
            self.assertEqual(code.count("//!WIDTH HOOKED.w 2 *"), 1)
            self.assertIn("rgb = clamp(rgb", code)


class PlanningTests(unittest.TestCase):
    def test_timing_extends_to_partial_sources(self):
        from animender.sr_pipeline import align

        rows = {
            "absent": {
                1080: dict(
                    source_id="absent", resolution=1080, split="train", hq_duration_s=4
                )
            }
        }
        with (
            patch("animender.sr_pipeline.ProcessPoolExecutor") as pool,
            patch("animender.sr_pipeline.dataset.lock"),
        ):
            align(rows, dict(stages={s: [] for s in sr_data.ORDER}), None, 1)
            self.assertEqual(
                pool.return_value.__enter__.return_value.map.call_args.args[1],
                [rows["absent"][1080]],
            )

    def test_grouping_does_not_change_blind_set(self):
        from animender.sr_sampling import evaluation_groups

        clips = [
            dict(id=str(i), frames=4, kind="development" if i < 4 else "blind")
            for i in range(5)
        ]
        book = dict(clips=clips, descriptors=[[1, 0], [1, 0], [0, 1], [0, 1], [0, 1]])
        rows = {
            str(i): {1080: dict(split="val", split_group="x" if i < 3 else "y")}
            for i in range(5)
        }
        groups = evaluation_groups(book, rows)
        weights = {i: g["per_clip_weight"] for g in groups for i in g["ids"]}
        self.assertEqual(weights, {"0": 0.125, "1": 0.125, "2": 0.25, "3": 0.5})

    def test_stage_consumes_only_new_space(self):
        from animender.sr_pipeline import budget

        with (
            tempfile.TemporaryDirectory() as d,
            patch("animender.sr_pipeline.folder", lambda tag: Path(d) / tag),
            patch("animender.sr_pipeline.check_space"),
        ):
            rows = {"a": {540: dict(split="train")}}
            sel = dict(stages={s: ["a"] for s in sr_data.ORDER})
            original = budget("screen", ["a"], rows, sel, 1)
            for s, n in [("pilot", 256), ("screen", 256)]:
                path = Path(d) / s
                path.mkdir()
                dataset.atomic(path / "a.json", dict(metrics=dict(n=n)))
                self.assertEqual(
                    budget("screen", ["a"], rows, sel, 1),
                    original // 2 if s == "pilot" else 0,
                )
