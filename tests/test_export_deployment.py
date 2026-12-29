"""EMA deployment must preserve the training reference and the release locks."""

import hashlib
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from animender import export, sr_channels
from animender.model import AniMender, N32, SuperResolution
from animender.sr_guard import Guard, guarded_shader
from scripts import build_release, build_startup
from scripts.review_fast_x2 import verify_quality_export


class DeploymentTests(unittest.TestCase):
    def test_release_and_checkpoint_paths_agree(self):
        for name in sr_channels.MODELS:
            source = build_startup.baseline(f"AniMender-{name}.glsl", None)
            for compact in (False, True):
                self.assertEqual(
                    sr_channels.from_ema(source, name, compact=compact),
                    sr_channels.optimize(source, name, compact=compact),
                )

    def test_unseen_weights_and_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            for model in (
                AniMender("fast"),
                SuperResolution("sr-a"),
                SuperResolution("sr-b"),
            ):
                variant = model.variant
                # Exercise the training memory format against a fresh CPU load.
                model.to(memory_format=torch.channels_last)
                checkpoint = Path(tmp) / (variant + ".pt")
                torch.save(
                    {"config": {"variant": variant}, "ema": model.state_dict()},
                    checkpoint,
                )
                reference = checkpoint.with_suffix(".glsl")
                reference.write_text(export.shader(model))
                out = export.write_radv(model, reference)
                self.assertEqual(out.name, variant + ".radv.glsl")
                self.assertEqual(reference.read_text(), export.shader(model))
                self.assertTrue(model.training)
                copy = export.load_model(checkpoint)
                self.assertEqual(export.deployment_shader(copy), out.read_text())
                unrolled = export.deployment_shader(copy, target="unrolled")
                data = out.read_text()
                self.assertLess(len(data), len(unrolled))
                self.assertEqual(data.count("//!BUFFER"), 7)
                self.assertEqual(data.count("//!COMPUTE"), 8)
                self.assertEqual(
                    data.count("//!WHEN " + export.SR_WHEN),
                    0 if variant == "fast" else 8,
                )
                self.assertEqual(
                    data.split("//!HOOK MAIN")[0], unrolled.split("//!HOOK MAIN")[0]
                )
                self.assertEqual(
                    data.split("//!HOOK MAIN")[-1], unrolled.split("//!HOOK MAIN")[-1]
                )
                with torch.no_grad():
                    copy.layers[0].bias.add_(1)
                changed = export.deployment_shader(copy)
                self.assertNotEqual(changed, data)
                self.assertEqual(
                    changed.split("//!BUFFER AMW1")[1], data.split("//!BUFFER AMW1")[1]
                )

    def test_reject_bad_template_and_truncation(self):
        net = SuperResolution("sr-b")
        raw = guarded_shader(Guard(net)).encode()
        # Novel weights are legal only through the checkpoint route.
        with self.assertRaises(ValueError):
            sr_channels.optimize(raw, "Quality-x2")
        for bad in (
            raw.replace(b"13 *", b"12 *"),
            export.shader(net).encode(),
            re.sub(rb"(?m)^([0-9a-f]{1000,})..$", rb"\1", raw),
        ):
            with self.assertRaises(ValueError):
                sr_channels.from_ema(bad, "Quality-x2")
        with self.assertRaises(ValueError):
            sr_channels.from_ema(raw, "Fast-x2")
        with self.assertRaises(ValueError):
            export.deployment_shader(net, target="typo")
        for other in [AniMender("quality"), AniMender("rep"), SuperResolution("sr-c")]:
            with self.assertRaises(ValueError):
                export.deployment_shader(other)

    def test_reject_nonfinite_payload(self):
        raw = build_startup.baseline("AniMender-Fast-x1.glsl", None)
        for match in sr_channels._PAYLOAD.finditer(raw):
            bad = raw[:match.start()] + b"007c" + raw[match.start() + 4:]
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                sr_channels.from_ema(bad, "Fast-x1")

    def test_reject_nonfinite_checkpoint(self):
        net = SuperResolution("sr-a")
        with torch.no_grad():
            net.layers[-1].weight[0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            export.deployment_shader(net)

    def test_legacy_and_explicit_cli(self):
        net = SuperResolution("sr-b")
        guarded = Guard(net)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model weights.pt"
            dest = path.with_suffix(".glsl")
            torch.save({"config": {"variant": "sr-b"}, "ema": net.state_dict()}, path)
            cmd = ["animender.export", str(path), str(dest)]
            for target in (None, "reference", "unrolled", "radv"):
                with patch.object(sys, "argv", cmd + (["--target", target] if target else [])):
                    export.main()
                if target in (None, "reference"):
                    self.assertEqual(dest.read_text(), export.shader(net))
                else:
                    verify_quality_export(guarded, dest.read_bytes())
                    self.assertEqual(dest.read_text(), export.deployment_shader(net, target=target))
            verify_quality_export(guarded, guarded_shader(guarded).encode("ascii"))
            with self.assertRaisesRegex(ValueError, "drift"):
                verify_quality_export(guarded, dest.read_bytes() + b" ")

    def test_one_shipped_export_per_model(self):
        directory = build_release.ROOT / "GLSL"
        candidates = build_startup.candidates()
        self.assertEqual(set(build_release.TARGETS), set(sr_channels.MODELS))
        self.assertEqual({p.name for p in directory.glob("*.glsl")}, set(build_release.SHADERS))
        for model, target in build_release.TARGETS.items():
            name = f"AniMender-{model}.glsl"
            self.assertEqual((directory / name).read_bytes(), candidates[f"{target}/{name}"])

    def test_candidates_are_reproducible(self):
        files = build_startup.candidates()
        self.assertEqual(len(files), 7)
        self.assertEqual(files, build_startup.candidates())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "fresh"
            build_startup.build(root, files)
            self.assertEqual(files, build_startup.candidates(exported=root))
            build_startup.verify(root, files)
            bundles = build_startup.bundles(root)
            self.assertEqual(len(bundles), 2)
            self.assertEqual(bundles, build_startup.bundles(root))
            extra = root / "extra"
            extra.touch()
            with self.assertRaisesRegex(ValueError, "extra"):
                build_startup.verify(root, files)
            extra.unlink()
            path = root / "radv" / "AniMender-Quality-x2.glsl"
            path.write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                build_startup.build(root, files)
            self.assertEqual(path.read_bytes(), b"altered")
            with self.assertRaisesRegex(ValueError, "Unexpected candidate"):
                build_startup.bundles(root)

    def test_official_source_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, expected in sr_channels.MODELS.items():
                path = root / f"AniMender-{name}.glsl"
                raw = build_startup.baseline(path.name, None)
                self.assertEqual(hashlib.sha256(raw).hexdigest(), expected)
                path.write_bytes(raw)
            locked = build_startup.candidates(source=root)
            for name in ("Fast-x1", "Fast-x2"):
                path = root / f"AniMender-{name}.glsl"
                raw = path.read_bytes()
                for bad in [raw + b" ", locked["radv/" + path.name]]:
                    path.write_bytes(bad)
                    with self.assertRaisesRegex(ValueError, "aad9a21"):
                        build_startup.candidates(source=root)
                path.write_bytes(raw)

    def test_n32_checkpoint_and_guard(self):
        model = N32().eval()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "n32.pt"
            torch.save({"config": {"variant": "n32"}, "ema": model.state_dict()}, path)
            restored = export.load_model(path)
        with torch.no_grad():
            x = torch.rand(1, 3, 17, 33)
            expected = Guard(model)(x)
            self.assertEqual(expected.shape, (1, 3, 34, 66))
            torch.testing.assert_close(Guard(restored).deploy()(x), expected)
        for target in ("radv", "unrolled"):
            text = export.deployment_shader(restored, target=target)
            self.assertEqual(text.count("//!WHEN " + sr_channels.SR_WHEN), 8)
            self.assertEqual(text.count("//!HEIGHT HOOKED.h 32 + 8 *"), 7)
            self.assertIn("p = outPos / 2 + ivec2(16)", text)

    def test_pinned_n32(self):
        model = build_startup.quality_model()
        self.assertFalse(model.packed)
        guard = Guard(model)
        self.assertEqual((guard.packed, guard.shuffle, guard.grid), (False, 2, "1952x8896"))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 59852)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corrupt.hex"
            path.write_text("00")
            with self.assertRaisesRegex(ValueError, "N32 weight mismatch"):
                build_startup.quality_model(path)


class QualityTileTests(unittest.TestCase):
    def test_partial_tiles_cover_the_frame_once(self):
        import numpy as np
        from animender.sr_fast import LANES, ROWS

        code = (build_release.ROOT / "GLSL/AniMender-Quality-x2.glsl").read_text()
        self.assertIn(f"tile / 2, ivec2(HOOKED_size) / ivec2({LANES}, {ROWS})", code)
        self.assertIn("scalarPixel(origin + ivec2(0, r))", code)
        for w, h in [(640, 360), (641, 361), (854, 480), (960, 540), (1280, 720),
                     (720, 1280), (1920, 1080), (1920, 803), (2560, 1440)]:

            written = np.zeros((2*h, 2*w), dtype=np.uint8)
            for y in range((2*h + ROWS - 1) // ROWS):
                for x in range((2*w + LANES - 1) // LANES):
                    if x//2 >= w//LANES or y//2 >= h//ROWS:
                        written[y*ROWS:(y+1)*ROWS, x*LANES:(x+1)*LANES] += 1
                    else:
                        u = x//2 * 2*LANES + x%2
                        v = y//2 * 2*ROWS + y%2
                        written[v:v+2*ROWS:2, u:u+2*LANES:2] += 1
            self.assertTrue(np.all(written == 1), h)
