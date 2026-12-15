"""Check the user-facing commands and comparison images in both READMEs."""

import re
import shlex
import unittest
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
READMES = [(ROOT / name).read_text() for name in ("README.md", "README.zh-TW.md")]


class ReadmeTests(unittest.TestCase):
    def test_quick_start(self):
        profiles = (ROOT / "examples/mpv/mpv.conf").read_text()
        for text in READMES:
            command, = re.findall(r"^mpv .*", text, re.M)
            self.assertEqual(shlex.split(command), [
                "mpv", "--vo=gpu-next", "--fullscreen",
                "--glsl-shaders=./AniMender-Fast-x2.glsl", "video.mkv",
            ])
            for profile in set(re.findall(r"--profile=([a-z0-9-]+)", text)):
                self.assertIn(f"[{profile}]", profiles)

    def test_upscaling_requirements(self):
        for text in READMES:
            for item in ("1920×1080", "1.3×", "2496×1404", "1440p", "`dscale`", "`scale`"):
                self.assertIn(item, text)

    def test_comparison_settings(self):
        render = (ROOT / "scripts/render_examples.sh").read_text()
        for option in ("scale=bilinear", "cscale=ewa_lanczos"):
            self.assertIn("--" + option, render)
            for text in READMES:
                self.assertIn("`" + option + "`", text)
        chart = ROOT / "scripts/mpv/patterns.svg"
        self.assertIn(str(chart.relative_to(ROOT)), render)
        ElementTree.parse(chart)

    def test_comparison_columns(self):
        for text in READMES:
            pairs = []
            for markup in re.findall(r"<table>.*?</table>", text, re.S):
                if "-4k-" not in markup:
                    continue
                table = ElementTree.fromstring(markup)
                headers = table.findall("./thead/tr/th")
                self.assertEqual([h.text for h in headers], ["Bilinear ×2", "Quality ×2"])
                self.assertEqual([h.get("width") for h in headers], ["50%", "50%"])
                for row in table.findall("./tbody/tr"):
                    cells = row.findall("td")
                    self.assertEqual([c.get("width") for c in cells], ["50%", "50%"])
                    images = row.findall("./td/img")
                    self.assertEqual([i.get("width") for i in images], ["100%", "100%"])
                    self.assertTrue(all("height" not in i.attrib for i in images))
                    pairs.append([i.get("src") for i in images])
            self.assertEqual(pairs, [
                [f"assets/{scene}-4k-{mode}.png" for mode in ("bilinear", "quality")]
                for scene in ("fringe", "witch", "flare")
            ])

    def test_comparison_color(self):
        for path in (ROOT / "assets").glob("*-4k-*.png"):
            with self.subTest(image=path.name), Image.open(path) as image:
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.info["aspect"], (1, 1))
                self.assertEqual(image.info["srgb"], 1)
                self.assertEqual(image.info["gamma"], 0.45455)
                self.assertEqual(image.info["chromaticity"],
                                 (0.3127, 0.329, 0.64, 0.33, 0.3, 0.6, 0.15, 0.06))
                self.assertNotIn("icc_profile", image.info)
                image.verify()

    def test_architecture(self):
        diagram = "assets/pipeline.svg"
        for text in READMES:
            self.assertIn(f"]({diagram})", text)
        root = ElementTree.parse(ROOT / diagram).getroot()
        labels = "".join(root.itertext())
        self.assertNotRegex(labels, r"[\u4e00-\u9fff]")
        for label in ("EdgeRepConv", "Sobel", "Laplacian", "Fast ×1", "Fast ×2",
                      "Quality ×2", "3840 × 2160"):
            self.assertIn(label, labels)

    def test_benchmark_parity(self):
        def data(text):
            return [re.findall(r"\d+\.\d+", row) for row in text.splitlines()
                    if row.startswith("|") and re.search(r"\| (?:\*\*)?\d+\.\d+ (?:dB|ms)", row)]

        self.assertEqual(len(data(READMES[0])), 7)
        self.assertEqual(data(READMES[0]), data(READMES[1]))
