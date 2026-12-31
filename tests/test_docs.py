"""Check the user-facing commands and comparison images in both READMEs."""

import json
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
            for names in re.findall(r"--profile=([a-z0-9,-]+)", text):
                for profile in names.split(","):
                    self.assertIn(f"[{profile}]", profiles)

    def test_upscaling_requirements(self):
        for text in READMES:
            for item in ("360p", "1.3×", "Fast ×2", "Quality ×2", "Restore ×1"):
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

    def test_readme_figures(self):
        for text, lang, suffix in zip(READMES, ("en", "zh-TW"), ("", ".zh-TW")):
            self.assertIn(f"https://ribeye0.github.io/AniMender/?lang={lang}", text)
            for name, size in [
                ("bangs", (1934, 1282)),
                ("ashen", (1548, 553)),
                ("psnr" + suffix, (1100, 690)),
                ("lpips" + suffix, (1100, 690)),
            ]:
                path = f"assets/{name}.png"
                self.assertIn(f"]({path})", text)
                with Image.open(ROOT / path) as image:
                    self.assertEqual(image.size, size)
                    image.verify()
            for label in ("569", "530", "324", "v1.2.0", "ArtCNN C4F32", "Anime4K UL", "RADV", "NNEDI3"):
                self.assertIn(label, text)

    def test_bangs_comparison(self):
        methods = ("bilinear", "anime4k_ul", "artcnn", "quality")
        for text, lang in zip(READMES, ("en", "zh-TW")):
            intro = text.split("## ", 1)[0]
            self.assertIn("](assets/bangs.png)", intro)
            for method in methods[:-1]:
                self.assertIn(f"?lang={lang}&view=bangs&left={method})", intro)
        with Image.open(ROOT / "assets/bangs.png") as hero:
            for i, method in enumerate(methods):
                with self.subTest(method=method), Image.open(
                    ROOT / f"assets/compare/6-{method}.webp"
                ) as source:
                    # The four panels must reproduce the same 480×276 region at 2×.
                    x, y = (i % 2) * 974, 82 + (i // 2) * 648
                    panel = hero.crop((x, y, x + 960, y + 552))
                    detail = source.crop((528, 272, 1008, 548))
                    expected = detail.resize(panel.size, Image.Resampling.NEAREST)
                    self.assertTrue(panel.tobytes() == expected.tobytes())

    def test_pages_crops(self):
        page = (ROOT / "index.html").read_text()
        methods = ("bilinear", "ewa_lanczossharp", "nnedi3", "artcnn",
                   "anime4k_ul", "ani4k", "anisd", "fast", "quality")
        folder = ROOT / "assets" / "compare"
        expected = {}
        for height in (360, 540, 720, 1080):
            prefix = "" if height == 1080 else f"{height}p-"
            size = (1536 * height // 1080, 864 * height // 1080)
            self.assertIn(f'data-input="{height}"', page)
            for n in range(9):
                for method in methods:
                    expected[f"{prefix}{n}-{method}.webp"] = size
                expected[f"{prefix}{n}-locator.webp"] = (640, 360)
        self.assertEqual({p.name for p in folder.iterdir()}, set(expected))
        for method in methods:
            self.assertIn(method, page)
        for name, size in expected.items():
            with self.subTest(image=name), Image.open(folder / name) as image:
                self.assertEqual(image.size, size)
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.format, "WEBP")
                self.assertFalse({"xmp", "exif", "icc_profile"} & image.info.keys())
                self.assertEqual((folder / name).read_bytes()[12:16], b"VP8L")
                image.verify()

    def test_comparison_color(self):
        # All six crops use the same untagged RGB values as the lossless WebP viewer.
        for title, index in (("witch", 0), ("flare", 5), ("fringe", 6)):
            for method in ("bilinear", "quality"):
                path = ROOT / f"assets/{title}-4k-{method}.png"
                web = ROOT / f"assets/compare/{index}-{method}.webp"
                with self.subTest(image=path.name), Image.open(path) as image, Image.open(web) as crop:
                    self.assertEqual(image.mode, "RGB")
                    self.assertEqual(image.size, crop.size)
                    self.assertEqual(image.tobytes(), crop.tobytes())
                    for k in ("gamma", "srgb", "icc_profile", "aspect", "chromaticity"):
                        self.assertEqual(image.info.get(k), crop.info.get(k))

    def test_architecture(self):
        diagram = "assets/pipeline.svg"
        for text in READMES:
            self.assertIn(f"]({diagram})", text)
        root = ElementTree.parse(ROOT / diagram).getroot()
        labels = "".join(root.itertext())
        self.assertNotRegex(labels, r"[\u4e00-\u9fff]")
        for label in ("EdgeRepConv", "Sobel", "Laplacian", "Restore ×1", "Fast ×2",
                      "Quality ×2", "10 blocks", "Motion-aware refinement", "3840 × 2160"):
            self.assertIn(label, labels)

    def test_benchmark_parity(self):
        def rows(text):
            return [line for line in text.splitlines()
                    if line.startswith("| ") and re.search(r"\d+\.\d+ / \d+\.\d+", line)]
        self.assertEqual(len(rows(READMES[0])), 44)
        self.assertEqual(rows(READMES[0]), rows(READMES[1]))

    def test_cross_model_results(self):
        page = (ROOT / "index.html").read_text()
        self.assertIn("v1.2.0", page)
        scores = json.loads(page.split('id="benchmarkData">')[1].split("</script>")[0])
        models = dict(re.findall(r'^        (\w+): "([^"]+)",$', page.split("const models = {")[1]
                                 .split("};")[0], re.M))
        self.assertEqual(len(models), 9)
        for h, group in scores["all"].items():
            self.assertEqual(set(group["rows"]), set(models))
            heading = f"{h}p → " + ("4K" if h == "1080" else f"{2 * int(h)}p")
            for k, values in group["rows"].items():
                self.assertEqual(len(values), 14)
                if h == "1080":
                    self.assertEqual(values[:3], [None] * 3)
                    front = [f"{values[4]:.3f}"]
                else:
                    self.assertTrue(values[0] > 0 and 0 < values[1] <= 1 and values[2] >= 0)
                    front = [f"{values[0]:.3f}", f"{values[1]:.5f}", f"{values[2]:.5f}"]
                for i in (5, 7, 9, 11):
                    if i in (7, 11) and k in ("bilinear", "ewa_lanczossharp"):
                        self.assertEqual(values[i:i+2], [None, None])
                    else:
                        self.assertTrue(0 < values[i] <= values[i+1])
                cells = [models[k], *front, f"{values[3]:.4f}", f"{values[13]:.4f}",
                         *(f"{values[j]:.2f} / {values[j+1]:.2f}" for j in (5, 9))]
                for text in READMES:
                    section = text.split("<summary>" + heading)[1].split("</details>")[0]
                    self.assertIn("| " + " | ".join(cells) + " |", section)

    def test_resolution_benchmarks(self):
        page = (ROOT / "index.html").read_text()
        scores = json.loads(page.split('id="benchmarkData">')[1].split("</script>")[0])
        self.assertEqual(len(scores), 13)
        self.assertEqual(set(scores["all"]), {"360", "540", "720", "1080"})
        for h, total in scores["all"].items():
            self.assertIn(f'data-res="{h}"', page)
            self.assertEqual(total["pairs"], 0 if h == "1080" else 530)
            self.assertEqual(total["frames"], 324 if h == "1080" else 108)
            titles = ("witch", "kiss", "jellyfish")
            for field in ("frames", "pairs", "clips", "transitions"):
                self.assertEqual(sum(scores[t][h][field] for t in titles), total[field])
                for title in titles:
                    episodes = [v[h] for key, v in scores.items() if key.startswith(title + "-")]
                    self.assertEqual(len(episodes), 3)
                    self.assertEqual(sum(e[field] for e in episodes), scores[title][h][field])
                    self.assertTrue(all(e["frames"] in (0, 36) for e in episodes))
                    for e in episodes:
                        for row in e["rows"].values():
                            self.assertEqual(row[5] is None, not e["frames"])
                            self.assertEqual(row[3] is None, not e["transitions"])

    def test_ashen_panels_match_viewer(self):
        with Image.open(ROOT / "assets/ashen.png") as hero:
            for x, key in ((0, "bilinear"), (780, "quality")):
                with Image.open(ROOT / f"assets/compare/0-{key}.webp") as region:
                    self.assertEqual(hero.crop((x, 73, x + 768, 553)).convert("RGB").tobytes(),
                                     region.crop((368, 144, 1136, 624)).tobytes())

    def test_dynamic_resolution_summary(self):
        for text, aspect, axes in zip(
            READMES, ("aspect ratio", "不限寬高比"), ("width and height", "寬、高")
        ):
            self.assertIn(aspect, text)
            self.assertIn(axes, next(line for line in text.splitlines() if "1.3×" in line))
            self.assertNotRegex(text, r"(?m)^\| \d+×\d+ \| \d+×\d+ \| \d+×\d+ \|")
