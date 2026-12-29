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
                ("psnr" + suffix, (2160, 1208)),
                ("lpips" + suffix, (2160, 1208)),
            ]:
                path = f"assets/{name}.png"
                self.assertIn(f"]({path})", text)
                with Image.open(ROOT / path) as image:
                    self.assertEqual(image.size, size)
                    image.verify()
            for label in ("569", "530", "324", "v1.1.0", "ArtCNN C4F32", "Anime4K UL", "RADV", "NNEDI3"):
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
        for label in ("EdgeRepConv", "Sobel", "Laplacian", "Restore ×1", "Fast ×2",
                      "Quality ×2", "N32", "3840 × 2160"):
            self.assertIn(label, labels)

    def test_benchmark_parity(self):
        def data(text):
            return [line for line in text.splitlines() if line.startswith("| ")
                    and line.count("|") == 7 and re.search(r"\d+\.\d+", line)]

        rows = data(READMES[0])
        self.assertEqual(len(rows), 4 * 9)
        self.assertEqual(rows, data(READMES[1]))
        for text in READMES:
            self.assertIn("N32-303", text)
            self.assertNotIn("RTX 5090", text)
            # The short 4K timing summary must use the same medians as the table.
            for name in ("Fast ×2", "Quality ×2"):
                row, = [r for r in rows[-9:] if r.startswith(f"| AniMender {name} |")]
                median = row.replace("**", "").strip("| ").split(" | ")[4]
                self.assertIn(f"{median} ms", text)

    def test_cross_model_results(self):
        page = (ROOT / "index.html").read_text()
        self.assertIn("v1.1.0", page)
        self.assertNotIn("earlier loop", page)
        table = page.split('<details id="playback">')[1].split("<tbody>")[1].split("</tbody>")[0]
        rows = [re.findall(r"<t[hd][^>]*>([^<]*)</t[hd]>", row)
                for row in table.replace("<strong>", "").replace("</strong>", "").splitlines()
                if "<tr" in row]
        self.assertEqual(len(rows), 9)
        self.assertEqual(len({r[0] for r in rows}), 9)
        for _, psnr, ssim, lpips, p50, p95 in rows:
            self.assertTrue(float(psnr) > 0 and 0 < float(ssim) <= 1)
            self.assertTrue(float(lpips) >= 0 and 0 < float(p50) <= float(p95))
        for text, suffix in zip(READMES, ("", ".zh-TW")):
            section = text.split("<summary>540p → 1080p")[1].split("</details>")[0]
            quality = [line.replace("**", "").strip("| ").split(" | ")[:4]
                       for line in section.splitlines() if line.startswith("| ")][1:]
            self.assertEqual([row[:4] for row in rows], quality)
            for figure in ("lpips", "psnr"):
                self.assertIn(f"](assets/{figure}{suffix}.png)", text)
            self.assertIn("](assets/ashen.png)", text)
            self.assertIn("v1.1.0", text)
            self.assertIn("530", text)
            self.assertIn("324", text)
            text = text.split("#playback)")[1]
            comparison = [line.replace("**", "").strip("| ").split(" | ") for line in text.splitlines()
                          if line.startswith("| ") and line.count("|") == 7
                          and "dB" not in line and " / " not in line and "→" not in line]
            self.assertEqual(comparison, rows)

    def test_resolution_benchmarks(self):
        page = (ROOT / "index.html").read_text()
        scores = json.loads(page.split('id="benchmarkData">')[1].split("</script>")[0])
        models = dict(re.findall(r'^        (\w+): "([^"]+)",$', page.split("const models = {")[1]
                                 .split("};")[0], re.M))
        self.assertEqual(len(models), 9)
        self.assertEqual(len(scores), 13)
        self.assertEqual((scores["all"]["pairs"], scores["all"]["frames"]), (530, 324))
        titles = ("witch", "kiss", "jellyfish")
        self.assertEqual({k for k in scores if k.startswith("jellyfish-")},
                         {"jellyfish-01", "jellyfish-04", "jellyfish-09"})
        self.assertEqual(scores["jellyfish"]["pairs"], 186)
        for field in ("pairs", "frames"):
            self.assertEqual(sum(scores[t][field] for t in titles), scores["all"][field])
        for title in titles:
            episodes = [v for key, v in scores.items() if key.startswith(title + "-")]
            self.assertEqual(len(episodes), 3)
            self.assertTrue(all(e["frames"] == 36 and 0 < e["pairs"] <= 64 for e in episodes))
            for field in ("pairs", "frames"):
                self.assertEqual(sum(e[field] for e in episodes), scores[title][field])
        for height in ("360", "540", "720"):
            self.assertIn(f'data-res="{height}"', page)
            for scope in scores.values():
                self.assertEqual(set(scope[height]), set(models))
                for psnr, ssim, lpips, p50, p95 in scope[height].values():
                    self.assertTrue(psnr > 0 and 0 < ssim <= 1)
                    self.assertTrue(lpips >= 0 and 0 < p50 <= p95)
            scores_at_size = scores["all"][height]
            expected = []
            for key, values in sorted(scores_at_size.items(), key=lambda item: -item[1][0]):
                for i in range(3):
                    mean = sum(scores[t][height][key][i] for t in titles) / len(titles)
                    self.assertAlmostEqual(values[i], mean)
                expected.append([models[key]] + [f"{v:.{n}f}" for v, n in zip(values, (3, 5, 5, 3, 3))])
            for lang, text in zip(("en", "zh-TW"), READMES):
                section = text.split(f"<summary>{height}p → {2 * int(height)}p")[1].split("</details>")[0]
                self.assertIn(f"?lang={lang}&res={height}#benchmark", section)
                actual = [line.strip("| ").replace("**", "").split(" | ")
                          for line in section.splitlines() if line.startswith("| ")][1:]
                self.assertEqual(actual, expected)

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
