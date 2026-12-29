"""Regression checks for the public playback files and local data boundaries."""

import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


class PublicTreeTests(unittest.TestCase):
    def test_playback_assets(self):
        config = (ROOT / "examples/mpv/mpv.conf").read_text()
        shader = "shaders/AniMender-Restore-x1.glsl"
        self.assertIn("glsl-shaders=~~/" + shader, config)
        code = (ROOT / "GLSL" / Path(shader).name).read_text()
        self.assertEqual(code.count("//!COMPUTE"), 8)
        self.assertEqual(code.count("//!DESC AniMender V1 layer "), 8)

    @unittest.skipUnless(shutil.which("git"), "requires Git")
    def test_private_files_and_staged_content(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

            def run(*args, check=True):
                return subprocess.run(
                    args, cwd=root, env=env, check=check, capture_output=True, text=True
                )

            run("git", "init", "-q")
            shutil.copy(ROOT / ".gitignore", root)
            (root / "scripts").mkdir()
            shutil.copy(ROOT / "scripts/check_public.py", root / "scripts")
            audit = (sys.executable, "scripts/check_public.py")
            for name in (
                "assets/witch-fast.png", "assets/flare-input.png",
                "assets/fringe-reference.png", ".github/workflows/unreviewed.yml",
                "dist/archive.zip", "data/manifests/pairs.json", "data/media/video.mp4", "runs/demo/best.pt",
                ".local/snapshot.py", ".env", "docs/preview.png", "docs/training.md", "CHANGELOG.md",
                "examples/mpv/README.md", "README.fr.md", "animender/cache.npy",
                "GLSL/experimental.glsl", "examples/mpv/local.conf", "tests/report.zip",
            ):
                run("git", "check-ignore", "-q", name)
            run(*audit)
            assets = root / "assets"
            assets.mkdir(parents=True)
            sample = assets / "fringe-4k-bilinear.png"
            shutil.copy(ROOT / "assets/fringe-4k-bilinear.png", sample)
            run(*audit)
            sample.write_bytes(sample.read_bytes() + b"changed")
            self.assertIn("unreviewed demo image", run(*audit, check=False).stderr)
            sample.unlink()
            note = root / "README.md"
            for text in ("person" + "@"+ "example.org", "https:" + "//u:p" + "@host/",
                         "ghp" + "_" + "a" * 30, "Cel" + "Refine", "Anime" + "Restore"):
                note.write_text(text)
                self.assertNotEqual(run(*audit, check=False).returncode, 0)
            note.write_text("/" + "home/example/private")
            run("git", "add", "README.md")
            note.write_text("clean")
            self.assertIn("index: possible private path", run(*audit, check=False).stderr)
            run("git", "add", "README.md")
            run(*audit)
            (root / "data").mkdir()
            (root / "data/manifest.json").write_text("{}")
            run("git", "add", "-f", "data/manifest.json")
            result = run(*audit, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("ignored file in index", result.stderr)
