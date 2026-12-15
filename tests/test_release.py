"""Release evidence, public links and archive integrity without a GPU."""

import re
import tempfile
import unittest
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

from scripts import build_release as release

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTest(unittest.TestCase):
    def test_links_and_headings(self):
        for doc in (ROOT / "README.md", ROOT / "README.zh-TW.md"):
            text = doc.read_text()
            refs = re.findall(r'\]\(([^)\s]+)\)|(?:src|href)="([^"]+)"', text)
            for a, b in refs:
                ref = urlsplit(a or b)
                if ref.scheme:
                    self.assertEqual(ref.scheme, "https")
                    continue
                path = (doc.parent / unquote(ref.path)).resolve() if ref.path else doc
                self.assertTrue(path.is_relative_to(ROOT) and path.exists(), (doc, a or b))
                if ref.fragment:
                    headings = re.findall(r"^#+ (.+)$", path.read_text(), re.M)
                    self.assertIn(unquote(ref.fragment), [h.lower().replace(" ", "-") for h in headings])

    def test_downloads(self):
        for lang, other in [("README.md", "README.zh-TW.md"), ("README.zh-TW.md", "README.md")]:
            text = (ROOT / lang).read_text()
            self.assertIn(f"]({other})", text)
            self.assertIn("https://github.com/ribeye0/AniMender/releases", text)
            self.assertIn(release.NAME, text)
            for shader in release.SHADERS:
                self.assertIn("GLSL/" + shader, text)
            for name in ("mpv.conf", "input.conf", "animender.lua"):
                self.assertIn("examples/mpv/" + name, text)

    def test_deployed_profiles(self):
        folder = ROOT / "examples/mpv"
        conf = (folder / "mpv.conf").read_text()
        script = (folder / "animender.lua").read_text()
        self.assertEqual(len(release.SHADERS), 3)
        self.assertEqual(conf.count("glsl-shaders="), 3)
        self.assertIn("[animender-auto]", conf)
        for shader in release.SHADERS:
            stem = Path(shader).stem
            self.assertIn(f"[{stem.lower()}]", conf)
            self.assertIn("glsl-shaders=~~/shaders/" + shader, conf)
            self.assertIn(release.digest((ROOT / "GLSL" / shader).read_bytes()), script)

    @staticmethod
    def files():
        return {"LICENSE": (ROOT / "LICENSE").read_bytes(), **{
            key: (ROOT / "GLSL" / key).read_bytes() for key in release.SHADERS
        }}

    def test_five_assets_and_flat_archive(self):
        files = self.files()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = release.build(folder, files)
            first = {p.name: p.read_bytes() for p in folder.iterdir()}
            self.assertEqual(set(first), {*release.SHADERS, release.NAME, "SHA256SUMS"})
            release.build(folder, dict(reversed(files.items())))
            self.assertEqual(first, {p.name: p.read_bytes() for p in folder.iterdir()})
            release.verify(folder, files)
            with zipfile.ZipFile(path) as archive:
                self.assertEqual(archive.namelist(), sorted(files))
                for name in release.SHADERS:
                    self.assertEqual(archive.read(name), first[name])
            with self.assertRaises(ValueError):
                release.build(folder, dict(files, private=b"wrong"))

    def test_changed_file_with_recomputed_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = self.files()
            release.build(folder, files)
            (folder / release.SHADERS[0]).write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "checksum"):
                release.verify(folder, files)
            (folder / "SHA256SUMS").write_bytes(release.checksums(folder))
            with self.assertRaisesRegex(ValueError, "Standalone"):
                release.verify(folder, files)

    def test_zip_extra_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = self.files()
            path = release.build(folder, files)
            with zipfile.ZipFile(path, "a") as archive:
                archive.writestr("extra", b"unexpected")
            (folder / "SHA256SUMS").write_bytes(release.checksums(folder))
            with self.assertRaisesRegex(ValueError, "contents"):
                release.verify(folder, files)

    def test_missing_asset(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = self.files()
            release.build(folder, files)
            (folder / "SHA256SUMS").unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                release.verify(folder, files)
