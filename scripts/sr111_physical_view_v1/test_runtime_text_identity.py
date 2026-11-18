"""Small synthetic byte and path regression fixtures."""
import json
import errno
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import runtime_text_identity as tool


class RuntimeTextIdentityTests(unittest.TestCase):
    def setUp(self):
        private = Path(__file__).resolve().parents[2] / ".cache/sr111_physical_view_v1"
        private.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="synthetic_text_identity_", dir=private)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.values = {
            "scripts/sr111_physical_view_v1/fixture.py": b"print('fixture')\n",
            "configs/sr111_physical_view_v1/fixture.json": b'{\r\n  "synthetic": true\r\n}\r\n',
            "research/sr111_physical_view_v1/report/fixture.md": "标题\r\nline two\nline three\r\nlast".encode(),
            "results/sr111_physical_view_v1/fixture.csv": b"x,y\n1,2\n",
            "results/sr111_physical_view_v1/fixture.txt": b"bare\rvalue\nnext\r\nlast",
            "research/sr111_physical_view_v1/report/fixture.svg": (
                b'<?xml version="1.0" encoding="utf-8"?>\r\n'
                b'<svg xmlns="http://www.w3.org/2000/svg">\r\n'
                b'<path d="M 0 0 L 1 1"/>\r\n</svg>\r\n'),
            ".gitignore": b".cache/\r\n",
        }
        for relative, value in self.values.items():
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)

    def canonicalize_fixture(self):
        for relative, value in self.values.items():
            (self.root / relative).write_bytes(value.replace(b"\r\n", b"\n"))

    def test_generate_check_and_exact_mixed_eol_restore(self):
        tool.generate(self.root)
        manifest_path = self.root / tool.DEFAULT_MANIFEST
        manifest_raw = manifest_path.read_bytes()
        self.assertNotIn(b"\r\n", manifest_raw)
        manifest = json.loads(manifest_raw)
        self.assertNotIn(tool.DEFAULT_MANIFEST, [row["path"] for row in manifest["files"]])
        before = {relative: (self.root / relative).read_bytes() for relative in self.values}
        self.assertEqual(tool.check(self.root)["status"], "RUNTIME_TEXT_IDENTITIES_PASS")
        self.assertEqual(before, {relative: (self.root / relative).read_bytes() for relative in self.values})
        self.canonicalize_fixture()
        self.assertGreater(tool.check(self.root)["restoration_required"], 0)
        result = tool.restore(self.root)
        self.assertGreater(result["restored_files"], 0)
        for relative, value in self.values.items():
            self.assertEqual((self.root / relative).read_bytes(), value)
        self.assertEqual(tool.restore(self.root)["restored_files"], 0)
        self.assertEqual(manifest_raw, manifest_path.read_bytes())

    def test_unknown_bytes_reject_entire_restore_before_any_write(self):
        tool.generate(self.root)
        self.canonicalize_fixture()
        target = self.root / "results/sr111_physical_view_v1/fixture.csv"
        target.write_bytes(target.read_bytes() + b"unknown")
        before = {relative: (self.root / relative).read_bytes() for relative in self.values}
        with self.assertRaisesRegex(ValueError, "UNREGISTERED_CURRENT_TEXT_BYTES"):
            tool.restore(self.root)
        self.assertEqual(before, {relative: (self.root / relative).read_bytes() for relative in self.values})

    def test_svg_crlf_git_lf_restores_exact_runtime_digest(self):
        tool.generate(self.root)
        relative = "research/sr111_physical_view_v1/report/fixture.svg"
        path = self.root / relative
        expected = self.values[relative]
        manifest = json.loads((self.root / tool.DEFAULT_MANIFEST).read_bytes())
        entry = next(row for row in manifest["files"] if row["path"] == relative)
        self.assertEqual(entry["runtime_sha256"], tool.digest(expected))
        self.assertEqual(entry["original_eol"]["style"], "CRLF")
        canonical = expected.replace(b"\r\n", b"\n")
        self.assertEqual(entry["canonical_lf_sha256"], tool.digest(canonical))
        path.write_bytes(canonical)
        self.assertEqual(tool.check(self.root)["restoration_required"], 1)
        result = tool.restore(self.root)
        self.assertEqual(result["restored_paths"], [relative])
        self.assertEqual(path.read_bytes(), expected)
        self.assertEqual(tool.digest(path.read_bytes()), entry["runtime_sha256"])

    def test_path_whitelist_rejects_private_git_traversal_and_binary(self):
        bad = ("../escape.txt", "/escape.txt", "C:/escape.txt", ".git/config",
               "research/sr111_physical_view_v1/private/secret.json",
               "results/sr111_physical_view_v1/.git/config.json",
               "scripts/sr111_physical_view_v1/../secret.py",
               "results/sr111_physical_view_v1/weights.pt",
               "configs/sr111_physical_view_v1/file.json:stream",
               "research/sr111_physical_view_v1/.git./config.json")
        for relative in bad:
            with self.subTest(path=relative), self.assertRaises(ValueError):
                tool.approved_path(self.root, relative, must_exist=False)

    def test_new_text_requires_regeneration(self):
        tool.generate(self.root)
        (self.root / "results/sr111_physical_view_v1/new.txt").write_bytes(b"new\n")
        with self.assertRaisesRegex(ValueError, "COVERAGE_CHANGED"):
            tool.check(self.root)

    def test_parent_reparse_guard_precedes_public_directory_walk(self):
        parent = self.root / "results"
        with patch.object(tool, "_reparse", side_effect=lambda path: path == parent):
            with self.assertRaisesRegex(ValueError, "SYMLINK_OR_REPARSE"):
                tool.generate(self.root)
        self.assertFalse((self.root / tool.DEFAULT_MANIFEST).exists())

    def test_symlink_escape_is_rejected_when_host_allows_symlinks(self):
        outside = self.root / "outside.txt"
        outside.write_bytes(b"synthetic\n")
        link = self.root / "results/sr111_physical_view_v1/link.txt"
        try:
            link.symlink_to(outside)
        except OSError as error:
            if getattr(error, "winerror", None) == 1314 or error.errno in (errno.EPERM, errno.EACCES):
                self.skipTest("Host symlink creation privilege unavailable")
            raise
        with self.assertRaisesRegex(ValueError, "SYMLINK_OR_REPARSE"):
            tool.approved_path(self.root, "results/sr111_physical_view_v1/link.txt")


if __name__ == "__main__":
    unittest.main()
