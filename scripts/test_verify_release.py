"""Small synthetic archives exercise the offline verifier without downloads."""
from hashlib import sha256
import io
import json
import unittest
from zipfile import ZipFile

from verify_release import INDEX, PREFIX, verify_archive


class ArchiveTests(unittest.TestCase):
    expected = {"example": sha256(b"test").hexdigest()}

    def archive(self, entries, manifest=None):
        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as archive:
            archive.writestr(PREFIX + INDEX, json.dumps(self.expected) if manifest is None else manifest)
            for name, content in entries.items():
                archive.writestr(PREFIX + name, content)
        return buffer

    def test_valid(self):
        self.assertEqual(verify_archive(self.archive({"example": b"test"})), 1)

    def test_rejects_changed_files_and_incomplete_or_extra_entries(self):
        for entries in ({}, {"example": b"edit"}, {"example": b"test", "../extra": b""}):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                verify_archive(self.archive(entries))

    def test_rejects_duplicate_names_even_if_last_checksum_matches(self):
        duplicate = '{"example":"wrong",' + json.dumps(self.expected)[1:]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verify_archive(self.archive({"example": b"test"}, duplicate))

    def test_rejects_replaced_manifest(self):
        with self.assertRaisesRegex(ValueError, "manifest"):
            verify_archive(self.archive({"example": b"test"}, "{}"))
