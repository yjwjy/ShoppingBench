import gzip
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import download_data as data


class DownloadDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.resources = root / "resources"
        self.cache = root / "cache"
        self.resources.mkdir()
        self.cache.mkdir()
        self.payload = b'{"id":"1","contents":"example"}\n'
        self.compressed = gzip.compress(self.payload)
        patcher = patch.multiple(
            data,
            RESOURCES=self.resources,
            CACHE=self.cache,
            EXPECTED_SIZE=len(self.compressed),
            EXPECTED_SHA256=hashlib.sha256(self.compressed).hexdigest(),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_cached_archive_extracts_without_downloading(self):
        (self.cache / data.FILENAME).write_bytes(self.compressed)
        with patch.object(data.subprocess, "run") as run:
            data.prepare_data()
        run.assert_not_called()
        self.assertEqual((self.resources / "documents.jsonl").read_bytes(), self.payload)

    def test_existing_corpus_is_preserved(self):
        output = self.resources / "documents.jsonl"
        output.write_bytes(b"existing")
        with patch.object(data, "download_archive") as download:
            data.prepare_data()
        download.assert_not_called()
        self.assertEqual(output.read_bytes(), b"existing")

    def test_partial_download_resumes(self):
        partial = self.cache / (data.FILENAME + ".part")
        partial.write_bytes(self.compressed[:5])

        def fake_curl(args, check):
            self.assertIn("--continue-at", args)
            self.assertTrue(check)
            with partial.open("ab") as stream:
                stream.write(self.compressed[5:])

        with patch.object(data.shutil, "which", return_value="/usr/bin/curl"):
            with patch.object(data.subprocess, "run", side_effect=fake_curl):
                data.prepare_data()
        self.assertFalse(partial.exists())
        self.assertEqual((self.resources / "documents.jsonl").read_bytes(), self.payload)

    def test_corrupted_download_is_rejected(self):
        partial = self.cache / (data.FILENAME + ".part")

        def fake_curl(args, check):
            partial.write_bytes(b"x" * len(self.compressed))

        with patch.object(data.shutil, "which", return_value="/usr/bin/curl"):
            with patch.object(data.subprocess, "run", side_effect=fake_curl):
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    data.prepare_data()
        self.assertFalse(partial.exists())
        self.assertFalse((self.resources / "documents.jsonl").exists())

    def test_bad_gzip_does_not_leave_partial_output(self):
        archive = self.cache / data.FILENAME
        archive.write_bytes(b"not a gzip file")
        with patch.object(data, "download_archive", return_value=archive):
            with self.assertRaises(OSError):
                data.prepare_data()
        self.assertFalse((self.resources / "documents.jsonl").exists())
        self.assertEqual(list(self.resources.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
