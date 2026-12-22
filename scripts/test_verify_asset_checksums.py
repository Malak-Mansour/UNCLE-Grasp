from __future__ import annotations

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("verify_asset_checksums.py")
SPEC = importlib.util.spec_from_file_location("verify_asset_checksums", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class AssetChecksumTests(unittest.TestCase):
    def test_digest_matches_known_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "asset.bin"
            path.write_bytes(b"UNCLE asset checksum fixture")
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(MODULE.digest_file(path), expected)

    def test_parses_comments_and_duplicate_asset_names(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checksums.txt"
            digest = "a" * 64
            path.write_text(f"# comment\n{digest}  weights/model.pt\n{digest}  sam2_hiera_small.pt\n", encoding="utf-8")
            self.assertEqual(
                MODULE.parse_checksums(path),
                [(digest, "weights/model.pt"), (digest, "sam2_hiera_small.pt")],
            )


if __name__ == "__main__":
    unittest.main()
