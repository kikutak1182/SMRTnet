import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from retrieval.package_model_bundle import package_bundle


class PackagingTest(unittest.TestCase):
    def make_bundle(self, directory):
        root = Path(directory) / "bundle"
        root.mkdir()
        content = b"complete trained weights"
        (root / "weights.pt").write_bytes(content)
        (root / "manifest.json").write_text(json.dumps({
            "artifacts": {"base_model": {
                "path": "weights.pt", "sha256": hashlib.sha256(content).hexdigest()
            }}
        }))
        return root

    def test_round_trip_and_transport_checksum(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(directory)
            output = Path(directory) / "release.zip"
            checksum = package_bundle(root, output)
            self.assertEqual(checksum, hashlib.sha256(output.read_bytes()).hexdigest())
            self.assertEqual(output.with_suffix(".zip.sha256").read_text(),
                             f"{checksum}  release.zip\n")
            with zipfile.ZipFile(output) as archive:
                self.assertEqual(archive.read("models/models_v1/weights.pt"),
                                 (root / "weights.pt").read_bytes())

    def test_truncated_weights_are_not_published(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(directory)
            (root / "weights.pt").write_bytes(b"complete")
            output = Path(directory) / "release.zip"
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch: weights.pt"):
                package_bundle(root, output)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_suffix(".zip.sha256").exists())


if __name__ == "__main__":
    unittest.main()
