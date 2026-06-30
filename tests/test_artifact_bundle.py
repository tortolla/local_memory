from __future__ import annotations

import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from app.artifact_bundle import (
    SCHEMA_VERSION,
    extract_bundle_archive,
    sha256_file,
    validate_bundle,
)


class ArtifactBundleTest(unittest.TestCase):
    def test_valid_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            bundle = Path(temp_dir)
            payload = bundle / "chunks.parquet"
            payload.write_bytes(b"example")
            (bundle / "manifest.json").write_text(
                json.dumps({
                    "schema_version": SCHEMA_VERSION,
                    "bundle_id": "test",
                    "files": {
                        "chunks.parquet": {
                            "size": payload.stat().st_size,
                            "sha256": sha256_file(payload),
                        }
                    },
                }),
                encoding="utf-8",
            )

            manifest = validate_bundle(bundle)

            self.assertEqual(manifest["bundle_id"], "test")

    def test_modified_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            bundle = Path(temp_dir)
            payload = bundle / "chunks.parquet"
            payload.write_bytes(b"before")
            (bundle / "manifest.json").write_text(
                json.dumps({
                    "schema_version": SCHEMA_VERSION,
                    "bundle_id": "test",
                    "files": {
                        "chunks.parquet": {
                            "size": payload.stat().st_size,
                            "sha256": sha256_file(payload),
                        }
                    },
                }),
                encoding="utf-8",
            )
            payload.write_bytes(b"after!")

            with self.assertRaises(ValueError):
                validate_bundle(bundle)

    def test_archive_is_extracted_and_validated(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle = root / "portable-test"
            bundle.mkdir()
            payload = bundle / "chunks.parquet"
            payload.write_bytes(b"example")
            (bundle / "manifest.json").write_text(
                json.dumps({
                    "schema_version": SCHEMA_VERSION,
                    "bundle_id": "portable-test",
                    "files": {
                        "chunks.parquet": {
                            "size": payload.stat().st_size,
                            "sha256": sha256_file(payload),
                        }
                    },
                }),
                encoding="utf-8",
            )
            archive_path = root / "portable-test.tar.gz"
            with tarfile.open(archive_path, "w:gz") as archive:
                archive.add(bundle, arcname=bundle.name)

            extracted = extract_bundle_archive(archive_path, root / "extracted")

            self.assertEqual(extracted.name, "portable-test")
            self.assertEqual(validate_bundle(extracted)["bundle_id"], "portable-test")

    def test_manifest_cannot_reference_files_outside_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle = root / "bundle"
            bundle.mkdir()
            outside = root / "outside.bin"
            outside.write_bytes(b"secret")
            (bundle / "manifest.json").write_text(
                json.dumps({
                    "schema_version": SCHEMA_VERSION,
                    "bundle_id": "unsafe",
                    "files": {
                        "../outside.bin": {
                            "size": outside.stat().st_size,
                            "sha256": sha256_file(outside),
                        }
                    },
                }),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                validate_bundle(bundle)


if __name__ == "__main__":
    unittest.main()
