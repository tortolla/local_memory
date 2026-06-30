from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any


MANIFEST_NAME = "manifest.json"
SCHEMA_VERSION = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(bundle_dir: Path) -> dict[str, Any]:
    manifest_path = bundle_dir / MANIFEST_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported manifest schema: {manifest.get('schema_version')}; "
            f"expected {SCHEMA_VERSION}"
        )
    return manifest


def validate_bundle(bundle_dir: Path) -> dict[str, Any]:
    bundle_dir = bundle_dir.resolve()
    manifest = read_manifest(bundle_dir)
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("manifest.files must be a non-empty object")

    for relative, expected in files.items():
        path = (bundle_dir / relative).resolve()
        if bundle_dir != path and bundle_dir not in path.parents:
            raise ValueError(f"unsafe path in bundle manifest: {relative}")
        if not isinstance(expected, dict) or "size" not in expected or "sha256" not in expected:
            raise ValueError(f"invalid manifest entry: {relative}")
        if not path.is_file():
            raise FileNotFoundError(f"bundle file not found: {path}")
        actual_size = path.stat().st_size
        if actual_size != int(expected["size"]):
            raise ValueError(f"size mismatch for {relative}: {actual_size} != {expected['size']}")
        actual_sha = sha256_file(path)
        if actual_sha != expected["sha256"]:
            raise ValueError(f"sha256 mismatch for {relative}")

    return manifest


def extract_bundle_archive(archive_path: Path, destination: Path) -> Path:
    archive_path = archive_path.resolve()
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)

    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive.getmembers():
            if member.issym() or member.islnk():
                raise ValueError(f"bundle archive contains a link: {member.name}")
            member_path = (destination / member.name).resolve()
            if destination != member_path and destination not in member_path.parents:
                raise ValueError(f"unsafe path in bundle archive: {member.name}")
        try:
            archive.extractall(destination, filter="data")
        except TypeError:
            # Python 3.10/3.11 do not expose the extraction filter argument.
            archive.extractall(destination)

    direct_manifest = destination / MANIFEST_NAME
    if direct_manifest.is_file():
        bundle_dir = destination
    else:
        candidates = sorted(
            path.parent
            for path in destination.rglob(MANIFEST_NAME)
            if path.is_file()
        )
        if len(candidates) != 1:
            raise ValueError(
                "bundle archive must contain exactly one manifest.json; "
                f"found {len(candidates)}"
            )
        bundle_dir = candidates[0]

    validate_bundle(bundle_dir)
    return bundle_dir
