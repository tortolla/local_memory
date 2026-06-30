from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.document_loader import SUPPORTED_EXTENSIONS, discover_documents, load_document
from app.retrieval.config import DOCUMENTS_DIR, RAW_DATA_DIR


LEGACY_ROOT_SUFFIX = "_laws"
MD_DIR_SUFFIX = "_md"


def ok(message: str) -> None:
    print(f"[OK] {message}")


def warn(message: str) -> None:
    print(f"[WARN] {message}")


def fail(message: str) -> None:
    print(f"[ERROR] {message}")
    sys.exit(1)


def load_json(path: Path) -> object:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        fail(f"cannot read json: {path}; error={e}")


def validate_legacy_dir(legacy_dir: Path) -> dict[str, int]:
    print()
    print("=" * 100)
    print(f"VALIDATE LEGACY *_laws DIR: {legacy_dir}")
    print("=" * 100)

    if not legacy_dir.is_dir():
        fail(f"not a directory: {legacy_dir}")

    metadata_path = legacy_dir / "metadata.json"
    hierarchy_path = legacy_dir / "hierarchy.json"

    if not metadata_path.exists():
        fail(f"metadata.json not found: {metadata_path}")
    ok(f"metadata.json exists: {metadata_path}")

    if not hierarchy_path.exists():
        fail(f"hierarchy.json not found: {hierarchy_path}")
    ok(f"hierarchy.json exists: {hierarchy_path}")

    metadata = load_json(metadata_path)
    hierarchy = load_json(hierarchy_path)

    if isinstance(metadata, dict):
        ok(f"metadata.json loaded; records: {len(metadata)}")
    else:
        warn(f"metadata.json is not dict: {type(metadata)}")

    if isinstance(hierarchy, dict):
        ok(f"hierarchy.json loaded; top-level keys: {len(hierarchy)}")
    else:
        warn(f"hierarchy.json is not dict: {type(hierarchy)}")

    md_dirs = sorted([p for p in legacy_dir.iterdir() if p.is_dir() and p.name.endswith(MD_DIR_SUFFIX)])
    non_md_dirs = sorted([p for p in legacy_dir.iterdir() if p.is_dir() and not p.name.endswith(MD_DIR_SUFFIX)])

    if not md_dirs:
        fail(f"no *_md directories found inside: {legacy_dir}")

    ok(f"*_md directories found: {len(md_dirs)}")
    for p in md_dirs[:30]:
        print(f"  + {p.relative_to(RAW_DATA_DIR)}")
    if len(md_dirs) > 30:
        print(f"  ... {len(md_dirs) - 30} more")

    if non_md_dirs:
        warn(f"non-md directories exist inside {legacy_dir.name}; pipeline will ignore them")
        for p in non_md_dirs[:30]:
            print(f"  - {p.relative_to(RAW_DATA_DIR)}")
        if len(non_md_dirs) > 30:
            print(f"  ... {len(non_md_dirs) - 30} more")
    else:
        ok("no non-md directories inside legacy *_laws dir")

    md_files = []
    for md_dir in md_dirs:
        md_files.extend(md_dir.rglob("*.md"))

    if not md_files:
        fail(f"no .md files found in *_md dirs inside: {legacy_dir}")

    ok(f"markdown files found: {len(md_files)}")

    empty_md_files = [p for p in md_files if p.stat().st_size == 0]
    if empty_md_files:
        warn(f"empty markdown files: {len(empty_md_files)}")
        for p in empty_md_files[:20]:
            print(f"  - {p.relative_to(RAW_DATA_DIR)}")
    else:
        ok("no empty markdown files")

    md_doc_ids = {p.stem for p in md_files}

    if isinstance(metadata, dict):
        metadata_doc_ids = set(str(k) for k in metadata.keys())
        md_without_meta = sorted(md_doc_ids - metadata_doc_ids)
        meta_without_md = sorted(metadata_doc_ids - md_doc_ids)

        if md_without_meta:
            warn(f"md files without metadata records: {len(md_without_meta)}")
            print("examples:", md_without_meta[:20])
        else:
            ok("all md files have metadata records")

        if meta_without_md:
            warn(f"metadata records without md files: {len(meta_without_md)}")
            print("examples:", meta_without_md[:20])
        else:
            ok("all metadata records have md files")

    return {
        "md_dirs": len(md_dirs),
        "non_md_dirs": len(non_md_dirs),
        "md_files": len(md_files),
        "empty_md_files": len(empty_md_files),
    }


def main() -> None:
    print("=" * 100)
    print("VALIDATE RAW DATA")
    print("=" * 100)
    print(f"RAW_DATA_DIR: {RAW_DATA_DIR}")
    print(f"DOCUMENTS_DIR: {DOCUMENTS_DIR}")

    if RAW_DATA_DIR.exists() and not RAW_DATA_DIR.is_dir():
        fail(f"RAW_DATA_DIR is not a directory: {RAW_DATA_DIR}")

    root_dirs = sorted([p for p in RAW_DATA_DIR.iterdir() if p.is_dir()]) if RAW_DATA_DIR.exists() else []

    legacy_dirs = [p for p in root_dirs if p.name.endswith(LEGACY_ROOT_SUFFIX)]
    non_legacy_dirs = [p for p in root_dirs if not p.name.endswith(LEGACY_ROOT_SUFFIX)]
    automatic_documents = discover_documents(DOCUMENTS_DIR)

    if not legacy_dirs and not automatic_documents:
        extensions = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        fail(
            f"documents not found: put {extensions} files into {DOCUMENTS_DIR} "
            f"or add a legacy *_laws corpus to {RAW_DATA_DIR}"
        )

    if legacy_dirs:
        print()
        print("TOP-LEVEL LEGACY *_laws DIRS")
        print("-" * 100)
        for p in legacy_dirs:
            print(f"  + {p.name}")

    if non_legacy_dirs:
        print()
        print("TOP-LEVEL NON-LEGACY DIRS")
        print("-" * 100)
        warn("non-legacy dirs exist in RAW_DATA_DIR; pipeline should ignore them")
        for p in non_legacy_dirs:
            print(f"  - {p.name}")
    else:
        ok("no non-legacy top-level dirs")

    total = {
        "legacy_dirs": len(legacy_dirs),
        "md_dirs": 0,
        "non_md_dirs": 0,
        "md_files": 0,
        "empty_md_files": 0,
    }

    for legacy_dir in legacy_dirs:
        stats = validate_legacy_dir(legacy_dir)
        for key, value in stats.items():
            total[key] += value

    if automatic_documents:
        print()
        print("AUTOMATIC DOCUMENTS")
        print("-" * 100)
        valid_documents = 0
        invalid_documents = 0
        for path in automatic_documents:
            try:
                document = load_document(path, DOCUMENTS_DIR)
                valid_documents += 1
                print(f"  + {path.relative_to(DOCUMENTS_DIR)} -> {document.title}")
            except Exception as exc:
                invalid_documents += 1
                warn(f"{path}: {exc}")
        total["automatic_documents"] = valid_documents
        total["invalid_automatic_documents"] = invalid_documents
        if not legacy_dirs and not valid_documents:
            fail("all automatic documents are empty or unreadable")

    print()
    print("=" * 100)
    print("RAW DATA SUMMARY")
    print("=" * 100)
    for key, value in total.items():
        print(f"{key}: {value}")

    print()
    ok("raw data validation passed")


if __name__ == "__main__":
    main()
