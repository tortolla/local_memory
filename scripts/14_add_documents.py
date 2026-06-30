from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.document_loader import SUPPORTED_EXTENSIONS
from app.retrieval.config import DOCUMENTS_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import documents or message-history exports into the RAG documents directory."
    )
    parser.add_argument("sources", nargs="+", type=Path, help="Files or directories to import.")
    parser.add_argument("--documents-dir", type=Path, default=DOCUMENTS_DIR)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_source_files(source: Path) -> list[tuple[Path, Path]]:
    if source.is_file():
        if (
            source.suffix.lower() not in SUPPORTED_EXTENSIONS
            or source.name.startswith(".")
            or source.name.startswith("~$")
        ):
            return []
        return [(source, Path(source.name))]
    if not source.is_dir():
        raise FileNotFoundError(f"input not found: {source}")

    files = []
    for path in sorted(source.rglob("*")):
        if (
            path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
            and not path.name.startswith(".")
            and not path.name.startswith("~$")
        ):
            files.append((path, Path(source.name) / path.relative_to(source)))
    return files


def collision_safe_target(source: Path, target: Path) -> tuple[Path, bool]:
    if not target.exists():
        return target, False
    if target.is_file() and file_sha256(source) == file_sha256(target):
        return target, True

    suffix = file_sha256(source)[:8]
    candidate = target.with_name(f"{target.stem}-{suffix}{target.suffix}")
    if candidate.exists() and file_sha256(source) == file_sha256(candidate):
        return candidate, True
    return candidate, False


def main() -> None:
    args = parse_args()
    documents_dir = args.documents_dir.resolve()
    documents_dir.mkdir(parents=True, exist_ok=True)

    imported = 0
    skipped = 0
    unsupported = 0

    for raw_source in args.sources:
        source = raw_source.expanduser().resolve()
        source_files = iter_source_files(source)
        if not source_files:
            print(f"[WARN] no supported files in: {source}")
            unsupported += 1
            continue

        for input_path, relative in source_files:
            if input_path == documents_dir or documents_dir in input_path.parents:
                print(f"[SKIP] already in documents: {input_path}")
                skipped += 1
                continue

            target, already_present = collision_safe_target(input_path, documents_dir / relative)
            if already_present:
                print(f"[SKIP] unchanged: {target.relative_to(documents_dir)}")
                skipped += 1
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(input_path, target)
            print(f"[ADD] {input_path} -> {target.relative_to(documents_dir)}")
            imported += 1

    print(
        f"[OK] import complete: imported={imported}, "
        f"skipped={skipped}, empty_inputs={unsupported}"
    )


if __name__ == "__main__":
    main()
