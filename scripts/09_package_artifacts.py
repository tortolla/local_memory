from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.artifact_bundle import MANIFEST_NAME, SCHEMA_VERSION, sha256_file
from app.retrieval.config import (
    BM25_DIR,
    BM25_PATH,
    CHUNKS_PATH,
    CHUNK_STATS_PATH,
    DOCS_PATH,
    FRIDA_EMBEDDINGS_PATH,
    FRIDA_INFO_PATH,
    FRIDA_MODEL_PATH,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a portable immutable RAG artifact bundle.")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "bundles")
    parser.add_argument("--bundle-id", type=str, default=None)
    parser.add_argument("--include-model", action="store_true")
    parser.add_argument("--archive", action="store_true", help="Also create bundle-id.tar.gz.")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def copy_file(source: Path, bundle_dir: Path, relative: str) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"required artifact not found: {source}")
    destination = bundle_dir / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_tree(source: Path, destination: Path) -> None:
    if not source.is_dir():
        raise FileNotFoundError(f"model directory not found: {source}")
    shutil.copytree(source, destination)


def file_manifest(bundle_dir: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in sorted(bundle_dir.rglob("*")):
        if not path.is_file() or path.name == MANIFEST_NAME:
            continue
        relative = path.relative_to(bundle_dir).as_posix()
        result[relative] = {
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return result


def main() -> None:
    args = parse_args()
    chunks = pd.read_parquet(CHUNKS_PATH)
    docs = pd.read_parquet(DOCS_PATH)
    embeddings = np.load(FRIDA_EMBEDDINGS_PATH, mmap_mode="r")

    if len(chunks) != len(embeddings):
        raise ValueError(f"chunks/embeddings mismatch: {len(chunks)} != {len(embeddings)}")

    corpus_fingerprint = sha256_file(CHUNKS_PATH)[:12]
    bundle_id = args.bundle_id or (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + corpus_fingerprint
    )
    bundle_dir = args.out_dir.resolve() / bundle_id

    if bundle_dir.exists():
        if not args.force:
            raise FileExistsError(f"bundle already exists: {bundle_dir}")
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True)

    sources = [
        (DOCS_PATH, "data/processed/docs.parquet"),
        (CHUNKS_PATH, "data/processed/chunks.parquet"),
        (CHUNK_STATS_PATH, "data/processed/chunk_stats.json"),
        (BM25_PATH, "data/indexes/bm25/bm25.pkl"),
        (BM25_DIR / "bm25_info.json", "data/indexes/bm25/bm25_info.json"),
        (FRIDA_EMBEDDINGS_PATH, "data/indexes/frida/embeddings.npy"),
        (FRIDA_INFO_PATH, "data/indexes/frida/model_info.json"),
    ]
    for source, relative in sources:
        copy_file(source, bundle_dir, relative)

    if args.include_model:
        copy_tree(FRIDA_MODEL_PATH, bundle_dir / "models" / "FRIDA")

    model_info = json.loads(FRIDA_INFO_PATH.read_text(encoding="utf-8"))
    chunk_stats = json.loads(CHUNK_STATS_PATH.read_text(encoding="utf-8"))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "bundle_id": bundle_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus": {
            "num_docs": int(len(docs)),
            "num_chunks": int(len(chunks)),
            "chunks_sha256": sha256_file(CHUNKS_PATH),
        },
        "chunking": chunk_stats,
        "embedding": {
            "model_path": model_info.get("model_path"),
            "embedding_dim": model_info.get("embedding_dim"),
            "prompt_name": model_info.get("prompt_name"),
            "normalized": model_info.get("normalized"),
            "reused_embeddings": model_info.get("reused_embeddings", 0),
            "computed_embeddings": model_info.get("computed_embeddings", len(chunks)),
            "model_included": bool(args.include_model),
        },
        "milvus": {
            "metric_type": "IP",
            "index_type": "HNSW",
            "recommended_collection": f"frida_{bundle_id.lower().replace('-', '_')}",
        },
        "files": file_manifest(bundle_dir),
    }
    (bundle_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if args.archive:
        archive_path = args.out_dir.resolve() / f"{bundle_id}.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(bundle_dir, arcname=bundle_id)
        print(f"[OK] archive: {archive_path}")

    print(f"[OK] bundle: {bundle_dir}")
    print(json.dumps(manifest["corpus"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
