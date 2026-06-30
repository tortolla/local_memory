from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.artifact_bundle import extract_bundle_archive, validate_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate, install and load a RAG bundle into a versioned Milvus collection."
    )
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--releases-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "releases")
    parser.add_argument("--current-link", type=Path, default=PROJECT_ROOT / "artifacts" / "current")
    parser.add_argument("--host", default=os.getenv("MILVUS_HOST", "localhost"))
    parser.add_argument("--port", default=os.getenv("MILVUS_PORT", "19530"))
    parser.add_argument("--collection", default=None)
    parser.add_argument("--skip-milvus", action="store_true")
    parser.add_argument("--force-copy", action="store_true")
    return parser.parse_args()


def safe_collection_name(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_]", "_", value.lower())
    if cleaned and cleaned[0].isdigit():
        cleaned = "bundle_" + cleaned
    return (cleaned[:240] or "frida_bundle")


def env_line(key: str, value: object) -> str:
    return f"{key}={shlex.quote(str(value))}"


def main() -> None:
    args = parse_args()
    source_arg = args.bundle.resolve()

    with ExitStack() as stack:
        if source_arg.is_dir():
            source = source_arg
        elif source_arg.is_file() and (
            source_arg.name.endswith(".tar.gz")
            or source_arg.suffix.lower() in {".tgz", ".tar"}
        ):
            temp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="rag-memory-bundle-")))
            source = extract_bundle_archive(source_arg, temp_dir)
            print(f"[OK] extracted archive: {source_arg}")
        else:
            raise FileNotFoundError(
                f"bundle must be a directory or .tar.gz/.tgz/.tar archive: {source_arg}"
            )

        manifest = validate_bundle(source)
        bundle_id = str(manifest["bundle_id"])
        release = args.releases_dir.resolve() / bundle_id

        if release.exists() and args.force_copy:
            shutil.rmtree(release)
        if not release.exists():
            release.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, release)
        validate_bundle(release)

        collection = args.collection or manifest.get("milvus", {}).get("recommended_collection")
        collection = safe_collection_name(collection or f"frida_{bundle_id}")

        chunks = release / "data" / "processed" / "chunks.parquet"
        embeddings = release / "data" / "indexes" / "frida" / "embeddings.npy"

        if not args.skip_milvus:
            command = [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "06_load_milvus.py"),
                "--mode", "server",
                "--host", str(args.host),
                "--port", str(args.port),
                "--collection", collection,
                "--chunks-path", str(chunks),
                "--embeddings-path", str(embeddings),
                "--drop-existing",
                "--batch-size", "5000",
            ]
            subprocess.run(command, check=True, cwd=PROJECT_ROOT)

        model_in_bundle = release / "models" / "FRIDA"
        model_path = model_in_bundle if model_in_bundle.is_dir() else Path(
            os.getenv("FRIDA_MODEL_PATH", PROJECT_ROOT / "models" / "FRIDA")
        ).resolve()
        if not model_path.is_dir():
            raise FileNotFoundError(
                "FRIDA model is required for query embeddings. "
                "Build with --include-model or set FRIDA_MODEL_PATH on the serving server."
            )
        runtime_env = release / "runtime.env"
        runtime_env.write_text(
            "\n".join([
                env_line("BUNDLE_ID", bundle_id),
                env_line("DOCS_PATH", release / "data/processed/docs.parquet"),
                env_line("CHUNKS_PATH", chunks),
                env_line("CHUNK_STATS_PATH", release / "data/processed/chunk_stats.json"),
                env_line("BM25_PATH", release / "data/indexes/bm25/bm25.pkl"),
                env_line("FRIDA_EMBEDDINGS_PATH", embeddings),
                env_line("FRIDA_INFO_PATH", release / "data/indexes/frida/model_info.json"),
                env_line("FRIDA_MODEL_PATH", model_path),
                env_line("VECTOR_BACKEND", "milvus"),
                env_line("MILVUS_HOST", args.host),
                env_line("MILVUS_PORT", args.port),
                env_line("MILVUS_COLLECTION", collection),
                "",
            ]),
            encoding="utf-8",
        )

        current_link = args.current_link.absolute()
        current_link.parent.mkdir(parents=True, exist_ok=True)
        temporary_link = current_link.with_name(current_link.name + ".next")
        if temporary_link.exists() or temporary_link.is_symlink():
            temporary_link.unlink()
        temporary_link.symlink_to(release, target_is_directory=True)
        temporary_link.replace(current_link)

        print(f"[OK] deployed bundle: {bundle_id}")
        print(f"[OK] active release: {current_link} -> {release}")
        print(f"[OK] Milvus collection: {collection}")


if __name__ == "__main__":
    main()
