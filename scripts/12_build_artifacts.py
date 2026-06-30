from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.config import CHUNKS_PATH, FRIDA_EMBEDDINGS_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build chunks, BM25, embeddings and a portable artifact bundle without starting Milvus."
    )
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "bundles")
    parser.add_argument("--bundle-id", default=None)
    parser.add_argument("--include-model", action="store_true")
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--no-reuse", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    return parser.parse_args()


def run(*parts: str) -> None:
    command = [sys.executable, *parts]
    print("\n[RUN]", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)


def main() -> None:
    args = parse_args()

    with tempfile.TemporaryDirectory(prefix="rag-memory-reuse-") as temp:
        temp_dir = Path(temp)
        old_chunks = temp_dir / "chunks.parquet"
        old_embeddings = temp_dir / "embeddings.npy"
        can_reuse = (
            not args.no_reuse
            and CHUNKS_PATH.is_file()
            and FRIDA_EMBEDDINGS_PATH.is_file()
        )
        if can_reuse:
            shutil.copy2(CHUNKS_PATH, old_chunks)
            shutil.copy2(FRIDA_EMBEDDINGS_PATH, old_embeddings)
            print("[INFO] previous chunks and embeddings saved for incremental reuse")

        if not args.skip_validation:
            run("scripts/02_validate_raw_data.py")
        run("scripts/03_build_chunks.py")
        run("scripts/04_build_bm25.py")

        embedding_args = [
            "scripts/05_build_frida_embeddings.py",
            "--device", args.device,
            "--batch-size", str(args.batch_size),
        ]
        if can_reuse:
            embedding_args.extend([
                "--reuse-chunks-path", str(old_chunks),
                "--reuse-embeddings-path", str(old_embeddings),
            ])
        run(*embedding_args)
        run("scripts/07_validate_indexes.py")

        package_args = [
            "scripts/09_package_artifacts.py",
            "--out-dir", str(args.out_dir),
        ]
        if args.bundle_id:
            package_args.extend(["--bundle-id", args.bundle_id])
        if args.include_model:
            package_args.append("--include-model")
        if args.archive:
            package_args.append("--archive")
        run(*package_args)


if __name__ == "__main__":
    main()
