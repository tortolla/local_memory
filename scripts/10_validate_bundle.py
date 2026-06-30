from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.artifact_bundle import validate_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate all files and hashes in a RAG bundle.")
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    manifest = validate_bundle(args.bundle)
    print("[OK] bundle is valid")
    print(json.dumps({
        "bundle_id": manifest["bundle_id"],
        "created_at": manifest["created_at"],
        "corpus": manifest["corpus"],
        "embedding": manifest["embedding"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
