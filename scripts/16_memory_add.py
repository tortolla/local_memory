from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.document_loader import discover_documents, load_document


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add files or text to the running online RAG memory."
    )
    parser.add_argument("sources", nargs="*", type=Path)
    parser.add_argument("--text", default=None)
    parser.add_argument("--source-id", default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument("--category", default=None)
    parser.add_argument("--source-group", default=None)
    parser.add_argument("--url", default=None)
    parser.add_argument("--mode", choices=["append", "upsert"], default="upsert")
    parser.add_argument(
        "--api-url",
        default=os.getenv("RAG_API_URL", "http://127.0.0.1:8000"),
    )
    parser.add_argument(
        "--api-key",
        default=(
            os.getenv("DIFY_INGEST_API_KEY")
            or os.getenv("DIFY_API_KEY")
            or ""
        ),
    )
    return parser.parse_args()


def post_json(api_url: str, api_key: str, payload: dict) -> dict:
    if not api_key:
        raise RuntimeError("DIFY_INGEST_API_KEY or DIFY_API_KEY is not configured")
    request = Request(
        f"{api_url.rstrip('/')}/memory/items",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=300) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"memory API returned HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"cannot reach memory API: {exc}") from exc


def iter_documents(sources: list[Path]):
    for raw_source in sources:
        source = raw_source.expanduser().resolve()
        if source.is_file():
            yield load_document(source, source.parent)
            continue
        if not source.is_dir():
            raise FileNotFoundError(f"input not found: {source}")
        for path in discover_documents(source):
            yield load_document(path, source)


def main() -> None:
    args = parse_args()
    if args.text is None and not args.sources:
        raise ValueError("pass files/directories or use --text")
    if args.text is not None and args.sources:
        raise ValueError("--text cannot be combined with file sources")

    if args.text is not None:
        payload = {
            "text": args.text,
            "source_id": args.source_id,
            "title": args.title,
            "category": args.category,
            "source_group": args.source_group,
            "url": args.url,
            "mode": args.mode,
        }
        result = post_json(args.api_url, args.api_key, payload)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    documents = list(iter_documents(args.sources))
    if args.source_id and len(documents) > 1:
        raise ValueError("--source-id can only be used with one file")

    for document in documents:
        payload = {
            "text": document.text,
            "source_id": args.source_id or document.doc_id,
            "title": args.title or document.title,
            "category": args.category or document.category,
            "source_group": args.source_group or document.source_group,
            "url": args.url or document.url,
            "mode": args.mode,
        }
        result = post_json(args.api_url, args.api_key, payload)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
