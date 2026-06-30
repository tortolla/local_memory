from __future__ import annotations

from threading import RLock
from typing import Any

from app.live_memory import (
    LiveMemoryStore,
    build_live_chunks,
    make_doc_id,
    make_source_id,
)
from app.live_memory_vectors import (
    delete_live_vectors,
    encode_live_chunks,
    insert_live_vectors,
)
from app.retrieval.utils import clean_text


_WRITE_LOCK = RLock()


def upsert_live_memory(
    *,
    text: str,
    source_id: str | None = None,
    title: str | None = None,
    category: str | None = None,
    source_group: str | None = None,
    url: str | None = None,
    mode: str = "append",
    store: LiveMemoryStore | None = None,
) -> dict[str, Any]:
    if mode not in {"append", "upsert"}:
        raise ValueError("mode must be 'append' or 'upsert'")
    text = clean_text(text)
    if not text:
        raise ValueError("Пустой текст памяти")

    store = store or LiveMemoryStore()
    source_id = clean_text(source_id or "") or make_source_id(text, title)

    with _WRITE_LOCK:
        existing = store.get_source(source_id)
        if mode == "append" and existing:
            resolved_title = str(existing["title"])
            resolved_category = str(existing["category"])
            resolved_group = str(existing["source_group"])
            resolved_url = existing.get("url")
        else:
            resolved_title = clean_text(title or "") or source_id
            resolved_category = clean_text(category or "") or "memory"
            resolved_group = clean_text(source_group or "") or "online"
            resolved_url = url

        with store.connection() as connection:
            old_ids, next_ix, hash_counts = store.source_chunk_state(
                connection,
                source_id,
            )
        if mode == "upsert":
            start_ix = 0
            hash_counts = {}
        else:
            start_ix = next_ix

        chunks = build_live_chunks(
            source_id=source_id,
            text=text,
            title=resolved_title,
            category=resolved_category,
            source_group=resolved_group,
            url=resolved_url,
            start_chunk_ix=start_ix,
            existing_hash_counts=hash_counts,
        )
        embeddings = encode_live_chunks(chunks)
        new_ids = [str(chunk["chunk_id"]) for chunk in chunks]

        try:
            insert_live_vectors(chunks, embeddings)
            with store.transaction() as connection:
                store.replace_source_in_transaction(
                    connection,
                    source_id=source_id,
                    doc_id=make_doc_id(source_id),
                    title=resolved_title,
                    category=resolved_category,
                    source_group=resolved_group,
                    url=resolved_url,
                    original_text=text,
                    chunks=chunks,
                    mode=mode,
                )
        except Exception:
            delete_live_vectors(new_ids)
            raise

        obsolete_ids = (
            [chunk_id for chunk_id in old_ids if chunk_id not in set(new_ids)]
            if mode == "upsert"
            else []
        )
        delete_live_vectors(obsolete_ids)

    return {
        "ok": True,
        "mode": mode,
        "source_id": source_id,
        "doc_id": make_doc_id(source_id),
        "chunks_added": len(chunks),
        "chunks_removed": len(obsolete_ids),
    }


def delete_live_memory(
    source_id: str,
    *,
    store: LiveMemoryStore | None = None,
) -> dict[str, Any]:
    source_id = clean_text(source_id)
    if not source_id:
        raise ValueError("Пустой source_id")
    store = store or LiveMemoryStore()

    with _WRITE_LOCK:
        with store.transaction() as connection:
            chunk_ids = store.delete_source_in_transaction(connection, source_id)
        if not chunk_ids:
            raise ValueError(f"source_id not found: {source_id}")
        delete_live_vectors(chunk_ids)

    return {
        "ok": True,
        "source_id": source_id,
        "chunks_removed": len(chunk_ids),
    }
