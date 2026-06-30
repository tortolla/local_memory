from __future__ import annotations

import hashlib
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Iterator

from app.retrieval.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    LIVE_MEMORY_DB_PATH,
    LONG_PIECE_OVERLAP,
    MAX_PARAGRAPH_SIZE,
)
from app.retrieval.utils import clean_text, split_text_into_chunks, tokenize_bm25


LIVE_PREFIX = "live__"
_SCHEMA_LOCK = Lock()
_INITIALIZED_PATHS: set[Path] = set()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _slug(value: str, limit: int = 60) -> str:
    value = value.lower().replace("ё", "е")
    value = re.sub(r"[^0-9a-zа-я]+", "-", value).strip("-")
    return value[:limit] or "memory"


def make_source_id(text: str, title: str | None = None) -> str:
    seed = clean_text(title or "") or clean_text(text)[:200]
    digest = hashlib.sha256(clean_text(text).encode("utf-8")).hexdigest()[:12]
    return f"{_slug(seed, 40)}-{digest}"


def make_doc_id(source_id: str) -> str:
    digest = hashlib.sha1(source_id.encode("utf-8")).hexdigest()[:10]
    return f"live-{_slug(source_id, 50)}-{digest}"


def _context_prefix(
    *,
    title: str,
    category: str,
    source_group: str,
    url: str | None,
) -> str:
    lines = [
        f"Категория: {category}",
        f"Группа источника: {source_group}",
        f"Документ: {title}",
    ]
    if url:
        lines.append(f"Источник: {url}")
    return "\n".join(lines)


def build_live_chunks(
    *,
    source_id: str,
    text: str,
    title: str,
    category: str,
    source_group: str,
    url: str | None,
    start_chunk_ix: int = 0,
    existing_hash_counts: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    text = clean_text(text)
    if not text:
        raise ValueError("Пустой текст памяти")

    doc_id = make_doc_id(source_id)
    prefix = _context_prefix(
        title=title,
        category=category,
        source_group=source_group,
        url=url,
    )
    pieces = split_text_into_chunks(
        text,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        max_paragraph_size=MAX_PARAGRAPH_SIZE,
        long_piece_overlap=LONG_PIECE_OVERLAP,
    )
    counts = dict(existing_hash_counts or {})
    rows: list[dict[str, Any]] = []
    created_at = _now()

    for offset, piece in enumerate(pieces):
        content_hash = hashlib.sha256(piece.encode("utf-8")).hexdigest()
        occurrence = counts.get(content_hash, 0)
        counts[content_hash] = occurrence + 1
        chunk_id = (
            f"{LIVE_PREFIX}{_slug(doc_id, 70)}__"
            f"{content_hash[:16]}__{occurrence}"
        )
        chunk_text = f"{prefix}\n\n{piece}" if prefix else piece
        rows.append({
            "chunk_id": chunk_id,
            "source_id": source_id,
            "doc_id": doc_id,
            "chunk_ix": start_chunk_ix + offset,
            "title": title,
            "category": category,
            "source_group": source_group,
            "url": url,
            "chunk_text": chunk_text,
            "content_hash": content_hash,
            "created_at": created_at,
        })

    return rows


class LiveMemoryStore:
    def __init__(self, path: Path | str = LIVE_MEMORY_DB_PATH):
        self.path = Path(path).resolve()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        database_existed = self.path.exists()
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        connection.execute("PRAGMA foreign_keys = ON")
        if not database_existed or self.path not in _INITIALIZED_PATHS:
            with _SCHEMA_LOCK:
                if not database_existed or self.path not in _INITIALIZED_PATHS:
                    connection.execute("PRAGMA journal_mode = WAL")
                    self._ensure_schema(connection)
                    connection.commit()
                    _INITIALIZED_PATHS.add(self.path)
        return connection

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
        finally:
            connection.close()

    @staticmethod
    def _ensure_schema(connection: sqlite3.Connection) -> None:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS memory_sources (
                source_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                category TEXT NOT NULL,
                source_group TEXT NOT NULL,
                url TEXT,
                original_text TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS memory_chunks (
                chunk_id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL REFERENCES memory_sources(source_id) ON DELETE CASCADE,
                doc_id TEXT NOT NULL,
                chunk_ix INTEGER NOT NULL,
                title TEXT NOT NULL,
                category TEXT NOT NULL,
                source_group TEXT NOT NULL,
                url TEXT,
                chunk_text TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(source_id, chunk_ix)
            );

            CREATE INDEX IF NOT EXISTS idx_memory_chunks_source
                ON memory_chunks(source_id);
            CREATE INDEX IF NOT EXISTS idx_memory_chunks_doc
                ON memory_chunks(doc_id, chunk_ix);

            CREATE VIRTUAL TABLE IF NOT EXISTS memory_chunks_fts USING fts5(
                chunk_id UNINDEXED,
                chunk_text,
                title,
                category,
                source_group,
                tokenize = 'unicode61 remove_diacritics 2'
            );
            """
        )

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def get_source(self, source_id: str) -> dict[str, Any] | None:
        with self.connection() as connection:
            row = connection.execute(
                "SELECT * FROM memory_sources WHERE source_id = ?",
                (source_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_sources(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT s.source_id, s.doc_id, s.title, s.category, s.source_group,
                       s.url, s.created_at, s.updated_at, COUNT(c.chunk_id) AS chunks
                FROM memory_sources s
                LEFT JOIN memory_chunks c ON c.source_id = s.source_id
                GROUP BY s.source_id
                ORDER BY s.updated_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]

    def source_chunk_state(
        self,
        connection: sqlite3.Connection,
        source_id: str,
    ) -> tuple[list[str], int, dict[str, int]]:
        rows = connection.execute(
            """
            SELECT chunk_id, chunk_ix, content_hash
            FROM memory_chunks
            WHERE source_id = ?
            ORDER BY chunk_ix
            """,
            (source_id,),
        ).fetchall()
        counts: dict[str, int] = {}
        for row in rows:
            value = str(row["content_hash"])
            counts[value] = counts.get(value, 0) + 1
        next_ix = (max((int(row["chunk_ix"]) for row in rows), default=-1) + 1)
        return [str(row["chunk_id"]) for row in rows], next_ix, counts

    @staticmethod
    def replace_source_in_transaction(
        connection: sqlite3.Connection,
        *,
        source_id: str,
        doc_id: str,
        title: str,
        category: str,
        source_group: str,
        url: str | None,
        original_text: str,
        chunks: list[dict[str, Any]],
        mode: str,
    ) -> None:
        now = _now()
        existing = connection.execute(
            "SELECT created_at, original_text FROM memory_sources WHERE source_id = ?",
            (source_id,),
        ).fetchone()
        created_at = str(existing["created_at"]) if existing else now
        stored_text = original_text
        if mode == "append" and existing:
            stored_text = (
                str(existing["original_text"]).rstrip()
                + "\n\n"
                + original_text.lstrip()
            )

        connection.execute(
            """
            INSERT INTO memory_sources (
                source_id, doc_id, title, category, source_group, url,
                original_text, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id) DO UPDATE SET
                doc_id = excluded.doc_id,
                title = excluded.title,
                category = excluded.category,
                source_group = excluded.source_group,
                url = excluded.url,
                original_text = excluded.original_text,
                updated_at = excluded.updated_at
            """,
            (
                source_id, doc_id, title, category, source_group, url,
                stored_text, created_at, now,
            ),
        )

        if mode == "upsert":
            old_ids = [
                str(row["chunk_id"])
                for row in connection.execute(
                    "SELECT chunk_id FROM memory_chunks WHERE source_id = ?",
                    (source_id,),
                )
            ]
            if old_ids:
                connection.executemany(
                    "DELETE FROM memory_chunks_fts WHERE chunk_id = ?",
                    [(chunk_id,) for chunk_id in old_ids],
                )
            connection.execute(
                "DELETE FROM memory_chunks WHERE source_id = ?",
                (source_id,),
            )

        for chunk in chunks:
            connection.execute(
                """
                INSERT INTO memory_chunks (
                    chunk_id, source_id, doc_id, chunk_ix, title, category,
                    source_group, url, chunk_text, content_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk["chunk_id"], chunk["source_id"], chunk["doc_id"],
                    chunk["chunk_ix"], chunk["title"], chunk["category"],
                    chunk["source_group"], chunk["url"], chunk["chunk_text"],
                    chunk["content_hash"], chunk["created_at"],
                ),
            )
            connection.execute(
                """
                INSERT INTO memory_chunks_fts (
                    chunk_id, chunk_text, title, category, source_group
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    chunk["chunk_id"], chunk["chunk_text"], chunk["title"],
                    chunk["category"], chunk["source_group"],
                ),
            )

    def delete_source_in_transaction(
        self,
        connection: sqlite3.Connection,
        source_id: str,
    ) -> list[str]:
        chunk_ids = [
            str(row["chunk_id"])
            for row in connection.execute(
                "SELECT chunk_id FROM memory_chunks WHERE source_id = ?",
                (source_id,),
            )
        ]
        if not chunk_ids:
            return []
        connection.executemany(
            "DELETE FROM memory_chunks_fts WHERE chunk_id = ?",
            [(chunk_id,) for chunk_id in chunk_ids],
        )
        connection.execute(
            "DELETE FROM memory_sources WHERE source_id = ?",
            (source_id,),
        )
        return chunk_ids

    def lexical_search_rows(self, query: str, limit: int) -> list[dict[str, Any]]:
        tokens = list(dict.fromkeys(tokenize_bm25(query)))[:100]
        if not tokens or limit <= 0 or not self.path.exists():
            return []
        fts_query = " OR ".join(f'"{token}"' for token in tokens)

        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT c.*, bm25(memory_chunks_fts, 0.0, 1.0, 0.2, 0.2, 0.2)
                    AS fts_rank
                FROM memory_chunks_fts
                JOIN memory_chunks c
                  ON c.chunk_id = memory_chunks_fts.chunk_id
                WHERE memory_chunks_fts MATCH ?
                ORDER BY fts_rank ASC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
        result = [dict(row) for row in rows]
        count = len(result)
        for rank, row in enumerate(result):
            row["bm25_score_raw"] = -float(row.pop("fts_rank"))
            row["bm25_score"] = (
                1.0 if count == 1 else 1.0 - (rank / (count - 1))
            )
            row["txt_path"] = None
            row["meta_file"] = None
            row["memory_layer"] = "live"
        return result

    def lexical_search(self, query: str, limit: int) -> Any:
        import pandas as pd

        rows = self.lexical_search_rows(query, limit)
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def chunks_by_ids(self, chunk_ids: list[str]) -> Any:
        import pandas as pd

        if not chunk_ids or not self.path.exists():
            return pd.DataFrame()
        rows = []
        with self.connection() as connection:
            for start in range(0, len(chunk_ids), 500):
                batch = chunk_ids[start:start + 500]
                placeholders = ",".join("?" for _ in batch)
                rows.extend(connection.execute(
                    f"SELECT * FROM memory_chunks WHERE chunk_id IN ({placeholders})",
                    batch,
                ).fetchall())
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame([dict(row) for row in rows])
        df["txt_path"] = None
        df["meta_file"] = None
        df["memory_layer"] = "live"
        return df

    def chunks_by_doc(self, doc_id: str) -> Any:
        import pandas as pd

        if not self.path.exists():
            return pd.DataFrame()
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM memory_chunks
                WHERE doc_id = ?
                ORDER BY chunk_ix
                """,
                (doc_id,),
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows]) if rows else pd.DataFrame()

    def stats(self) -> dict[str, int]:
        if not self.path.exists():
            return {"sources": 0, "chunks": 0}
        with self.connection() as connection:
            sources = connection.execute(
                "SELECT COUNT(*) FROM memory_sources"
            ).fetchone()[0]
            chunks = connection.execute(
                "SELECT COUNT(*) FROM memory_chunks"
            ).fetchone()[0]
        return {"sources": int(sources), "chunks": int(chunks)}
