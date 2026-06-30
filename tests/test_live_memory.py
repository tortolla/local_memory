from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.live_memory import LiveMemoryStore, build_live_chunks, make_doc_id


class LiveMemoryStoreTest(unittest.TestCase):
    def test_upsert_append_search_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            store = LiveMemoryStore(Path(temp_dir) / "memory.sqlite3")
            source_id = "global-memory"
            first = build_live_chunks(
                source_id=source_id,
                text="Проект использует гибридный поиск по базе знаний.",
                title="Глобальная память",
                category="memory",
                source_group="online",
                url=None,
            )
            with store.transaction() as connection:
                store.replace_source_in_transaction(
                    connection,
                    source_id=source_id,
                    doc_id=make_doc_id(source_id),
                    title="Глобальная память",
                    category="memory",
                    source_group="online",
                    url=None,
                    original_text="Первый текст",
                    chunks=first,
                    mode="upsert",
                )

            self.assertEqual(store.stats(), {"sources": 1, "chunks": 1})
            self.assertEqual(
                store.lexical_search_rows("гибридный поиск", 10)[0]["source_id"],
                source_id,
            )

            with store.transaction() as connection:
                _, next_ix, counts = store.source_chunk_state(connection, source_id)
                second = build_live_chunks(
                    source_id=source_id,
                    text="Новые записи добавляются без пересборки основной базы.",
                    title="Глобальная память",
                    category="memory",
                    source_group="online",
                    url=None,
                    start_chunk_ix=next_ix,
                    existing_hash_counts=counts,
                )
                store.replace_source_in_transaction(
                    connection,
                    source_id=source_id,
                    doc_id=make_doc_id(source_id),
                    title="Глобальная память",
                    category="memory",
                    source_group="online",
                    url=None,
                    original_text="Второй текст",
                    chunks=second,
                    mode="append",
                )

            self.assertEqual(store.stats(), {"sources": 1, "chunks": 2})
            self.assertTrue(store.lexical_search_rows("пересборки", 10))

            with store.transaction() as connection:
                removed = store.delete_source_in_transaction(connection, source_id)

            self.assertEqual(len(removed), 2)
            self.assertEqual(store.stats(), {"sources": 0, "chunks": 0})
            self.assertEqual(store.lexical_search_rows("гибридный", 10), [])


if __name__ == "__main__":
    unittest.main()
