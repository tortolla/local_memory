from __future__ import annotations

import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from app.live_memory import LiveMemoryStore


class LiveMemoryServiceTest(unittest.TestCase):
    def test_append_upsert_and_delete_without_rebuild(self) -> None:
        inserted: list[list[str]] = []
        deleted: list[list[str]] = []
        fake_vectors = types.ModuleType("app.live_memory_vectors")
        fake_vectors.encode_live_chunks = lambda chunks: [None] * len(chunks)
        fake_vectors.insert_live_vectors = lambda chunks, embeddings: inserted.append(
            [chunk["chunk_id"] for chunk in chunks]
        )
        fake_vectors.delete_live_vectors = lambda chunk_ids: deleted.append(list(chunk_ids))

        with patch.dict(sys.modules, {"app.live_memory_vectors": fake_vectors}):
            sys.modules.pop("app.live_memory_service", None)
            service = importlib.import_module("app.live_memory_service")

            with tempfile.TemporaryDirectory() as temp_dir:
                store = LiveMemoryStore(Path(temp_dir) / "memory.sqlite3")
                first = service.upsert_live_memory(
                    source_id="global",
                    text="Первый факт о проекте.",
                    title="Глобальная память",
                    mode="append",
                    store=store,
                )
                second = service.upsert_live_memory(
                    source_id="global",
                    text="Второй факт без пересборки.",
                    mode="append",
                    store=store,
                )

                self.assertEqual(first["chunks_added"], 1)
                self.assertEqual(second["chunks_added"], 1)
                self.assertEqual(store.stats()["chunks"], 2)

                replaced = service.upsert_live_memory(
                    source_id="global",
                    text="Полностью обновлённая память.",
                    title="Глобальная память",
                    mode="upsert",
                    store=store,
                )

                self.assertEqual(replaced["chunks_removed"], 2)
                self.assertEqual(store.stats()["chunks"], 1)

                removed = service.delete_live_memory("global", store=store)

                self.assertEqual(removed["chunks_removed"], 1)
                self.assertEqual(store.stats(), {"sources": 0, "chunks": 0})
                self.assertEqual(len(inserted), 3)
                self.assertTrue(any(len(batch) == 2 for batch in deleted))


if __name__ == "__main__":
    unittest.main()
