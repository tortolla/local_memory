from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app.document_loader import discover_documents, load_document


class DocumentLoaderTest(unittest.TestCase):
    def test_flat_markdown_gets_automatic_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            path = root / "Регламент поддержки.md"
            path.write_text(
                "# Регламент поддержки\n\nЗаявки обрабатываются по очереди. "
                "Срочные заявки передаются старшему оператору.",
                encoding="utf-8",
            )

            document = load_document(path, root)

            self.assertEqual(document.title, "Регламент поддержки")
            self.assertEqual(document.category, "documents")
            self.assertEqual(document.source_group, "inbox")
            self.assertTrue(document.doc_id.startswith("регламент-поддержки-"))
            self.assertIn("заявки", document.key_words)

    def test_subfolders_and_front_matter_override_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            folder = root / "support" / "priority"
            folder.mkdir(parents=True)
            path = folder / "rules.md"
            path.write_text(
                "---\n"
                "title: Правила эскалации\n"
                "category: support\n"
                "keywords: [эскалация, приоритет клиента]\n"
                "---\n\n"
                "Текст правил поддержки.",
                encoding="utf-8",
            )

            document = load_document(path, root)

            self.assertEqual(document.title, "Правила эскалации")
            self.assertEqual(document.category, "support")
            self.assertEqual(document.source_group, "priority")
            self.assertEqual(
                document.key_words,
                ["эскалация", "приоритет клиента"],
            )

    def test_discovery_ignores_unsupported_and_temporary_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "note.txt").write_text("Рабочий текст", encoding="utf-8")
            (root / "image.png").write_bytes(b"png")
            (root / "~$draft.docx").write_bytes(b"temporary")

            found = discover_documents(root)

            self.assertEqual([path.name for path in found], ["note.txt"])

    def test_generic_json_message_history_is_rendered(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            path = root / "history.json"
            path.write_text(
                json.dumps({
                    "messages": [
                        {"role": "user", "content": "Когда обновляется база знаний?"},
                        {"role": "assistant", "content": "Проверим регламент обновления."},
                    ]
                }, ensure_ascii=False),
                encoding="utf-8",
            )

            document = load_document(path, root)

            self.assertIn("Пользователь: Когда обновляется база знаний?", document.text)
            self.assertIn("Ассистент: Проверим регламент обновления.", document.text)

    def test_chatgpt_mapping_history_is_sorted_by_time(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            path = root / "chatgpt.json"
            path.write_text(
                json.dumps({
                    "mapping": {
                        "later": {
                            "message": {
                                "author": {"role": "assistant"},
                                "create_time": 20,
                                "content": {"parts": ["Второе сообщение"]},
                            }
                        },
                        "earlier": {
                            "message": {
                                "author": {"role": "user"},
                                "create_time": 10,
                                "content": {"parts": ["Первое сообщение"]},
                            }
                        },
                    }
                }, ensure_ascii=False),
                encoding="utf-8",
            )

            document = load_document(path, root)

            self.assertLess(
                document.text.index("Первое сообщение"),
                document.text.index("Второе сообщение"),
            )


if __name__ == "__main__":
    unittest.main()
