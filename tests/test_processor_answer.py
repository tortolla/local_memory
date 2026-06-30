from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from app.llm import LLMResult
from app.processor import process_answer


class ProcessorAnswerTest(unittest.TestCase):
    @patch("app.processor.chat_completion")
    @patch("app.processor.process_search")
    def test_answer_prompt_is_domain_neutral(
        self,
        process_search_mock: MagicMock,
        chat_completion_mock: MagicMock,
    ) -> None:
        process_search_mock.return_value = {
            "items": [
                {
                    "doc_id": "doc-1",
                    "chunk_id": "doc-1::0",
                    "chunk_ix": 0,
                    "title": "Правила поддержки",
                    "category": "support",
                    "hybrid_score": 0.9,
                    "url": None,
                    "chunk_text": "Заявки с высоким приоритетом передаются старшему оператору.",
                }
            ]
        }
        chat_completion_mock.return_value = LLMResult(
            content="Срочные заявки передаются старшему оператору. [1]",
            model="test-model",
            usage=None,
            response_id=None,
        )

        response = process_answer(query="Что делать со срочной заявкой?", top_k=1)

        self.assertEqual(response["answer"], "Срочные заявки передаются старшему оператору. [1]")
        messages = chat_completion_mock.call_args.kwargs["messages"]
        system_prompt = messages[0]["content"].lower()
        self.assertIn("rag-ассистент", system_prompt)
        self.assertNotIn("юрид", system_prompt)
        self.assertNotIn("консультац", system_prompt)


if __name__ == "__main__":
    unittest.main()
