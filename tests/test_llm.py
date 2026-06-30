from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

from app.llm import LLMConfig, chat_completion


class LLMTest(unittest.TestCase):
    def test_config_reads_openrouter_defaults(self) -> None:
        with patch.dict(os.environ, {"LLM_API_KEY": "secret"}, clear=True):
            config = LLMConfig.from_env()

        self.assertEqual(config.provider, "openrouter")
        self.assertEqual(config.base_url, "https://openrouter.ai/api/v1")
        self.assertEqual(config.model, "~openai/gpt-latest")

    def test_missing_key_is_rejected(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                LLMConfig.from_env()

    @patch("app.llm.urlopen")
    def test_chat_completion_parses_answer(self, urlopen_mock: MagicMock) -> None:
        response = MagicMock()
        response.read.return_value = __import__("json").dumps({
            "id": "generation-1",
            "model": "provider/model",
            "choices": [{"message": {"content": "Ответ [1]"}}],
            "usage": {"total_tokens": 42},
        }).encode("utf-8")
        urlopen_mock.return_value.__enter__.return_value = response

        with patch.dict(os.environ, {"LLM_API_KEY": "secret"}, clear=True):
            result = chat_completion(
                messages=[{"role": "user", "content": "Вопрос"}],
            )

        self.assertEqual(result.content, "Ответ [1]")
        self.assertEqual(result.model, "provider/model")
        self.assertEqual(result.usage, {"total_tokens": 42})


if __name__ == "__main__":
    unittest.main()
