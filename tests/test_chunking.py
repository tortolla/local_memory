from __future__ import annotations

import unittest

from app.retrieval.utils import split_long_piece, split_text_into_chunks


class ChunkingTest(unittest.TestCase):
    def test_paragraph_up_to_hard_limit_is_kept_whole(self) -> None:
        paragraph = "а" * 1500

        self.assertEqual(split_long_piece(paragraph), [paragraph])

    def test_oversized_sentence_is_hard_limited(self) -> None:
        paragraph = "а" * 3200

        pieces = split_long_piece(paragraph, max_piece_size=1500, overlap=150)

        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(len(piece) <= 1500 for piece in pieces))

    def test_short_neighboring_paragraphs_can_share_a_chunk(self) -> None:
        text = ("Первый смысловой абзац. " * 10) + "\n\n" + (
            "Второй смысловой абзац. " * 10
        )

        chunks = split_text_into_chunks(text)

        self.assertEqual(len(chunks), 1)
        self.assertIn("\n\n", chunks[0])


if __name__ == "__main__":
    unittest.main()
