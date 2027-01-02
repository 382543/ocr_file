from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from src.assistant.index import IndexChunk, LocalVectorIndex


class LocalVectorIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="assistant_index_"))
        self.path = self.tmp_dir / "assistant_index.sqlite3"
        self.index = LocalVectorIndex(self.path)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def chunk(
        self,
        chunk_id: str,
        source_key: str,
        content: str,
        embedding: list[float],
    ) -> IndexChunk:
        return IndexChunk(
            chunk_id=chunk_id,
            source_key=source_key,
            content=content,
            metadata={"source": source_key},
            embedding=embedding,
        )

    def test_search_ranks_vectors_and_survives_reopen(self) -> None:
        self.index.replace_source(
            "document:4",
            "v1",
            "embed-a",
            [
                self.chunk("skills", "document:4", "Python and SQL", [1.0, 0.0]),
                self.chunk("billing", "document:4", "Electricity bill", [0.0, 1.0]),
            ],
        )

        reopened = LocalVectorIndex(self.path)
        results = reopened.search([0.9, 0.1], model="embed-a", limit=1)

        self.assertEqual(results[0].chunk_id, "skills")
        self.assertGreater(results[0].similarity, 0.9)
        self.assertEqual(reopened.source_versions("embed-a"), {"document:4": "v1"})

    def test_replacing_source_version_removes_old_chunks_atomically(self) -> None:
        self.index.replace_source(
            "document:4",
            "v1",
            "embed-a",
            [self.chunk("old", "document:4", "old contents", [1.0, 0.0])],
        )
        self.index.replace_source(
            "document:4",
            "v2",
            "embed-a",
            [self.chunk("new", "document:4", "new contents", [0.0, 1.0])],
        )

        results = self.index.search([0.0, 1.0], model="embed-a", limit=10)

        self.assertEqual([item.chunk_id for item in results], ["new"])
        self.assertEqual(self.index.source_versions("embed-a"), {"document:4": "v2"})

    def test_search_never_mixes_embedding_models(self) -> None:
        self.index.replace_source(
            "document:4",
            "v1",
            "embed-a",
            [self.chunk("a", "document:4", "model a", [1.0, 0.0])],
        )
        self.index.replace_source(
            "document:5",
            "v1",
            "embed-b",
            [self.chunk("b", "document:5", "model b", [0.0, 1.0])],
        )

        results = self.index.search([0.0, 1.0], model="embed-a", limit=10)

        self.assertEqual([item.chunk_id for item in results], ["a"])

    def test_prune_removes_sources_missing_from_current_corpus(self) -> None:
        for source_key in ("document:4", "workbook:expenses"):
            self.index.replace_source(
                source_key,
                "v1",
                "embed-a",
                [self.chunk("chunk-0", source_key, source_key, [1.0, 0.0])],
            )

        self.index.prune_sources({"workbook:expenses"})

        results = self.index.search([1.0, 0.0], model="embed-a", limit=10)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].source_key, "workbook:expenses")

    def test_invalid_vectors_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.index.replace_source(
                "document:4",
                "v1",
                "embed-a",
                [self.chunk("empty", "document:4", "invalid", [0.0, 0.0])],
            )
        with self.assertRaises(ValueError):
            self.index.search([0.0, 0.0], model="embed-a", limit=1)


if __name__ == "__main__":
    unittest.main()
