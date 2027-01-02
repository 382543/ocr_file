"""Persistent, rebuildable SQLite cache for semantically retrieved chunks."""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class IndexChunk:
    """One indexed evidence chunk and its embedding."""

    chunk_id: str
    source_key: str
    content: str
    metadata: dict[str, Any]
    embedding: list[float]
    similarity: float = 0.0


class LocalVectorIndex:
    """Store source-versioned vectors in an app-local SQLite cache."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def replace_source(
        self,
        source_key: str,
        source_version: str,
        model: str,
        chunks: Iterable[IndexChunk],
    ) -> None:
        """Atomically replace all chunks for one source and embedding model."""
        if not source_key or not source_version or not model:
            raise ValueError("Source key, source version, and embedding model are required.")
        chunk_list = list(chunks)
        dimension: int | None = None
        rows: list[tuple[str, str, str, str, str, str, str]] = []
        seen_ids: set[str] = set()
        for chunk in chunk_list:
            if chunk.source_key != source_key:
                raise ValueError("Every chunk must belong to the source being replaced.")
            if not chunk.chunk_id or chunk.chunk_id in seen_ids:
                raise ValueError("Chunk IDs must be non-empty and unique within a source.")
            seen_ids.add(chunk.chunk_id)
            vector = self._validated_vector(chunk.embedding, "stored embedding")
            if dimension is not None and len(vector) != dimension:
                raise ValueError("Embedding vectors for one source must have the same dimension.")
            dimension = len(vector)
            rows.append(
                (
                    chunk.chunk_id,
                    source_key,
                    source_version,
                    model,
                    chunk.content,
                    json.dumps(chunk.metadata, ensure_ascii=True, separators=(",", ":")),
                    json.dumps(vector, separators=(",", ":")),
                )
            )

        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    "DELETE FROM chunks WHERE source_key = ? AND model = ?",
                    (source_key, model),
                )
                connection.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id, source_key, source_version, model,
                        content, metadata_json, embedding_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )

    def search(
        self, query_vector: list[float], *, model: str, limit: int = 8
    ) -> list[IndexChunk]:
        """Return the top cosine-similar chunks for the selected model."""
        query = self._validated_vector(query_vector, "query embedding")
        if not model:
            raise ValueError("Embedding model is required.")
        if limit < 0:
            raise ValueError("Search limit cannot be negative.")
        if limit == 0:
            return []

        query_norm = math.sqrt(sum(value * value for value in query))
        scored: list[IndexChunk] = []
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT chunk_id, source_key, content, metadata_json, embedding_json
                FROM chunks
                WHERE model = ?
                """,
                (model,),
            ).fetchall()

        for row in rows:
            embedding = self._validated_vector(
                json.loads(row["embedding_json"]), "stored embedding"
            )
            if len(embedding) != len(query):
                raise ValueError("Query and stored embedding dimensions do not match.")
            embedding_norm = math.sqrt(sum(value * value for value in embedding))
            similarity = sum(a * b for a, b in zip(query, embedding)) / (
                query_norm * embedding_norm
            )
            scored.append(
                IndexChunk(
                    chunk_id=row["chunk_id"],
                    source_key=row["source_key"],
                    content=row["content"],
                    metadata=json.loads(row["metadata_json"]),
                    embedding=embedding,
                    similarity=similarity,
                )
            )
        scored.sort(key=lambda chunk: chunk.similarity, reverse=True)
        return scored[:limit]

    def prune_sources(self, active_source_keys: set[str]) -> None:
        """Remove cache entries for sources no longer present in the corpus."""
        with closing(self._connect()) as connection:
            with connection:
                if not active_source_keys:
                    connection.execute("DELETE FROM chunks")
                    return
                placeholders = ",".join("?" for _ in active_source_keys)
                connection.execute(
                    f"DELETE FROM chunks WHERE source_key NOT IN ({placeholders})",
                    tuple(sorted(active_source_keys)),
                )

    def source_versions(self, model: str) -> dict[str, str]:
        """Return the version currently indexed for each source/model pair."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT source_key, MAX(source_version) AS source_version
                FROM chunks
                WHERE model = ?
                GROUP BY source_key
                """,
                (model,),
            ).fetchall()
        return {row["source_key"]: row["source_version"] for row in rows}

    def _connect(self) -> sqlite3.Connection:
        """Open the local cache and lazily create its schema."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.path))
        connection.row_factory = sqlite3.Row
        try:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT NOT NULL,
                    source_key TEXT NOT NULL,
                    source_version TEXT NOT NULL,
                    model TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    PRIMARY KEY (source_key, chunk_id, model)
                );
                CREATE INDEX IF NOT EXISTS ix_chunks_source_model
                    ON chunks (source_key, model);
                CREATE INDEX IF NOT EXISTS ix_chunks_model
                    ON chunks (model);
                """
            )
            connection.commit()
        except sqlite3.Error:
            connection.close()
            raise
        return connection

    @staticmethod
    def _validated_vector(value: Any, label: str) -> list[float]:
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError(f"{label.capitalize()} must be a non-empty numeric vector.")
        vector: list[float] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"{label.capitalize()} must contain only numbers.")
            number = float(item)
            if not math.isfinite(number):
                raise ValueError(f"{label.capitalize()} must contain only finite numbers.")
            vector.append(number)
        if sum(number * number for number in vector) == 0:
            raise ValueError(f"{label.capitalize()} cannot be a zero vector.")
        return vector
