"""Build, refresh, and search a local semantic corpus of stored records."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import select

from src.assistant.client import LMStudioClient
from src.assistant.index import IndexChunk, LocalVectorIndex
from src.db.orm import DocumentRecord
from src.db.repository import DigitizationRepository
from src.excel_ai.store import ExcelStore
from src.models import StoredExcelFile

_DOCUMENT_CHUNK_SIZE = 1200
_DOCUMENT_CHUNK_OVERLAP = 150
_EMBEDDING_BATCH_SIZE = 32


@dataclass(frozen=True)
class _DocumentSource:
    source_key: str
    source_version: str
    document_id: int
    file_name: str
    doc_type: str
    status: str
    content: str


class AssistantCorpus:
    """Synchronize stored OCR/workbook content into the local vector index."""

    def __init__(
        self,
        repository: DigitizationRepository,
        excel_store: ExcelStore,
        index: LocalVectorIndex,
        embedding_client: LMStudioClient,
    ) -> None:
        self.repository = repository
        self.excel_store = excel_store
        self.index = index
        self.embedding_client = embedding_client

    def refresh(self) -> None:
        """Index changed sources and remove sources no longer in storage."""
        documents = self._read_documents()
        workbooks = self.excel_store.list_files()
        active_source_keys = {document.source_key for document in documents}
        active_source_keys.update(self._workbook_key(workbook) for workbook in workbooks)
        self.index.prune_sources(active_source_keys)

        model = self.embedding_client.embedding_model
        indexed_versions = self.index.source_versions(model)
        for document in documents:
            if indexed_versions.get(document.source_key) == document.source_version:
                continue
            self._index_document(document, model)

        for workbook in workbooks:
            source_key = self._workbook_key(workbook)
            source_version = self._workbook_version(workbook)
            if indexed_versions.get(source_key) == source_version:
                continue
            self._index_workbook(workbook, source_key, source_version, model)

    def search(self, question: str, *, limit: int = 8) -> list[IndexChunk]:
        """Refresh the corpus, embed the question, and return relevant chunks."""
        self.refresh()
        query_vector = self.embedding_client.embed([question])[0]
        return self.index.search(
            query_vector,
            model=self.embedding_client.embedding_model,
            limit=limit,
        )

    def _read_documents(self) -> list[_DocumentSource]:
        with self.repository.session_factory() as session:
            rows = session.execute(
                select(DocumentRecord).order_by(DocumentRecord.id)
            ).scalars().all()
            return [
                self._document_source(row)
                for row in rows
                if self._document_content(row.ocr_text, row.extracted_json)
            ]

    @classmethod
    def _document_source(cls, row: DocumentRecord) -> _DocumentSource:
        content = cls._document_content(row.ocr_text, row.extracted_json)
        digest = hashlib.sha256()
        digest.update((row.file_hash or "").encode("utf-8"))
        digest.update((row.updated_at.isoformat() if row.updated_at else "").encode("utf-8"))
        digest.update(content.encode("utf-8"))
        digest.update(row.status.encode("utf-8"))
        return _DocumentSource(
            source_key=f"document:{row.id}",
            source_version=digest.hexdigest(),
            document_id=row.id,
            file_name=row.file_name,
            doc_type=row.doc_type,
            status=row.status,
            content=content,
        )

    @staticmethod
    def _document_content(
        ocr_text: str | None, extracted_json: dict[str, Any] | None
    ) -> str:
        parts: list[str] = []
        if ocr_text and ocr_text.strip():
            parts.append(f"OCR text:\n{ocr_text.strip()}")
        if extracted_json:
            fields = json.dumps(extracted_json, ensure_ascii=False, sort_keys=True, default=str)
            parts.append(f"Extracted fields:\n{fields}")
        return "\n\n".join(parts)

    def _index_document(self, source: _DocumentSource, model: str) -> None:
        status_note = (
            "Extracted fields are pending review; do not treat them as approved."
            if source.status == "needs_review"
            else "Stored document evidence."
        )
        chunks: list[tuple[str, dict[str, Any]]] = []
        for start, end, text in self._split_text(source.content):
            content = (
                f"Document: {source.file_name} (ID {source.document_id}, "
                f"type {source.doc_type}, status {source.status}). {status_note}\n{text}"
            )
            chunks.append(
                (
                    content,
                    {
                        "source_kind": "document",
                        "source_key": source.source_key,
                        "document_id": source.document_id,
                        "file_name": source.file_name,
                        "doc_type": source.doc_type,
                        "status": source.status,
                        "start_offset": start,
                        "end_offset": end,
                    },
                )
            )
        self._embed_and_replace(
            source.source_key,
            source.source_version,
            model,
            chunks,
        )

    def _index_workbook(
        self,
        workbook: StoredExcelFile,
        source_key: str,
        source_version: str,
        model: str,
    ) -> None:
        chunks: list[tuple[str, dict[str, Any]]] = []
        for sheet_name, row_number, row in self.excel_store.iter_sheet_rows(workbook):
            values = [
                f"{column}: {value}"
                for column, value in row.items()
                if value not in (None, "")
            ]
            content = (
                f"Workbook: {workbook.file_name}; sheet: {sheet_name}; "
                f"row: {row_number}. " + "; ".join(values)
            )
            chunks.append(
                (
                    content,
                    {
                        "source_kind": "workbook",
                        "source_key": source_key,
                        "file_id": workbook.file_id,
                        "file_name": workbook.file_name,
                        "sheet_name": sheet_name,
                        "row_number": row_number,
                    },
                )
            )
        index_chunks = self._embed_chunks(source_key, chunks)
        self.index.replace_source(source_key, source_version, model, index_chunks)

    def _embed_and_replace(
        self,
        source_key: str,
        source_version: str,
        model: str,
        chunks: list[tuple[str, dict[str, Any]]],
    ) -> None:
        index_chunks = self._embed_chunks(source_key, chunks)
        self.index.replace_source(source_key, source_version, model, index_chunks)

    def _embed_chunks(
        self,
        source_key: str,
        chunks: list[tuple[str, dict[str, Any]]],
    ) -> list[IndexChunk]:
        result: list[IndexChunk] = []
        for batch_start in range(0, len(chunks), _EMBEDDING_BATCH_SIZE):
            batch = chunks[batch_start : batch_start + _EMBEDDING_BATCH_SIZE]
            vectors = self.embedding_client.embed([content for content, _ in batch])
            if len(vectors) != len(batch):
                raise ValueError("Embedding response did not match the requested chunk count.")
            result.extend(
                IndexChunk(
                    chunk_id=f"{source_key}:chunk:{batch_start + offset}",
                    source_key=source_key,
                    content=content,
                    metadata=metadata,
                    embedding=vector,
                )
                for offset, ((content, metadata), vector) in enumerate(zip(batch, vectors))
            )
        return result

    @staticmethod
    def _split_text(text: str) -> list[tuple[int, int, str]]:
        if not text:
            return []
        chunks: list[tuple[int, int, str]] = []
        start = 0
        while start < len(text):
            end = min(start + _DOCUMENT_CHUNK_SIZE, len(text))
            chunks.append((start, end, text[start:end]))
            if end == len(text):
                break
            start = end - _DOCUMENT_CHUNK_OVERLAP
        return chunks

    @staticmethod
    def _workbook_key(workbook: StoredExcelFile) -> str:
        return f"workbook:{workbook.file_id}"

    @staticmethod
    def _workbook_version(workbook: StoredExcelFile) -> str:
        digest = hashlib.sha256()
        with Path(workbook.path).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
