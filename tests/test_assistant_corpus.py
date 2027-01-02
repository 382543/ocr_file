from __future__ import annotations

import io
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import openpyxl

from src.assistant.corpus import AssistantCorpus
from src.assistant.index import LocalVectorIndex
from src.db.orm import DocumentRecord
from src.db.repository import DigitizationRepository
from src.db.session import create_db_engine, create_session_factory, init_db
from src.excel_ai.store import ExcelStore


class FakeEmbeddingClient:
    embedding_model = "test-embedding"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.fail = False

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise RuntimeError("embedding unavailable")
        self.calls.append(texts)
        return [
            [1.0, 0.0] if "python" in text.lower() else [0.0, 1.0]
            for text in texts
        ]


class AssistantCorpusTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="assistant_corpus_"))
        engine = create_db_engine(f"sqlite:///{self.tmp_dir / 'records.db'}")
        init_db(engine)
        self.session_factory = create_session_factory(engine)
        self.repository = DigitizationRepository(self.session_factory)
        self.excel_store = ExcelStore(self.tmp_dir / "workbooks")
        self.index = LocalVectorIndex(self.tmp_dir / "assistant_index.sqlite3")
        self.embeddings = FakeEmbeddingClient()
        self.corpus = AssistantCorpus(
            self.repository,
            self.excel_store,
            self.index,
            self.embeddings,
        )
        self.document_id = self.add_document(
            "resume.pdf",
            "needs_review",
            "Candidate skills include Python and SQL.",
            {"skills": ["Python", "SQL"]},
        )
        self.workbook = self.add_workbook()

    def tearDown(self) -> None:
        self.session_factory.kw["bind"].dispose()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def add_document(
        self,
        file_name: str,
        status: str,
        ocr_text: str,
        extracted_json: dict[str, object],
    ) -> int:
        with self.session_factory.begin() as session:
            document = DocumentRecord(
                file_name=file_name,
                file_hash=(file_name.encode("utf-8").hex() + "0" * 64)[:64],
                doc_type="resume",
                status=status,
                ocr_text=ocr_text,
                extracted_json=extracted_json,
            )
            session.add(document)
            session.flush()
            return document.id

    def add_workbook(self):
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "Usage"
        sheet.append(["Month", "Consumption"])
        sheet.append(["January", 135])
        buffer = io.BytesIO()
        workbook.save(buffer)
        workbook.close()
        return self.excel_store.save_upload(buffer.getvalue(), "electricity.xlsx")

    def test_refresh_indexes_document_status_and_workbook_row_locations(self) -> None:
        self.corpus.refresh()

        matches = self.index.search([1.0, 0.0], model="test-embedding", limit=10)
        document_chunk = next(item for item in matches if item.metadata["source_kind"] == "document")
        workbook_chunk = next(item for item in matches if item.metadata["source_kind"] == "workbook")

        self.assertEqual(document_chunk.metadata["document_id"], self.document_id)
        self.assertEqual(document_chunk.metadata["file_name"], "resume.pdf")
        self.assertEqual(document_chunk.metadata["status"], "needs_review")
        self.assertIn("Candidate skills include Python and SQL.", document_chunk.content)
        self.assertIn("pending review", document_chunk.content.lower())
        self.assertEqual(workbook_chunk.metadata["file_name"], "electricity.xlsx")
        self.assertEqual(workbook_chunk.metadata["sheet_name"], "Usage")
        self.assertEqual(workbook_chunk.metadata["row_number"], 2)

    def test_refresh_reuses_unchanged_sources_and_replaces_changed_versions(self) -> None:
        self.corpus.refresh()
        original_versions = self.index.source_versions("test-embedding")
        original_call_count = len(self.embeddings.calls)

        self.corpus.refresh()
        self.assertEqual(len(self.embeddings.calls), original_call_count)

        with self.session_factory.begin() as session:
            document = session.get(DocumentRecord, self.document_id)
            document.ocr_text = "Candidate skills include Java and SQL."
            document.updated_at = datetime.now(timezone.utc)
        self.corpus.refresh()

        self.assertNotEqual(self.index.source_versions("test-embedding"), original_versions)
        updated = self.index.search([1.0, 0.0], model="test-embedding", limit=10)
        document_chunk = next(item for item in updated if item.metadata["source_kind"] == "document")
        self.assertIn("Candidate skills include Java and SQL.", document_chunk.content)

    def test_deleted_sources_are_pruned_from_the_local_index(self) -> None:
        self.corpus.refresh()
        Path(self.workbook.path).unlink()
        with self.session_factory.begin() as session:
            session.delete(session.get(DocumentRecord, self.document_id))

        self.corpus.refresh()

        self.assertEqual(self.index.source_versions("test-embedding"), {})
        self.assertEqual(self.index.search([1.0, 0.0], model="test-embedding", limit=10), [])

    def test_embedding_failure_preserves_previous_source_version(self) -> None:
        self.corpus.refresh()
        original_versions = self.index.source_versions("test-embedding")
        with self.session_factory.begin() as session:
            document = session.get(DocumentRecord, self.document_id)
            document.ocr_text = "Candidate skills include Java."
            document.updated_at = datetime.now(timezone.utc)
        self.embeddings.fail = True

        with self.assertRaisesRegex(RuntimeError, "embedding unavailable"):
            self.corpus.refresh()

        self.assertEqual(self.index.source_versions("test-embedding"), original_versions)


if __name__ == "__main__":
    unittest.main()
