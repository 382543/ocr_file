from __future__ import annotations

import io
import shutil
import tempfile
import unittest
from pathlib import Path

import openpyxl

from src.assistant.corpus import AssistantCorpus
from src.assistant.index import LocalVectorIndex
from src.assistant.tools import AssistantToolError, AssistantTools
from src.db.orm import DocumentRecord, InvoiceRecord
from src.db.repository import DigitizationRepository
from src.db.session import create_db_engine, create_session_factory, init_db
from src.excel_ai.store import ExcelStore


class FakeEmbeddingClient:
    embedding_model = "test-embedding"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class AssistantToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="assistant_tools_"))
        self.engine = create_db_engine(f"sqlite:///{self.tmp_dir / 'records.db'}")
        init_db(self.engine)
        self.session_factory = create_session_factory(self.engine)
        self.repository = DigitizationRepository(self.session_factory)
        self.excel_store = ExcelStore(self.tmp_dir / "workbooks")
        self.index = LocalVectorIndex(self.tmp_dir / "assistant_index.sqlite3")
        self.corpus = AssistantCorpus(
            self.repository,
            self.excel_store,
            self.index,
            FakeEmbeddingClient(),
        )
        self.tools = AssistantTools(self.repository, self.excel_store, self.corpus)

    def tearDown(self) -> None:
        self.engine.dispose()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_sql_aggregates_cover_all_matches_and_rows_report_truncation(self) -> None:
        with self.session_factory.begin() as session:
            document = DocumentRecord(
                file_name="invoices.pdf",
                file_hash="a" * 64,
                doc_type="invoice",
                status="completed",
            )
            session.add(document)
            session.flush()
            session.add_all(
                InvoiceRecord(
                    document_id=document.id,
                    invoice_number=f"INV-{number}",
                    vendor_name="Example Supply",
                    total_amount=float(number),
                )
                for number in range(130)
            )

        aggregate = self.tools.query_records(
            "invoices",
            filters=[{"field": "vendor_name", "op": "eq", "value": "Example Supply"}],
            aggregate={"function": "sum", "field": "total_amount"},
        )
        rows = self.tools.query_records("invoices", limit=100)

        self.assertEqual(aggregate["aggregate"]["value"], 8385.0)
        self.assertEqual(aggregate["aggregate"]["matched_records"], 130)
        self.assertEqual(len(rows["rows"]), 100)
        self.assertTrue(rows["truncated"])
        self.assertEqual(rows["matched_records"], 130)
        self.assertEqual(rows["rows"][0]["source"]["record_id"], 1)

    def test_sql_allowlists_reject_invalid_queries_without_writing(self) -> None:
        with self.session_factory.begin() as session:
            document = DocumentRecord(
                file_name="invoice.pdf",
                file_hash="b" * 64,
                doc_type="invoice",
                status="completed",
            )
            session.add(document)
            session.flush()
            session.add(
                InvoiceRecord(
                    document_id=document.id,
                    invoice_number="INV-1",
                    vendor_name="Example Supply",
                    total_amount=12.5,
                )
            )

        with self.assertRaises(AssistantToolError):
            self.tools.query_records("__import__('os')", filters=[])
        with self.assertRaises(AssistantToolError):
            self.tools.query_records(
                "invoices",
                filters=[{"field": "total_amount", "op": "drop", "value": 1}],
            )
        with self.assertRaises(AssistantToolError):
            self.tools.query_records(
                "invoices",
                aggregate={"function": "delete", "field": "total_amount"},
            )

        with self.session_factory() as session:
            self.assertEqual(session.query(InvoiceRecord).count(), 1)

    def test_workbook_aggregates_and_grouped_comparison_read_every_row(self) -> None:
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "Usage"
        sheet.append(["Group", "Usage"])
        for value in range(1, 502):
            sheet.append(["odd" if value % 2 else "even", value])
        sheet.append(["odd", None])
        buffer = io.BytesIO()
        workbook.save(buffer)
        workbook.close()
        stored = self.excel_store.save_upload(buffer.getvalue(), "usage.xlsx")

        total = self.tools.analyze_workbook(
            stored.file_id, "Usage", "sum", "Usage"
        )
        average = self.tools.analyze_workbook(
            stored.file_id, "Usage", "average", "Usage"
        )
        minimum = self.tools.analyze_workbook(
            stored.file_id, "Usage", "min", "Usage"
        )
        maximum = self.tools.analyze_workbook(
            stored.file_id, "Usage", "max", "Usage"
        )
        count = self.tools.analyze_workbook(
            stored.file_id, "Usage", "count", "Usage"
        )
        grouped = self.tools.analyze_workbook(
            stored.file_id, "Usage", "sum", "Usage", group_by="Group"
        )

        self.assertEqual(total["value"], 125751.0)
        self.assertEqual(total["analyzed_rows"], 502)
        self.assertEqual(count["value"], 501)
        self.assertEqual(count["ignored_values"], 1)
        self.assertEqual(average["value"], 251.0)
        self.assertEqual(minimum["value"], 1.0)
        self.assertEqual(maximum["value"], 501.0)
        self.assertEqual(total["source"]["first_row"], 2)
        self.assertEqual(total["source"]["last_row"], 503)
        self.assertEqual(grouped["groups"]["odd"]["value"], 63001.0)
        self.assertEqual(grouped["groups"]["even"]["value"], 62750.0)
        self.assertEqual(grouped["groups"]["odd"]["analyzed_rows"], 252)

    def test_workbook_validates_sheet_column_file_and_operation(self) -> None:
        with self.assertRaisesRegex(AssistantToolError, "workbook"):
            self.tools.analyze_workbook("missing", "Usage", "sum", "Usage")

        workbook = openpyxl.Workbook()
        workbook.active.title = "Usage"
        workbook.active.append(["Month", "Usage"])
        workbook.active.append(["January", 10])
        buffer = io.BytesIO()
        workbook.save(buffer)
        workbook.close()
        stored = self.excel_store.save_upload(buffer.getvalue(), "usage.xlsx")

        with self.assertRaisesRegex(AssistantToolError, "(?i)sheet"):
            self.tools.analyze_workbook(stored.file_id, "Missing", "sum", "Usage")
        with self.assertRaisesRegex(AssistantToolError, "(?i)column"):
            self.tools.analyze_workbook(stored.file_id, "Usage", "sum", "Missing")
        with self.assertRaises(AssistantToolError):
            self.tools.analyze_workbook(stored.file_id, "Usage", "write", "Usage")


if __name__ == "__main__":
    unittest.main()
