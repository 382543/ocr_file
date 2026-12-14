"""FastAPI integration tests using TestClient."""

from __future__ import annotations

import io
import shutil
import tempfile
import unittest
from pathlib import Path

import openpyxl
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import Settings
from src.llm.providers import HeuristicFallbackLLM
from src.runtime import build_pipeline


class APIIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="ocr_api_test_"))
        workflows_dir = self.tmp_dir / "workflows"
        shutil.copytree(Path("workflows"), workflows_dir)
        settings = Settings(
            database_url=f"sqlite:///{self.tmp_dir / 'api_test.db'}",
            workflows_dir=workflows_dir,
            excel_export_path=self.tmp_dir / "exports" / "api_export.xlsx",
            files_export_dir=self.tmp_dir / "exports" / "files",
        )
        self.ctx = build_pipeline(settings, llm=HeuristicFallbackLLM())
        self.client = TestClient(create_app(self.ctx))

    def tearDown(self) -> None:
        self.ctx.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_health_and_workflows_endpoints(self) -> None:
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

        workflows = self.client.get("/workflows")
        self.assertEqual(workflows.status_code, 200)
        doc_types = {w["doc_type"] for w in workflows.json()}
        self.assertTrue(
            {"invoice", "receipt", "identity_document", "resume", "rent_bill"}.issubset(doc_types)
        )

    def test_digitize_upload_and_query_records(self) -> None:
        content = (
            b"Vendor: Horizon Labs\n"
            b"Invoice Number: INV-777\n"
            b"Issue Date: 2026-12-01\n"
            b"Due Date: 2026-12-15\n"
            b"Subtotal: $500.00\n"
            b"Tax: $50.00\n"
            b"Total Due: $550.00\n"
        )
        resp = self.client.post(
            "/documents/digitize",
            files={"file": ("horizon_inv.txt", content, "text/plain")},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["db_table"], "invoices")

        docs = self.client.get("/documents").json()
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["doc_type"], "invoice")

        records = self.client.get("/records/invoice").json()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["invoice_number"], "INV-777")
        self.assertEqual(records[0]["total_amount"], 550.0)

        excel_resp = self.client.get("/export/excel")
        self.assertEqual(excel_resp.status_code, 200)
        wb = openpyxl.load_workbook(io.BytesIO(excel_resp.content))
        try:
            self.assertIn("All_Documents", wb.sheetnames)
            self.assertIn("invoice", wb.sheetnames)
            self.assertEqual(wb["invoice"].max_row, 2)
        finally:
            wb.close()


if __name__ == "__main__":
    unittest.main()
