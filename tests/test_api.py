"""FastAPI integration tests using TestClient."""

from __future__ import annotations

import csv
import io
import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import openpyxl
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from sqlalchemy import select

from src.api.app import create_app
from src.config import Settings
from src.db.orm import InvoiceLineItemRecord
from src.llm.providers import HeuristicFallbackLLM
from src.runtime import build_pipeline
from tests.test_mobi import _book


def _archive(name: str, content: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, content)
    return buffer.getvalue()


def _password_required_archive(name: str) -> bytes:
    # zipfile cannot write encrypted members. Set the password-required flag in
    # both headers so the reader rejects the entry before reading its contents.
    data = bytearray(_archive(name, b"<data/>"))
    data[6] |= 1
    data[data.index(b"PK\x01\x02") + 8] |= 1
    return bytes(data)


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

    def test_delete_one_document_removes_only_its_record_and_exports(self) -> None:
        def upload(text):
            response = self.client.post("/documents/digitize", files={"file": ("notes.txt", text)})
            self.assertEqual(response.status_code, 200)
            return response.json()["document_id"]

        first = upload(b"Meeting notes from the summer planning session.")
        second = upload(b"Meeting notes from the winter planning session.")
        url = f"/documents/{first}"
        doc = self.client.get(url).json()
        self.assertEqual(doc["db_table"], "extracted_records")
        self.assertEqual(self.client.delete(url, headers={"If-Match": '"stale"'}).status_code, 412)
        self.assertEqual(self.client.get(url).status_code, 200)
        response = self.client.delete(url, headers={"If-Match": f'"{doc["file_hash"]}"'})
        self.assertEqual(response.status_code, 204)
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.delete(url).status_code, 404)
        self.assertEqual([d["id"] for d in self.client.get("/documents").json()], [second])
        records = self.client.get("/records/general_document").json()
        self.assertEqual([r["document_id"] for r in records], [second])
        folder = self.ctx.settings.files_export_dir
        self.assertEqual(
            [json.loads(p.read_text(encoding="utf-8"))["document_id"] for p in folder.rglob("*.json")],
            [second],
        )
        with (folder / "general_document.csv").open(encoding="utf-8", newline="") as stream:
            self.assertEqual([int(r["document_id"]) for r in csv.DictReader(stream)], [second])
        wb = openpyxl.load_workbook(self.ctx.settings.excel_export_path)
        try:
            for name in ("All_Documents", "general_document"):
                self.assertEqual([r[0] for r in list(wb[name].values)[1:]], [second])
        finally:
            wb.close()
        self.assertGreater(upload(b"Meeting notes from the summer planning session."), 0)
        self.assertEqual(len(self.client.get("/records/general_document").json()), 2)

    def test_delete_review_and_invoice_with_items(self) -> None:
        content = (
            b"Vendor: Horizon Labs\nInvoice Number: INV-777\nIssue Date: 2026-12-01\n"
            b"Due Date: 2026-12-15\nSubtotal: $500.00\nTax: $50.00\nTotal Due: $550.00\n"
        )
        def upload(text):
            return self.client.post("/documents/digitize", files={"file": ("bill.txt", text)}).json()

        invoice = upload(content)
        duplicate = upload(content + b"Copy")
        self.assertEqual(duplicate["status"], "needs_review")
        self.assertEqual(self.client.delete(f'/documents/{duplicate["document_id"]}').status_code, 204)
        [record] = self.client.get("/records/invoice").json()
        with self.ctx.repository.session_factory.begin() as session:
            session.add(InvoiceLineItemRecord(invoice_id=record["id"], description="Test line"))
        self.assertEqual(self.client.delete(f'/documents/{invoice["document_id"]}').status_code, 204)
        self.assertEqual(self.client.get("/records/invoice").json(), [])
        with self.ctx.repository.session_factory() as session:
            self.assertIsNone(session.scalar(select(InvoiceLineItemRecord)))
        self.assertEqual(self.client.get("/documents").json(), [])

    def test_delete_failure_preserves_sql_and_exports(self) -> None:
        result = self.client.post(
            "/documents/digitize", files={"file": ("memo.txt", b"Team meeting notes for next week")}
        ).json()
        url = f'/documents/{result["document_id"]}'
        def files():
            return {p: p.read_bytes() for p in (self.tmp_dir / "exports").rglob("*") if p.is_file()}

        before = files()
        self.assertEqual(len(before), 3)
        with patch.object(self.ctx.repository, "delete_document", side_effect=RuntimeError("failure")):
            client = TestClient(create_app(self.ctx), raise_server_exceptions=False)
            self.assertEqual(client.delete(url).status_code, 500)
        self.assertEqual(files(), before)
        with patch.object(Path, "replace", side_effect=PermissionError("locked")):
            self.assertEqual(self.client.delete(url).status_code, 409)
        self.assertEqual(files(), before)
        self.assertEqual(self.client.get(url).status_code, 200)

    def test_invalid_uploads_return_preprocessing_errors(self) -> None:
        client = TestClient(create_app(self.ctx), raise_server_exceptions=False)
        writer = PdfWriter()
        empty_pdf = io.BytesIO()
        writer.write(empty_pdf)
        writer.add_blank_page(width=72, height=72)
        writer.encrypt("password")
        encrypted_pdf = io.BytesIO()
        writer.write(encrypted_pdf)
        missing_member = _archive("unrelated.xml", b"<data/>")
        invalid_manifest = _archive("[Content_Types].xml", b"<Types><Override /></Types>")
        cases = (
            ("empty.txt", b"", "Uploaded file is empty."),
            ("unknown.bin", b"unknown", "Unsupported document extension '.bin'"),
            ("broken.xml", b"<unclosed>", "Invalid XML content"),
            ("broken.epub", b"not a zip archive", "Invalid EPUB content"),
            ("broken.png", b"bad image", "Invalid PNG content"),
            ("broken.pdf", b"bad pdf", "Invalid PDF content"),
            ("empty.pdf", empty_pdf.getvalue(), "PDF contains no pages"),
            ("locked.pdf", encrypted_pdf.getvalue(), "encrypted PDF"),
            ("broken.docx", b"bad zip", "Invalid DOCX content"),
            ("missing.docx", missing_member, "Invalid DOCX content"),
            ("malformed.docx", _archive("word/document.xml", b"<bad>"), "Invalid DOCX content"),
            ("locked.docx", _password_required_archive("word/document.xml"), "Invalid DOCX content"),
            ("broken.xlsx", b"bad zip", "Invalid XLSX content"),
            ("missing.xlsx", missing_member, "Invalid XLSX content"),
            ("malformed.xlsx", _archive("[Content_Types].xml", b"<bad>"), "Invalid XLSX content"),
            ("manifest.xlsx", invalid_manifest, "Invalid XLSX content"),
            ("locked.xlsx", _password_required_archive("[Content_Types].xml"), "Invalid XLSX content"),
            ("broken.xlsm", b"bad zip", "Invalid XLSM content"),
        )
        for route, field in (("/documents/digitize", "file"), ("/documents/batch", "files")):
            for filename, content, message in cases:
                with self.subTest(route=route, filename=filename):
                    response = client.post(route, files={field: (filename, content)})
                    self.assertEqual(response.status_code, 400)
                    self.assertIn(message, response.json()["detail"])

        self.assertEqual(client.get("/documents").json(), [])

    def test_persistence_errors_are_not_exposed_as_invalid_uploads(self) -> None:
        client = TestClient(create_app(self.ctx), raise_server_exceptions=False)
        with patch.object(self.ctx.repository, "save_run", side_effect=ValueError("private data")):
            for route, field in (("/documents/digitize", "file"), ("/documents/batch", "files")):
                with self.subTest(route=route):
                    response = client.post(route, files={field: ("memo.txt", b"Meeting notes")})
                    self.assertEqual(response.status_code, 500)
                    self.assertNotIn("private data", response.text)

    @patch("src.ocr.converters.find_converter", return_value=None)
    def test_mobi_without_calibre_saves_only_readable_books(self, _find) -> None:
        markup = b"<p>A short story about a slow train.</p><script>hidden</script>"
        locked = self.client.post(
            "/documents/batch", files={"files": ("locked.mobi", _book(markup, encryption=1))}
        )
        self.assertEqual(locked.status_code, 400)
        self.assertIn("unprotected", locked.json()["detail"])
        self.assertEqual(self.client.get("/documents").json(), [])

        result = self.client.post("/documents/digitize", files={"file": ("story.mobi", _book(markup))})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["status"], "completed")
        [stored] = self.client.get("/documents").json()
        self.assertEqual(stored["file_name"], "story.mobi")
        self.assertEqual(stored["ocr_text"], "A short story about a slow train.")
        self.assertIsNotNone(stored["db_record_id"])

    def test_html_upload_saves_extracted_invoice_in_history(self) -> None:
        content = (
            b"<html><body><script>Invoice Number: HIDDEN</script>"
            b"<p>Invoice Number: INV-123</p><p>Issue Date: 2026-12-01</p>"
            b"<p>Due Date: 2026-12-15</p><p>Total Due: $125.00</p>"
            b"<p>Vendor: Horizon Labs</p></body></html>"
        )
        response = self.client.post(
            "/documents/digitize", files={"file": ("invoice.html", content, "text/html")}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "completed")

        history = self.client.get("/documents").json()
        self.assertEqual(len(history), 1)
        stored = history[0]
        self.assertEqual(stored["id"], response.json()["document_id"])
        self.assertEqual(stored["file_name"], "invoice.html")
        self.assertEqual(stored["db_table"], "invoices")
        self.assertEqual(stored["extracted_json"]["invoice_number"], "INV-123")
        self.assertEqual(stored["extracted_json"]["total_amount"], 125.0)
        self.assertNotIn("HIDDEN", stored["ocr_text"])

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
