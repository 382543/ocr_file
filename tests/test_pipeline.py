"""End-to-end tests for OCR, classification, extraction, self-correction, and DB upsert."""

from __future__ import annotations

import io
import json
import re
import shutil
import tempfile
import unittest
from unittest import mock
import zipfile
from pathlib import Path
from typing import Any

import openpyxl
from PIL import Image, ImageDraw
from sqlalchemy.exc import IntegrityError

from src.config import Settings
from src.db.repository import _is_unique_violation
from src.llm.base import BaseVisionLLM
from src.llm.providers import HeuristicFallbackLLM
from src.models import DigitizationStatus, OCRResult, OCRTextBlock
from src.ocr.base import BaseOCREngine
from src.ocr.preprocess import PreparedDocument
from src.runtime import build_pipeline


def _make_sample_png(lines: list[str]) -> bytes:
    """Render a synthetic document image with Pillow."""
    img = Image.new("RGB", (900, 600), color="white")
    draw = ImageDraw.Draw(img)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill="black")
        y += 32
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class StubOCREngine(BaseOCREngine):
    """Deterministic OCR stub returning preconfigured text for synthetic images."""

    name = "stub_ocr"

    def __init__(self, text_by_filename: dict[str, str]) -> None:
        self.text_by_filename = text_by_filename

    def is_available(self) -> bool:
        return True

    def extract(self, doc: PreparedDocument) -> OCRResult:
        text = self.text_by_filename.get(doc.file_name, doc.plain_text or doc.embedded_pdf_text)
        blocks = [
            OCRTextBlock(text=line.strip(), confidence=0.95, page=1)
            for line in text.splitlines()
            if line.strip()
        ]
        return OCRResult(
            engine=self.name,
            full_text=text,
            blocks=blocks,
            page_count=doc.page_count,
            average_confidence=0.95 if text else 0.0,
        )


class StubVisionLLM(BaseVisionLLM):
    """Configurable Vision LM stub to test classification, repair loops, and HITL."""

    name = "stub_vlm"

    def __init__(self, *, simulate_repair: bool = False, force_low_conf: bool = False) -> None:
        self.simulate_repair = simulate_repair
        self.force_low_conf = force_low_conf
        self.extract_calls = 0

    def supports_vision(self) -> bool:
        return True

    def generate_json(
        self,
        prompt: str,
        *,
        images_png: list[bytes] | None = None,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        if "CLASSIFY_DOCUMENT" in prompt:
            ocr_match = re.search(
                r"--- OCR TEXT ---\s*(.*?)\s*--- END OCR TEXT ---",
                prompt,
                flags=re.DOTALL,
            )
            lower = (ocr_match.group(1) if ocr_match else prompt).lower()
            if "invoice" in lower:
                return {
                    "doc_type": "invoice",
                    "confidence": 0.94,
                    "reasoning": "Contains invoice number and totals.",
                    "candidate_scores": {"invoice": 0.94, "receipt": 0.12},
                }
            if "receipt" in lower:
                return {
                    "doc_type": "receipt",
                    "confidence": 0.91,
                    "reasoning": "Contains POS receipt markers.",
                    "candidate_scores": {"receipt": 0.91},
                }
            if "purchase_order" in lower or "po-" in lower:
                return {
                    "doc_type": "purchase_order",
                    "confidence": 0.89,
                    "reasoning": "Contains PO identifier.",
                    "candidate_scores": {"purchase_order": 0.89},
                }
            return {"doc_type": "unknown", "confidence": 0.25, "reasoning": "Unrecognized."}

        if "EXTRACT_FIELDS" in prompt:
            self.extract_calls += 1
            if "DOCUMENT_TYPE: invoice" in prompt:
                # First pass deliberately violates subtotal + tax_amount == total_amount when simulate_repair=True
                bad_first_pass = self.simulate_repair and self.extract_calls == 1
                total = 999.00 if bad_first_pass else 1100.00
                return {
                    "data": {
                        "invoice_number": "INV-2026-101",
                        "vendor_name": "Acme Cloud Services",
                        "customer_name": "Northwind Corp",
                        "issue_date": "2026-10-01",
                        "due_date": "2026-10-31",
                        "currency": "USD",
                        "subtotal": 1000.00,
                        "tax_amount": 100.00,
                        "total_amount": total,
                        "line_items": [
                            {
                                "description": "GPU Compute Cluster",
                                "quantity": 2,
                                "unit_price": 500.0,
                                "amount": 1000.0,
                            }
                        ],
                    },
                    "field_confidences": {"invoice_number": 0.98, "total_amount": 0.96},
                    "overall_confidence": 0.95,
                }

            if "DOCUMENT_TYPE: receipt" in prompt:
                return {
                    "data": {
                        "merchant_name": "Green Valley Market",
                        "transaction_date": "2026-10-18",
                        "receipt_number": "TXN-445",
                        "currency": "USD",
                        "subtotal": 20.00,
                        "tax_amount": 2.00,
                        "total_amount": 22.00,
                        "payment_method": "CARD",
                        "items": [{"name": "Coffee Beans", "price": 20.0}],
                    },
                    "field_confidences": {"merchant_name": 0.92},
                    "overall_confidence": 0.45 if self.force_low_conf else 0.90,
                }

            if "DOCUMENT_TYPE: purchase_order" in prompt:
                return {
                    "data": {
                        "po_number": "PO-7781",
                        "buyer_name": "Northwind Corp",
                        "order_date": "2026-10-12",
                        "total_amount": 4500.0,
                    },
                    "field_confidences": {"po_number": 0.95},
                    "overall_confidence": 0.93,
                }

        if "BUILD_WORKFLOW" in prompt:
            return {
                "doc_type": "purchase_order",
                "display_name": "Purchase Order",
                "description": "Buyer purchase order authorizing procurement.",
                "keywords": ["purchase order", "po-", "buyer"],
                "target_table": "extracted_records",
                "upsert_key": ["po_number"],
                "min_confidence": 0.70,
                "extraction_instructions": "Extract PO number, buyer, order date, and total.",
                "fields": [
                    {"name": "po_number", "field_type": "string", "required": True, "description": "PO ID"},
                    {"name": "buyer_name", "field_type": "string", "required": True, "description": "Buyer"},
                    {"name": "order_date", "field_type": "date", "required": True, "description": "Order date"},
                    {"name": "total_amount", "field_type": "number", "required": True, "description": "Total"},
                ],
                "validation_rules": [],
            }
        return {}


class PipelineEndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="ocr_test_"))
        self.workflows_dir = self.tmp_dir / "workflows"
        shutil.copytree(Path("workflows"), self.workflows_dir)
        self.db_path = self.tmp_dir / "test.db"
        self.settings = Settings(
            database_url=f"sqlite:///{self.db_path}",
            workflows_dir=self.workflows_dir,
            max_extraction_retries=2,
            excel_export_path=self.tmp_dir / "exports" / "digitized.xlsx",
            files_export_dir=self.tmp_dir / "exports" / "files",
        )
        self._contexts = []

    def tearDown(self) -> None:
        for ctx in self._contexts:
            ctx.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_orchestrator_uses_full_document_state_graph(self) -> None:
        ctx = build_pipeline(self.settings, llm=HeuristicFallbackLLM())
        self._contexts.append(ctx)

        nodes = set(ctx.orchestrator.graph.get_graph().nodes)
        self.assertTrue(
            {"preprocess", "ocr", "classify", "extract_validate", "persist"} <= nodes
        )

    def test_unreadable_images_do_not_create_placeholder_or_duplicate_records(self) -> None:
        ocr = StubOCREngine({})
        ctx = build_pipeline(self.settings, llm=HeuristicFallbackLLM(), ocr_engine=ocr)
        self._contexts.append(ctx)
        scans = {name: _make_sample_png([name]) for name in ("first.png", "second.png")}
        for name, raw in scans.items():
            result = ctx.orchestrator.process_file(file_bytes=raw, file_name=name)
            self.assertEqual(result.status, DigitizationStatus.NEEDS_REVIEW)
            self.assertIsNone(result.extraction)
            saved = ctx.repository.get_document(result.document_id)
            self.assertIn("OCR", saved["error_message"])
            self.assertIsNone(saved["extracted_json"])
            self.assertIsNone(saved["db_record_id"])
        original_id = ctx.repository.list_documents()[0]["id"]
        self.assertEqual(len(ctx.repository.list_documents()), 2)
        self.assertEqual(ctx.repository.list_domain_records("general_document"), [])

        # Re-uploading the same file after OCR is available repairs the history entry.
        ocr.text_by_filename["second.png"] = "Project summary\nCompleted the monthly review"
        retry = ctx.orchestrator.process_file(file_bytes=scans["second.png"], file_name="second.png")
        self.assertEqual(retry.document_id, original_id)
        self.assertEqual(retry.status, DigitizationStatus.COMPLETED)
        self.assertEqual(retry.db_table, "extracted_records")
        self.assertEqual(len(ctx.repository.list_documents()), 2)

    def test_vision_can_still_extract_an_image_without_ocr_text(self) -> None:
        llm = StubVisionLLM()
        ctx = build_pipeline(self.settings, llm=llm, ocr_engine=StubOCREngine({}))
        self._contexts.append(ctx)
        result = ctx.orchestrator.process_file(
            file_bytes=_make_sample_png(["Invoice"]), file_name="scan.png", forced_doc_type="invoice"
        )
        self.assertEqual(result.status, DigitizationStatus.COMPLETED)
        self.assertEqual(llm.extract_calls, 1)

    def test_unmatched_classification_without_fallback_is_persisted_for_review(self) -> None:
        settings = self.settings.model_copy(update={"allow_general_fallback": False})
        text = "CITY DIAGNOSTICS LAB REPORT\nTest Date: 2026-12-05\n"
        ctx = build_pipeline(
            settings,
            llm=StubVisionLLM(),
            ocr_engine=StubOCREngine({"unknown.png": text}),
        )
        self._contexts.append(ctx)

        with mock.patch.object(
            ctx.repository, "save_run", wraps=ctx.repository.save_run
        ) as save_run:
            result = ctx.orchestrator.process_file(
                file_bytes=_make_sample_png(text.splitlines()),
                file_name="unknown.png",
            )

        self.assertEqual(result.status, DigitizationStatus.NEEDS_REVIEW)
        self.assertEqual(result.classification.doc_type, "unknown")
        self.assertIsNone(result.extraction)
        self.assertIsNotNone(result.document_id)
        save_run.assert_called_once()

    def test_invoice_pipeline_with_self_correction_and_idempotent_upsert(self) -> None:
        invoice_text = (
            "INVOICE\n"
            "Vendor: Acme Cloud Services\n"
            "Invoice Number: INV-2026-101\n"
            "Issue Date: 2026-10-01\n"
            "Due Date: 2026-10-31\n"
            "Subtotal: $1000.00\n"
            "Tax: $100.00\n"
            "Total Due: $1100.00\n"
        )
        png = _make_sample_png(invoice_text.splitlines())
        ocr = StubOCREngine({"invoice_101.png": invoice_text})
        llm = StubVisionLLM(simulate_repair=True)
        ctx = build_pipeline(self.settings, llm=llm, ocr_engine=ocr)
        self._contexts.append(ctx)

        res = ctx.orchestrator.process_file(file_bytes=png, file_name="invoice_101.png")
        self.assertEqual(res.status, DigitizationStatus.COMPLETED)
        self.assertEqual(res.classification.doc_type, "invoice")
        self.assertEqual(res.extraction.attempts, 2)  # Repaired on second attempt
        self.assertEqual(res.db_table, "invoices")

        records = ctx.repository.list_domain_records("invoice")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["invoice_number"], "INV-2026-101")
        self.assertEqual(len(records[0]["line_items"]), 1)

        # Re-processing identical document must remain idempotent
        res_again = ctx.orchestrator.process_file(file_bytes=png, file_name="invoice_101.png")
        self.assertEqual(res_again.document_id, res.document_id)
        self.assertEqual(len(ctx.repository.list_domain_records("invoice")), 1)

    def test_duplicate_business_key_requires_approval(self) -> None:
        invoice_text = (
            "INVOICE\n"
            "Vendor: Acme Cloud Services\n"
            "Invoice Number: INV-2026-101\n"
            "Issue Date: 2026-10-01\n"
            "Due Date: 2026-10-31\n"
            "Subtotal: $1000.00\n"
            "Tax: $100.00\n"
            "Total Due: $1100.00\n"
        )
        first_png = _make_sample_png(["INVOICE", "Source A"])
        second_png = _make_sample_png(["INVOICE", "Source B"])
        ctx = build_pipeline(
            self.settings,
            llm=StubVisionLLM(),
            ocr_engine=StubOCREngine(
                {"first.png": invoice_text, "second.png": invoice_text}
            ),
        )
        self._contexts.append(ctx)

        first = ctx.orchestrator.process_file(
            file_bytes=first_png, file_name="first.png"
        )
        second = ctx.orchestrator.process_file(
            file_bytes=second_png, file_name="second.png"
        )

        self.assertEqual(first.status, DigitizationStatus.COMPLETED)
        self.assertEqual(second.status, DigitizationStatus.NEEDS_REVIEW)
        if second.validation is None:
            self.fail("Duplicate review must retain validation details.")
        self.assertFalse(second.validation.is_valid)
        self.assertTrue(
            any(issue.field == "__duplicate__" for issue in second.validation.issues)
        )
        self.assertTrue(
            any(step.stage == "duplicate_check" for step in second.audit_trail)
        )

        records = ctx.repository.list_domain_records("invoice")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["document_id"], first.document_id)
        self.assertEqual(records[0]["total_amount"], 1100.0)

        workflow = ctx.registry.get("invoice")
        if workflow is None:
            self.fail("Invoice workflow should be registered.")
        second_id = second.document_id
        if second_id is None:
            self.fail("The duplicate document should have been persisted.")
        approved = ctx.repository.approve_and_upsert(
            second_id,
            workflow,
            overrides={"customer_name": "Reviewed Customer"},
        )
        self.assertEqual(approved["status"], "completed")
        self.assertFalse(
            any(
                issue["field"] == "__duplicate__"
                for issue in approved["validation_issues"]
            )
        )
        self.assertIsNone(approved["error_message"])
        updated = ctx.repository.list_domain_records("invoice")
        self.assertEqual(updated[0]["document_id"], second_id)
        self.assertEqual(updated[0]["customer_name"], "Reviewed Customer")

    def test_upsert_race_duplicate_requires_review_instead_of_overwrite(self) -> None:
        invoice_text = (
            "INVOICE\n"
            "Vendor: Acme Cloud Services\n"
            "Invoice Number: INV-2026-101\n"
            "Issue Date: 2026-10-01\n"
            "Due Date: 2026-10-31\n"
            "Subtotal: $1000.00\n"
            "Tax: $100.00\n"
            "Total Due: $1100.00\n"
        )
        ctx = build_pipeline(
            self.settings,
            llm=StubVisionLLM(),
            ocr_engine=StubOCREngine(
                {"first.png": invoice_text, "racing.png": invoice_text}
            ),
        )
        self._contexts.append(ctx)

        first = ctx.orchestrator.process_file(
            file_bytes=_make_sample_png(["INVOICE", "Source A"]),
            file_name="first.png",
        )
        with mock.patch.object(ctx.repository, "_find_domain_record", return_value=None):
            racing = ctx.orchestrator.process_file(
                file_bytes=_make_sample_png(["INVOICE", "Source B"]),
                file_name="racing.png",
            )

        self.assertEqual(racing.status, DigitizationStatus.NEEDS_REVIEW)
        records = ctx.repository.list_domain_records("invoice")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["document_id"], first.document_id)

    def test_unique_violation_classifier_is_dialect_specific(self) -> None:
        sqlite_error = IntegrityError(
            "insert", {}, Exception("UNIQUE constraint failed: invoices.invoice_number")
        )
        mysql_original = Exception("Duplicate entry")
        mysql_original.args = (1062, "Duplicate entry")
        mysql_error = IntegrityError("insert", {}, mysql_original)
        postgres_original = Exception("duplicate key")
        postgres_original.sqlstate = "23505"
        postgres_error = IntegrityError("insert", {}, postgres_original)
        other_error = IntegrityError(
            "insert", {}, Exception("NOT NULL constraint failed")
        )

        self.assertTrue(_is_unique_violation(sqlite_error, "sqlite"))
        self.assertTrue(_is_unique_violation(mysql_error, "mysql"))
        self.assertTrue(_is_unique_violation(postgres_error, "postgresql"))
        self.assertFalse(_is_unique_violation(other_error, "sqlite"))

    def test_low_confidence_routes_to_hitl_review_and_approve(self) -> None:
        receipt_text = (
            "RECEIPT\n"
            "Merchant: Green Valley Market\n"
            "Date: 2026-10-18\n"
            "Total: $22.00\n"
        )
        png = _make_sample_png(receipt_text.splitlines())
        ocr = StubOCREngine({"receipt.png": receipt_text})
        llm = StubVisionLLM(force_low_conf=True)
        ctx = build_pipeline(self.settings, llm=llm, ocr_engine=ocr)
        self._contexts.append(ctx)

        res = ctx.orchestrator.process_file(file_bytes=png, file_name="receipt.png")
        self.assertEqual(res.status, DigitizationStatus.NEEDS_REVIEW)
        self.assertEqual(llm.extract_calls, 1 + self.settings.max_extraction_retries)
        self.assertEqual(len(ctx.repository.list_domain_records("receipt")), 0)

        wf = ctx.registry.get("receipt")
        assert wf is not None
        approved = ctx.repository.approve_and_upsert(
            res.document_id, wf, overrides={"payment_method": "VISA"}
        )
        self.assertEqual(approved["status"], "completed")
        receipts = ctx.repository.list_domain_records("receipt")
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[0]["payment_method"], "VISA")

    def test_workflow_builder_creates_custom_workflow_and_upserts(self) -> None:
        po_text = (
            "PURCHASE ORDER\n"
            "PO-7781\n"
            "Buyer: Northwind Corp\n"
            "Order Date: 2026-10-12\n"
            "Total: 4500.00\n"
        )
        png = _make_sample_png(po_text.splitlines())
        ocr = StubOCREngine({"po_7781.png": po_text})
        llm = StubVisionLLM()
        ctx = build_pipeline(self.settings, llm=llm, ocr_engine=ocr)
        self._contexts.append(ctx)

        wf = ctx.workflow_builder.build_and_register(
            name="purchase_order",
            description="Buyer purchase order document",
            sample_text=po_text,
        )
        self.assertTrue((self.workflows_dir / "purchase_order.yaml").exists())
        self.assertEqual(wf.doc_type, "purchase_order")

        res = ctx.orchestrator.process_file(file_bytes=png, file_name="po_7781.png")
        self.assertEqual(res.status, DigitizationStatus.COMPLETED)
        self.assertEqual(res.db_table, "extracted_records")
        po_rows = ctx.repository.list_domain_records("purchase_order")
        self.assertEqual(len(po_rows), 1)
        self.assertEqual(po_rows[0]["natural_key"], "PO-7781")

    def test_heuristic_offline_provider_works_without_api_keys(self) -> None:
        invoice_txt = (
            "Vendor: Beta Supplies LLC\n"
            "Invoice Number: INV-900\n"
            "Bill To: Acme Corp\n"
            "Issue Date: 2026-11-01\n"
            "Due Date: 2026-11-30\n"
            "Subtotal: $200.00\n"
            "Tax: $20.00\n"
            "Total Due: $220.00\n"
        ).encode("utf-8")

        ctx = build_pipeline(self.settings, llm=HeuristicFallbackLLM())
        self._contexts.append(ctx)
        res = ctx.orchestrator.process_file(file_bytes=invoice_txt, file_name="inv900.txt")
        self.assertEqual(res.status, DigitizationStatus.COMPLETED)
        self.assertEqual(res.classification.doc_type, "invoice")
        self.assertEqual(res.extraction.data["invoice_number"], "INV-900")
        self.assertEqual(res.extraction.data["total_amount"], 220.0)

    def test_resume_rent_bill_docx_and_arbitrary_file_export_to_excel_and_files(self) -> None:
        ctx = build_pipeline(self.settings, llm=HeuristicFallbackLLM())
        self._contexts.append(ctx)

        # 1. Resume as .docx
        docx_buf = io.BytesIO()
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body>"
            "<w:p><w:r><w:t>RESUME</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Name: Priya Sharma</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Email: priya.sharma@example.com</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Phone: +91-9876543210</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Role: Senior Python Engineer</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>5 years of experience in backend systems</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Skills: Python, FastAPI, SQL, OCR</w:t></w:r></w:p>"
            "</w:body></w:document>"
        )
        with zipfile.ZipFile(docx_buf, "w") as zf:
            zf.writestr("word/document.xml", doc_xml)

        res_resume = ctx.orchestrator.process_file(
            file_bytes=docx_buf.getvalue(), file_name="priya_resume.docx"
        )
        self.assertEqual(res_resume.status, DigitizationStatus.COMPLETED)
        self.assertEqual(res_resume.classification.doc_type, "resume")
        self.assertEqual(res_resume.extraction.data["full_name"], "Priya Sharma")
        self.assertEqual(res_resume.extraction.data["email"], "priya.sharma@example.com")

        # 2. Rent bill
        rent_txt = (
            "MONTHLY RENT BILL\n"
            "Bill Number: RENT-2026-11\n"
            "Landlord: Skyline Properties\n"
            "Tenant: Rahul Verma\n"
            "Property Address: Flat 402, Green Park\n"
            "Billing Period: November 2026\n"
            "Issue Date: 2026-11-01\n"
            "Due Date: 2026-11-05\n"
            "Rent Amount: INR 25000.00\n"
            "Utility Charges: INR 2500.00\n"
            "Total Payable: INR 27500.00\n"
        ).encode("utf-8")
        res_rent = ctx.orchestrator.process_file(file_bytes=rent_txt, file_name="nov_rent.txt")
        self.assertEqual(res_rent.status, DigitizationStatus.COMPLETED)
        self.assertEqual(res_rent.classification.doc_type, "rent_bill")
        self.assertEqual(res_rent.extraction.data["tenant_name"], "Rahul Verma")
        self.assertEqual(res_rent.extraction.data["total_amount"], 27500.0)
        self.assertEqual(res_rent.extraction.data["currency"], "INR")

        # 3. Arbitrary unknown document (medical lab report) -> auto fallback to general_document
        arbitrary_txt = (
            "CITY DIAGNOSTICS LAB REPORT\n"
            "Patient: Anita Rao\n"
            "Test Date: 2026-12-05\n"
            "Hemoglobin: 13.8 g/dL\n"
            "Status: Normal Range\n"
        ).encode("utf-8")
        res_any = ctx.orchestrator.process_file(file_bytes=arbitrary_txt, file_name="lab_report.txt")
        self.assertEqual(res_any.status, DigitizationStatus.COMPLETED)
        self.assertEqual(res_any.classification.doc_type, "general_document")
        self.assertIn("patient", res_any.extraction.data["key_fields"])

        # Verify Excel workbook contains Master + category sheets with all 3 records
        wb = openpyxl.load_workbook(self.settings.excel_export_path)
        try:
            self.assertIn("All_Documents", wb.sheetnames)
            self.assertIn("resume", wb.sheetnames)
            self.assertIn("rent_bill", wb.sheetnames)
            self.assertIn("general_document", wb.sheetnames)
            self.assertEqual(wb["All_Documents"].max_row, 4)  # header + 3 docs
        finally:
            wb.close()

        # Verify JSON & CSV files created
        json_files = list((self.settings.files_export_dir / "resume").glob("*.json"))
        self.assertEqual(len(json_files), 1)
        exported_payload = json.loads(json_files[0].read_text(encoding="utf-8"))
        self.assertEqual(exported_payload["extracted_data"]["full_name"], "Priya Sharma")
        self.assertTrue((self.settings.files_export_dir / "rent_bill.csv").exists())


if __name__ == "__main__":
    unittest.main()
