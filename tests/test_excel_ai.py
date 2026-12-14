"""Tests for the second AI: ExcelStore and ExcelFeedbackAgent (unit + FastAPI)."""

from __future__ import annotations

import io
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

import openpyxl
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import Settings
from src.llm.base import BaseVisionLLM
from src.llm.providers import HeuristicFallbackLLM
from src.models import ExcelChatMessage
from src.runtime import build_pipeline


class StubExcelLLM(BaseVisionLLM):
    """Stub LLM to verify grounded Excel prompt assembly and history forwarding."""

    name = "stub_excel_llm"

    def __init__(self) -> None:
        self.last_prompt = ""

    def supports_vision(self) -> bool:
        return False

    def generate_json(
        self,
        prompt: str,
        *,
        images_png: list[bytes] | None = None,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        self.last_prompt = prompt
        return {
            "answer": "Based on your workbook, your rent utility ratio is 10% and Priya is ready for Staff Backend roles.",
            "feedback_points": [
                "Consider AWS/Kubernetes certifications for Priya.",
                "Rent and utilities are balanced at 27,500 INR total.",
            ],
            "metrics": {"total_spend_inr": 27500.0},
            "referenced_sheets": ["resume", "rent_bill"],
        }


class ExcelFeedbackAITests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="excel_ai_test_"))
        workflows_dir = self.tmp_dir / "workflows"
        shutil.copytree(Path("workflows"), workflows_dir)
        self.settings = Settings(
            database_url=f"sqlite:///{self.tmp_dir / 'test.db'}",
            workflows_dir=workflows_dir,
            excel_export_path=self.tmp_dir / "exports" / "digitized.xlsx",
            files_export_dir=self.tmp_dir / "exports" / "files",
            excel_store_dir=self.tmp_dir / "excel_store",
        )
        self._contexts = []

    def tearDown(self) -> None:
        for ctx in self._contexts:
            ctx.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_career_and_bill_feedback_on_digitized_excel(self) -> None:
        ctx = build_pipeline(self.settings, llm=HeuristicFallbackLLM())
        self._contexts.append(ctx)

        resume_txt = (
            "RESUME\n"
            "Name: Priya Sharma\n"
            "Email: priya@example.com\n"
            "Role: Senior Python Engineer\n"
            "5 years of experience\n"
            "Skills: Python, FastAPI, SQL, OCR\n"
        ).encode("utf-8")
        rent_txt = (
            "MONTHLY RENT BILL\n"
            "Bill Number: RENT-2026-11\n"
            "Landlord: Skyline Properties\n"
            "Tenant: Rahul Verma\n"
            "Billing Period: November 2026\n"
            "Issue Date: 2026-11-01\n"
            "Rent Amount: INR 25000.00\n"
            "Utility Charges: INR 2500.00\n"
            "Total Payable: INR 27500.00\n"
        ).encode("utf-8")

        ctx.orchestrator.process_file(file_bytes=resume_txt, file_name="priya_resume.txt")
        ctx.orchestrator.process_file(file_bytes=rent_txt, file_name="nov_rent.txt")

        # 1. Career path question
        career_ans = ctx.excel_ai.ask("What career path and skill feedback do you recommend for Priya's resume?")
        self.assertIn("Priya Sharma", career_ans.answer)
        self.assertTrue(any("Recommended career paths" in pt for pt in career_ans.feedback_points))
        self.assertIn("resume", career_ans.referenced_sheets)

        # 2. Bill / rent feedback question
        bill_ans = ctx.excel_ai.ask("Analyze my rent bill and give feedback on utility charges")
        self.assertEqual(bill_ans.metrics["combined_bill_total"], 27500.0)
        self.assertEqual(bill_ans.metrics["utility_to_rent_pct"], 10.0)
        self.assertTrue(any("utility-to-rent ratio" in pt for pt in bill_ans.feedback_points))

    def test_llm_backed_excel_ai_and_custom_workbook_upload_api(self) -> None:
        stub_llm = StubExcelLLM()
        ctx = build_pipeline(self.settings, llm=stub_llm)
        self._contexts.append(ctx)
        client = TestClient(create_app(ctx))

        # Create a custom Excel workbook directly
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Expenses"
        ws.append(["Category", "Vendor", "Amount"])
        ws.append(["Rent", "Skyline Properties", 25000])
        ws.append(["Internet", "FiberNet", 1200])
        buf = io.BytesIO()
        wb.save(buf)
        wb.close()

        upload_resp = client.post(
            "/excel-ai/upload",
            files={
                "file": (
                    "my_expenses.xlsx",
                    buf.getvalue(),
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        self.assertEqual(upload_resp.status_code, 200)
        stored = upload_resp.json()
        self.assertEqual(stored["file_name"], "my_expenses.xlsx")
        self.assertEqual(stored["row_counts"]["Expenses"], 2)

        files_resp = client.get("/excel-ai/files")
        self.assertEqual(files_resp.status_code, 200)
        self.assertEqual(len(files_resp.json()), 1)

        ask_resp = client.post(
            "/excel-ai/ask",
            json={
                "question": "Give feedback on my monthly expenses",
                "file_id": stored["file_id"],
                "history": [{"role": "user", "content": "Hi"}],
            },
        )
        self.assertEqual(ask_resp.status_code, 200)
        body = ask_resp.json()
        self.assertEqual(body["file_name"], "my_expenses.xlsx")
        self.assertIn("Skyline Properties", stub_llm.last_prompt)
        self.assertIn("CONVERSATION_HISTORY", stub_llm.last_prompt)

        ui_resp = client.get("/excel-ai")
        self.assertEqual(ui_resp.status_code, 200)
        self.assertIn("Ask Excel AI", ui_resp.text)


if __name__ == "__main__":
    unittest.main()
