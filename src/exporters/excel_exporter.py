"""Excel (.xlsx) exporter with master index and per-category sheets."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import openpyxl
from openpyxl.styles import Font, PatternFill
from openpyxl.worksheet.worksheet import Worksheet

from src.models import DigitizationResult

if TYPE_CHECKING:
    from src.db.repository import DigitizationRepository

HEADER_FONT = Font(bold=True, color="FFFFFF")
HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")

MASTER_HEADERS = [
    "document_id",
    "file_name",
    "file_hash",
    "doc_type",
    "status",
    "classification_confidence",
    "extraction_confidence",
    "ocr_engine",
    "summary_or_key_data",
    "extracted_json",
    "updated_at",
]


def _safe_sheet_name(raw: str) -> str:
    cleaned = re.sub(r"[\[\]:*?/\\]", "_", raw).strip() or "Document"
    return cleaned[:31]


def _cell_value(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, (str, int, float, bool)):
        return val
    if isinstance(val, list):
        if all(isinstance(x, (str, int, float, bool)) for x in val):
            return ", ".join(str(x) for x in val)
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, dict):
        return json.dumps(val, ensure_ascii=False)
    return str(val)


def _summarize_extracted(data: dict[str, Any] | None) -> str:
    if not data:
        return ""
    if data.get("summary"):
        return str(data["summary"])[:300]
    parts = [f"{k}={_cell_value(v)}" for k, v in list(data.items())[:5] if v not in (None, "", [])]
    return " | ".join(parts)[:300]


def _style_sheet(ws: Worksheet, headers: list[str]) -> None:
    for col_idx, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
    ws.freeze_panes = "A2"

    for col in ws.columns:
        max_len = 0
        col_letter = col[0].column_letter
        for cell in col:
            val_len = len(str(cell.value or ""))
            if val_len > max_len:
                max_len = val_len
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 14), 50)


def _upsert_row_by_hash(
    ws: Worksheet,
    headers: list[str],
    row_dict: dict[str, Any],
    hash_key: str = "file_hash",
) -> None:
    existing_headers = [
        ws.cell(row=1, column=c).value
        for c in range(1, ws.max_column + 1)
        if ws.cell(row=1, column=c).value is not None
    ]
    merged_headers = list(existing_headers)
    for h in headers:
        if h not in merged_headers:
            merged_headers.append(h)

    if not merged_headers:
        merged_headers = list(headers)

    for col_idx, h in enumerate(merged_headers, start=1):
        ws.cell(row=1, column=col_idx, value=h)

    hash_col = merged_headers.index(hash_key) + 1
    target_hash = str(row_dict.get(hash_key, ""))
    target_row = None

    for r_idx in range(2, ws.max_row + 1):
        if str(ws.cell(row=r_idx, column=hash_col).value or "") == target_hash:
            target_row = r_idx
            break

    if target_row is None:
        target_row = max(2, ws.max_row + 1)

    for col_idx, h in enumerate(merged_headers, start=1):
        ws.cell(row=target_row, column=col_idx, value=_cell_value(row_dict.get(h)))

    _style_sheet(ws, merged_headers)


class ExcelExporter:
    """Maintains an Excel workbook with All_Documents and per-category sheets."""

    def __init__(self, output_path: Path | str) -> None:
        self.output_path = Path(output_path)

    def _load_or_create(self) -> openpyxl.Workbook:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.output_path.exists():
            wb = openpyxl.load_workbook(self.output_path)
            if "All_Documents" not in wb.sheetnames:
                wb.create_sheet("All_Documents", index=0)
            return wb
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "All_Documents"
        return wb

    def upsert_result(self, result: DigitizationResult) -> Path:
        """Insert or update a single DigitizationResult into the workbook."""
        wb = self._load_or_create()
        try:
            now_iso = datetime.now(timezone.utc).isoformat()
            extracted = result.extraction.data if result.extraction else {}

            master_row = {
                "document_id": result.document_id or "",
                "file_name": result.file_name,
                "file_hash": result.file_hash,
                "doc_type": result.classification.doc_type,
                "status": result.status.value,
                "classification_confidence": result.classification.confidence,
                "extraction_confidence": (
                    result.extraction.overall_confidence if result.extraction else 0.0
                ),
                "ocr_engine": result.ocr.engine,
                "summary_or_key_data": _summarize_extracted(extracted),
                "extracted_json": json.dumps(extracted, ensure_ascii=False),
                "updated_at": now_iso,
            }
            _upsert_row_by_hash(wb["All_Documents"], MASTER_HEADERS, master_row)

            if extracted:
                sheet_name = _safe_sheet_name(result.classification.doc_type)
                if sheet_name not in wb.sheetnames:
                    wb.create_sheet(sheet_name)
                cat_row = {
                    "document_id": result.document_id or "",
                    "file_name": result.file_name,
                    "file_hash": result.file_hash,
                    "status": result.status.value,
                    **extracted,
                    "updated_at": now_iso,
                }
                _upsert_row_by_hash(wb[sheet_name], list(cat_row.keys()), cat_row)

            wb.save(self.output_path)
            return self.output_path
        finally:
            wb.close()

    def sync_from_repository(self, repository: DigitizationRepository) -> Path:
        """Rebuild the Excel workbook cleanly from all documents stored in the database."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        wb = openpyxl.Workbook()
        ws_master = wb.active
        ws_master.title = "All_Documents"

        try:
            docs = list(reversed(repository.list_documents(limit=5000)))
            for doc in docs:
                extracted = doc.get("extracted_json") or {}
                master_row = {
                    "document_id": doc.get("id"),
                    "file_name": doc.get("file_name"),
                    "file_hash": doc.get("file_hash"),
                    "doc_type": doc.get("doc_type"),
                    "status": doc.get("status"),
                    "classification_confidence": doc.get("classification_confidence"),
                    "extraction_confidence": doc.get("extraction_confidence"),
                    "ocr_engine": doc.get("ocr_engine"),
                    "summary_or_key_data": _summarize_extracted(extracted),
                    "extracted_json": json.dumps(extracted, ensure_ascii=False),
                    "updated_at": doc.get("updated_at") or "",
                }
                _upsert_row_by_hash(ws_master, MASTER_HEADERS, master_row)

                if extracted:
                    sheet_name = _safe_sheet_name(str(doc.get("doc_type") or "general_document"))
                    if sheet_name not in wb.sheetnames:
                        wb.create_sheet(sheet_name)
                    cat_row = {
                        "document_id": doc.get("id"),
                        "file_name": doc.get("file_name"),
                        "file_hash": doc.get("file_hash"),
                        "status": doc.get("status"),
                        **extracted,
                        "updated_at": doc.get("updated_at") or "",
                    }
                    _upsert_row_by_hash(wb[sheet_name], list(cat_row.keys()), cat_row)

            if ws_master.max_row == 1 and ws_master.cell(1, 1).value is None:
                _style_sheet(ws_master, MASTER_HEADERS)

            wb.save(self.output_path)
            return self.output_path
        finally:
            wb.close()
