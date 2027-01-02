"""Excel/CSV workbook storage and structured sheet loader."""

from __future__ import annotations

import csv
import hashlib
import re
import shutil
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import openpyxl

from src.models import StoredExcelFile

EXCEL_EXTENSIONS = {".xlsx", ".xlsm", ".csv"}


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(name).name).strip("_")
    return cleaned or "workbook.xlsx"


def _inspect_workbook(path: Path) -> tuple[list[str], dict[str, int]]:
    ext = path.suffix.lower()
    if ext == ".csv":
        with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            row_count = max(0, sum(1 for _ in csv.reader(f)) - 1)
        return ["Sheet1"], {"Sheet1": row_count}

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheets = list(wb.sheetnames)
        counts: dict[str, int] = {}
        for name in sheets:
            ws = wb[name]
            counts[name] = max(0, (ws.max_row or 1) - 1)
        return sheets, counts
    finally:
        wb.close()


def _unique_headers(raw_headers: Iterable[Any]) -> list[str]:
    normalized = [
        str(value).strip() if value is not None and str(value).strip() else f"col_{index}"
        for index, value in enumerate(raw_headers, start=1)
    ]
    totals: dict[str, int] = {}
    for header in normalized:
        totals[header] = totals.get(header, 0) + 1

    used: set[str] = set()
    headers: list[str] = []
    for index, header in enumerate(normalized, start=1):
        candidate = f"{header} (column {index})" if totals[header] > 1 else header
        duplicate_number = 2
        while candidate in used:
            candidate = f"{header} (column {index}, duplicate {duplicate_number})"
            duplicate_number += 1
        headers.append(candidate)
        used.add(candidate)
    return headers


class ExcelStore:
    """Manages stored Excel/CSV workbooks for the Excel Feedback AI."""

    def __init__(self, store_dir: Path | str, default_workbook: Path | str | None = None) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.default_workbook = Path(default_workbook) if default_workbook else None

    def save_upload(self, file_bytes: bytes, file_name: str) -> StoredExcelFile:
        """Persist an uploaded Excel or CSV file into the store."""
        ext = Path(file_name).suffix.lower()
        if ext not in EXCEL_EXTENSIONS:
            raise ValueError(
                f"Unsupported spreadsheet format '{ext}'. Supported: {', '.join(sorted(EXCEL_EXTENSIONS))}"
            )
        digest = hashlib.sha256(file_bytes).hexdigest()[:8]
        safe = _safe_filename(file_name)
        target = self.store_dir / f"{digest}_{safe}"
        target.write_bytes(file_bytes)
        return self._to_metadata(target, is_default=False)

    def register_path(self, source_path: Path | str) -> StoredExcelFile:
        """Copy an existing Excel/CSV file from disk into the store."""
        src = Path(source_path)
        if not src.exists():
            raise FileNotFoundError(f"Workbook not found: {src}")
        return self.save_upload(src.read_bytes(), src.name)

    def list_files(self) -> list[StoredExcelFile]:
        """List all uploaded workbooks plus the digitized default workbook if present."""
        items: list[StoredExcelFile] = []
        if self.default_workbook and self.default_workbook.exists():
            items.append(self._to_metadata(self.default_workbook, is_default=True))

        uploaded = sorted(
            (p for p in self.store_dir.iterdir() if p.is_file() and p.suffix.lower() in EXCEL_EXTENSIONS),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in uploaded:
            items.append(self._to_metadata(path, is_default=False))
        return items

    def resolve_file(self, file_id_or_name: str | None = None) -> StoredExcelFile:
        """Resolve a target workbook by file_id, file_name, or fall back to default/latest."""
        files = self.list_files()
        if not files:
            raise FileNotFoundError(
                "No Excel files stored yet. Upload an .xlsx/.csv file or digitize documents first."
            )

        if not file_id_or_name:
            # Prefer default digitized workbook if populated, else most recent upload
            for f in files:
                if f.is_default and sum(f.row_counts.values()) > 0:
                    return f
            return files[0]

        needle = file_id_or_name.strip().lower()
        for f in files:
            if f.file_id.lower() == needle or f.file_name.lower() == needle:
                return f
        raise FileNotFoundError(f"Stored Excel file '{file_id_or_name}' not found.")

    def load_sheets(
        self,
        stored: StoredExcelFile,
        *,
        sheet_name: str | None = None,
        max_rows_per_sheet: int = 500,
    ) -> dict[str, list[dict[str, Any]]]:
        """Read sheets from a stored workbook into a dict of row dictionaries."""
        path = Path(stored.path)
        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
                reader = csv.DictReader(f)
                rows = [dict(r) for _, r in zip(range(max_rows_per_sheet), reader)]
            return {"Sheet1": rows}

        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        result: dict[str, list[dict[str, Any]]] = {}
        try:
            target_sheets = [sheet_name] if sheet_name and sheet_name in wb.sheetnames else wb.sheetnames
            for sname in target_sheets:
                ws = wb[sname]
                row_iter = ws.iter_rows(values_only=True)
                try:
                    raw_headers = next(row_iter)
                except StopIteration:
                    result[sname] = []
                    continue

                headers = [
                    str(h).strip() if h is not None and str(h).strip() else f"col_{idx}"
                    for idx, h in enumerate(raw_headers, start=1)
                ]
                sheet_rows: list[dict[str, Any]] = []
                for idx, vals in enumerate(row_iter):
                    if idx >= max_rows_per_sheet:
                        break
                    row_dict = {
                        headers[c]: vals[c] if c < len(vals) else None
                        for c in range(len(headers))
                    }
                    if any(v not in (None, "") for v in row_dict.values()):
                        sheet_rows.append(row_dict)
                result[sname] = sheet_rows
        finally:
            wb.close()
        return result

    def iter_sheet_rows(
        self, stored: StoredExcelFile
    ) -> Iterator[tuple[str, int, dict[str, Any]]]:
        """Yield every non-empty worksheet row with its original row number."""
        path = Path(stored.path)
        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8", errors="replace", newline="") as stream:
                reader = csv.reader(stream)
                raw_headers = next(reader, None)
                if raw_headers is None:
                    return
                headers = _unique_headers(raw_headers)
                for row_number, values in enumerate(reader, start=2):
                    row = {
                        headers[index]: values[index] if index < len(values) else None
                        for index in range(len(headers))
                    }
                    if any(value not in (None, "") for value in row.values()):
                        yield "Sheet1", row_number, row
            return

        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            for sheet_name in workbook.sheetnames:
                worksheet = workbook[sheet_name]
                rows = worksheet.iter_rows(values_only=True)
                raw_headers = next(rows, None)
                if raw_headers is None:
                    continue
                headers = _unique_headers(raw_headers)
                for row_number, values in enumerate(rows, start=2):
                    row = {
                        headers[index]: values[index] if index < len(values) else None
                        for index in range(len(headers))
                    }
                    if any(value not in (None, "") for value in row.values()):
                        yield sheet_name, row_number, row
        finally:
            workbook.close()

    @staticmethod
    def _to_metadata(path: Path, *, is_default: bool) -> StoredExcelFile:
        stat = path.stat()
        sheets, counts = _inspect_workbook(path)
        file_id = "digitized_default" if is_default else path.stem
        display_name = path.name
        if not is_default and re.match(r"^[0-9a-f]{8}_", path.name):
            display_name = path.name[9:]
        return StoredExcelFile(
            file_id=file_id,
            file_name=display_name,
            path=str(path),
            is_default=is_default,
            sheets=sheets,
            row_counts=counts,
            size_bytes=stat.st_size,
            updated_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        )
