"""Per-document JSON and per-category CSV file exporter."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from src.models import DigitizationResult


def _safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_") or "document"


class FileExporter:
    """Writes extracted structured records into JSON files and category CSV tables."""

    def __init__(self, output_dir: Path | str) -> None:
        self.output_dir = Path(output_dir)

    def export_result(self, result: DigitizationResult) -> tuple[Path, Path | None]:
        """Write individual JSON record and update category CSV file."""
        doc_type = _safe_name(result.classification.doc_type)
        type_dir = self.output_dir / doc_type
        type_dir.mkdir(parents=True, exist_ok=True)

        stem = _safe_name(Path(result.file_name).stem)
        json_path = type_dir / f"{stem}_{result.file_hash[:8]}.json"

        payload = {
            "document_id": result.document_id,
            "file_name": result.file_name,
            "file_hash": result.file_hash,
            "doc_type": result.classification.doc_type,
            "status": result.status.value,
            "classification_confidence": result.classification.confidence,
            "ocr_engine": result.ocr.engine,
            "ocr_text": result.ocr.full_text,
            "extracted_data": result.extraction.data if result.extraction else {},
            "extraction_confidence": (
                result.extraction.overall_confidence if result.extraction else 0.0
            ),
        }
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        csv_path = self._upsert_csv(doc_type, result)
        return json_path, csv_path

    def _upsert_csv(self, doc_type: str, result: DigitizationResult) -> Path | None:
        extracted = result.extraction.data if result.extraction else {}
        if not extracted:
            return None

        csv_path = self.output_dir / f"{doc_type}.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)

        row_data: dict[str, Any] = {
            "document_id": result.document_id or "",
            "file_name": result.file_name,
            "file_hash": result.file_hash,
            "status": result.status.value,
        }
        for k, v in extracted.items():
            row_data[k] = json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v

        existing_rows: list[dict[str, str]] = []
        fieldnames: list[str] = list(row_data.keys())

        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for h in reader.fieldnames or []:
                    if h not in fieldnames:
                        fieldnames.append(h)
                for row in reader:
                    if row.get("file_hash") != result.file_hash:
                        existing_rows.append(row)

        existing_rows.append({k: str(row_data.get(k, "")) for k in fieldnames})
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(existing_rows)

        return csv_path
