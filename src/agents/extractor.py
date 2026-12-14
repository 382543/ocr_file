"""Multimodal extraction and self-repair agent powered by OCR + Vision LM."""

from __future__ import annotations

import json
from typing import Any

from src.llm.base import BaseVisionLLM
from src.models import ExtractionResult, OCRResult, WorkflowDefinition
from src.ocr.preprocess import PreparedDocument


class ExtractionAgent:
    """Extracts structured fields for a matched WorkflowDefinition."""

    SYSTEM_PROMPT = (
        "You are a meticulous document data extraction agent. "
        "Combine the visual document pages (if provided) and OCR text to extract exact fields. "
        "Never invent values not supported by the document. Return strict JSON only."
    )

    def __init__(self, llm: BaseVisionLLM) -> None:
        self.llm = llm

    def extract(
        self,
        doc: PreparedDocument,
        ocr: OCRResult,
        workflow: WorkflowDefinition,
        *,
        attempt: int = 1,
        previous_data: dict[str, Any] | None = None,
        previous_errors: list[str] | None = None,
    ) -> ExtractionResult:
        """Extract workflow fields, optionally repairing errors from a prior validation pass."""
        field_lines = []
        for f in workflow.fields:
            req = "REQUIRED" if f.required else "optional"
            extra = f" | example={f.example!r}" if f.example is not None else ""
            field_lines.append(f"- {f.name} ({f.field_type}, {req}): {f.description}{extra}")

        prompt = (
            "EXTRACT_FIELDS\n"
            f"DOCUMENT_TYPE: {workflow.doc_type}\n"
            f"INSTRUCTIONS: {workflow.extraction_instructions.strip()}\n\n"
            "TARGET SCHEMA:\n"
            + "\n".join(field_lines)
            + "\n\n--- OCR TEXT ---\n"
            + (ocr.full_text[:8000] if ocr.full_text else "[NO OCR TEXT AVAILABLE - READ IMAGES]")
            + "\n--- END OCR TEXT ---\n\n"
        )

        if previous_errors:
            prompt += (
                "PREVIOUS EXTRACTION FAILED VALIDATION. FIX THESE ISSUES:\n"
                + "\n".join(f"- {err}" for err in previous_errors)
                + f"\nPrevious JSON: {json.dumps(previous_data or {})}\n\n"
            )

        prompt += (
            "Return JSON with exact top-level keys:\n"
            '{"data": {<extracted fields>}, '
            '"field_confidences": {<field_name>: 0.0_to_1.0}, '
            '"overall_confidence": 0.0_to_1.0}'
        )

        raw = self.llm.generate_json(
            prompt,
            images_png=doc.page_images_png if self.llm.supports_vision() else None,
            system_prompt=self.SYSTEM_PROMPT,
        )

        data = raw.get("data")
        if not isinstance(data, dict):
            # Support providers that return flat dict directly
            data = {
                k: v
                for k, v in raw.items()
                if k not in {"field_confidences", "overall_confidence"}
            }

        field_confidences = {
            str(k): max(0.0, min(1.0, float(v)))
            for k, v in (raw.get("field_confidences") or {}).items()
            if isinstance(v, (int, float))
        }
        overall = raw.get("overall_confidence")
        if isinstance(overall, (int, float)):
            overall_conf = max(0.0, min(1.0, float(overall)))
        elif field_confidences:
            overall_conf = sum(field_confidences.values()) / len(field_confidences)
        else:
            overall_conf = 0.8 if data else 0.0

        return ExtractionResult(
            doc_type=workflow.doc_type,
            data=data,
            field_confidences=field_confidences,
            overall_confidence=round(overall_conf, 4),
            attempts=attempt,
            provider=self.llm.name,
        )
