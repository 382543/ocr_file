"""Document classification agent using OCR text + Vision LM."""

from __future__ import annotations

from src.llm.base import BaseVisionLLM
from src.models import ClassificationResult, OCRResult, WorkflowDefinition
from src.ocr.preprocess import PreparedDocument


class ClassificationAgent:
    """Classifies an incoming document into one of the registered workflows."""

    SYSTEM_PROMPT = (
        "You are a precision document classification agent. "
        "Classify the document using both visual layout (if images are provided) and OCR text. "
        "Return strict JSON only."
    )

    def __init__(self, llm: BaseVisionLLM) -> None:
        self.llm = llm

    def classify(
        self,
        doc: PreparedDocument,
        ocr: OCRResult,
        workflows: list[WorkflowDefinition],
    ) -> ClassificationResult:
        """Classify document into a workflow doc_type or 'unknown'."""
        if not workflows:
            return ClassificationResult(
                doc_type="unknown",
                confidence=0.0,
                reasoning="No workflows registered.",
            )

        candidates_lines = [
            f"{wf.doc_type}: {wf.description.strip()} | keywords=[{', '.join(wf.keywords)}]"
            for wf in workflows
        ]
        prompt = (
            "CLASSIFY_DOCUMENT\n"
            f"FILE_NAME: {doc.file_name}\n\n"
            "--- CANDIDATE WORKFLOWS ---\n"
            + "\n".join(candidates_lines)
            + "\n--- END CANDIDATE WORKFLOWS ---\n\n"
            "--- OCR TEXT ---\n"
            + (ocr.full_text[:6000] if ocr.full_text else "[NO OCR TEXT EXTRACTED]")
            + "\n--- END OCR TEXT ---\n\n"
            "Return JSON with keys:\n"
            '{"doc_type": "<one of the candidate doc_types or unknown>", '
            '"confidence": 0.0_to_1.0, '
            '"reasoning": "<short explanation>", '
            '"candidate_scores": {"<doc_type>": 0.0_to_1.0}}'
        )

        raw = self.llm.generate_json(
            prompt,
            images_png=doc.page_images_png if self.llm.supports_vision() else None,
            system_prompt=self.SYSTEM_PROMPT,
        )

        valid_types = {wf.doc_type for wf in workflows}
        doc_type = str(raw.get("doc_type", "unknown")).strip()
        if doc_type not in valid_types:
            doc_type = "unknown"

        confidence = float(raw.get("confidence", 0.0) or 0.0)
        confidence = max(0.0, min(1.0, confidence))
        candidate_scores = {
            str(k): max(0.0, min(1.0, float(v)))
            for k, v in (raw.get("candidate_scores") or {}).items()
            if isinstance(v, (int, float))
        }

        return ClassificationResult(
            doc_type=doc_type,
            confidence=round(confidence, 4),
            reasoning=str(raw.get("reasoning", "")),
            candidate_scores=candidate_scores,
        )
