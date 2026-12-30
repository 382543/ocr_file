"""LangGraph lifecycle for processing a single document."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.agents.classifier import ClassificationAgent
from src.agents.extractor import ExtractionAgent
from src.agents.validator import ValidationAgent
from src.config import Settings
from src.db.repository import DigitizationRepository
from src.exporters.excel_exporter import ExcelExporter
from src.exporters.file_exporter import FileExporter
from src.models import (
    AuditStep,
    ClassificationResult,
    DigitizationResult,
    DigitizationStatus,
    ExtractionResult,
    OCRResult,
    ValidationResult,
    WorkflowDefinition,
)
from src.ocr.base import BaseOCREngine
from src.ocr.preprocess import PreparedDocument, prepare_document
from src.workflows.registry import WorkflowRegistry


class DocumentPipelineState(TypedDict, total=False):
    """Request inputs, intermediate stages, retry bookkeeping, and final result."""

    file_path: str | Path | None
    file_bytes: bytes | None
    file_name: str | None
    forced_doc_type: str | None
    prepared: PreparedDocument
    ocr_result: OCRResult
    classification: ClassificationResult
    workflow: WorkflowDefinition | None
    extraction: ExtractionResult | None
    validation: ValidationResult | None
    attempt: int
    previous_data: dict[str, Any] | None
    previous_errors: list[str] | None
    audit_trail: list[AuditStep]
    review_error: str | None
    result: DigitizationResult


def _require(state: DocumentPipelineState, key: str) -> Any:
    if key not in state or state[key] is None:
        raise RuntimeError(f"Document pipeline state is missing required value '{key}'.")
    return state[key]


def build_document_graph(
    *,
    settings: Settings,
    registry: WorkflowRegistry,
    ocr_engine: BaseOCREngine,
    classifier: ClassificationAgent,
    extractor: ExtractionAgent,
    validator: ValidationAgent,
    repository: DigitizationRepository,
    excel_exporter: ExcelExporter | None = None,
    file_exporter: FileExporter | None = None,
) -> CompiledStateGraph:
    """Build the compiled graph around the pipeline's existing service instances."""

    def preprocess(state: DocumentPipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        prepared = prepare_document(
            cast(str | Path | None, state.get("file_path")),
            file_bytes=cast(bytes | None, state.get("file_bytes")),
            file_name=cast(str | None, state.get("file_name")),
        )
        audit = list(cast(list[AuditStep], _require(state, "audit_trail")))
        audit.append(
            AuditStep(
                stage="preprocess",
                status="ok",
                detail=(
                    f"Prepared '{prepared.file_name}' ({prepared.page_count} page(s), "
                    f"sha256={prepared.file_hash[:12]})."
                ),
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        )
        return {"prepared": prepared, "audit_trail": audit}

    def ocr(state: DocumentPipelineState) -> dict[str, Any]:
        prepared = cast(PreparedDocument, _require(state, "prepared"))
        started = time.perf_counter()
        ocr_result = ocr_engine.extract(prepared)
        status = "ok" if ocr_result.full_text.strip() else "warning"
        audit = list(cast(list[AuditStep], _require(state, "audit_trail")))
        audit.append(
            AuditStep(
                stage="ocr",
                status=status,
                detail=(
                    f"Engine '{ocr_result.engine}' extracted {len(ocr_result.full_text)} chars "
                    f"(avg_conf={ocr_result.average_confidence:.2f})."
                ),
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        )
        return {"ocr_result": ocr_result, "audit_trail": audit}

    def classify(state: DocumentPipelineState) -> dict[str, Any]:
        prepared = cast(PreparedDocument, _require(state, "prepared"))
        ocr_result = cast(OCRResult, _require(state, "ocr_result"))
        started = time.perf_counter()
        forced_doc_type = state.get("forced_doc_type")
        audit = list(cast(list[AuditStep], _require(state, "audit_trail")))
        # A text-only extractor would treat the image prompt as the document title.
        if not ocr_result.full_text.strip() and not (
            prepared.page_images_png and extractor.llm.supports_vision()
        ):
            message = (
                "OCR found no readable text. Check the image quality and OCR setup, "
                "then upload the file again."
            )
            audit.append(AuditStep(stage="classify", status="warning", detail=message))
            return {
                "classification": ClassificationResult(
                    doc_type=forced_doc_type or "unknown", confidence=0.0, reasoning=message
                ),
                "workflow": None,
                "review_error": message,
                "audit_trail": audit,
            }

        if forced_doc_type:
            classification = ClassificationResult(
                doc_type=forced_doc_type,
                confidence=1.0,
                reasoning="Explicit doc_type override supplied by caller.",
                candidate_scores={forced_doc_type: 1.0},
            )
        else:
            classification = classifier.classify(prepared, ocr_result, registry.list_workflows())

        workflow = registry.get(classification.doc_type)
        review_error = None
        if workflow is None or classification.confidence < settings.min_classification_confidence:
            if settings.allow_general_fallback:
                workflow = registry.get_fallback_workflow()
                classification.doc_type = workflow.doc_type
                audit.append(
                    AuditStep(
                        stage="classify",
                        status="warning",
                        detail=(
                            f"Low/unmatched category; routed to '{workflow.doc_type}' "
                            f"universal extractor (orig_conf={classification.confidence:.2f})."
                        ),
                        duration_ms=round((time.perf_counter() - started) * 1000, 2),
                    )
                )
            else:
                workflow = None
                review_error = (
                    "Document could not be confidently matched to a registered workflow."
                )
                audit.append(
                    AuditStep(
                        stage="classify",
                        status="warning",
                        detail=(
                            f"Routed to review: doc_type='{classification.doc_type}', "
                            f"confidence={classification.confidence:.2f}."
                        ),
                        duration_ms=round((time.perf_counter() - started) * 1000, 2),
                    )
                )
        else:
            audit.append(
                AuditStep(
                    stage="classify",
                    status="ok",
                    detail=(
                        f"Matched workflow '{workflow.doc_type}' "
                        f"(confidence={classification.confidence:.2f})."
                    ),
                    duration_ms=round((time.perf_counter() - started) * 1000, 2),
                )
            )

        return {
            "classification": classification,
            "workflow": workflow,
            "review_error": review_error,
            "audit_trail": audit,
        }

    def extract_validate(state: DocumentPipelineState) -> dict[str, Any]:
        prepared = cast(PreparedDocument, _require(state, "prepared"))
        ocr_result = cast(OCRResult, _require(state, "ocr_result"))
        workflow = cast(WorkflowDefinition, _require(state, "workflow"))
        attempt = cast(int, _require(state, "attempt"))
        started = time.perf_counter()
        extraction = extractor.extract(
            prepared,
            ocr_result,
            workflow,
            attempt=attempt,
            previous_data=cast(dict[str, Any] | None, state.get("previous_data")),
            previous_errors=cast(list[str] | None, state.get("previous_errors")),
        )
        validation = validator.validate(
            workflow,
            extraction,
            min_confidence=workflow.min_confidence,
        )
        elapsed = round((time.perf_counter() - started) * 1000, 2)
        audit = list(cast(list[AuditStep], _require(state, "audit_trail")))
        if validation.is_valid:
            audit.append(
                AuditStep(
                    stage=f"extract_validate_attempt_{attempt}",
                    status="ok",
                    detail=(
                        f"Extracted and validated {len(extraction.data)} fields "
                        f"(conf={extraction.overall_confidence:.2f})."
                    ),
                    duration_ms=elapsed,
                )
            )
        else:
            previous_errors = validation.error_messages
            audit.append(
                AuditStep(
                    stage=f"extract_validate_attempt_{attempt}",
                    status="warning",
                    detail=(
                        f"Validation issues ({len(previous_errors)}): "
                        f"{'; '.join(previous_errors[:3])}"
                    ),
                    duration_ms=elapsed,
                )
            )
            return {
                "extraction": extraction,
                "validation": validation,
                "attempt": attempt + 1,
                "previous_data": extraction.data,
                "previous_errors": previous_errors,
                "audit_trail": audit,
            }

        return {
            "extraction": extraction,
            "validation": validation,
            "audit_trail": audit,
        }

    def persist(state: DocumentPipelineState) -> dict[str, Any]:
        prepared = cast(PreparedDocument, _require(state, "prepared"))
        ocr_result = cast(OCRResult, _require(state, "ocr_result"))
        classification = cast(ClassificationResult, _require(state, "classification"))
        if "workflow" not in state:
            raise RuntimeError("Document pipeline state is missing required value 'workflow'.")
        workflow = state["workflow"]
        audit = cast(list[AuditStep], _require(state, "audit_trail"))

        if workflow is None:
            review_error = cast(str, _require(state, "review_error"))
            extraction = None
            validation = None
            status = DigitizationStatus.NEEDS_REVIEW
        else:
            extraction = cast(ExtractionResult, _require(state, "extraction"))
            validation = cast(ValidationResult, _require(state, "validation"))
            review_error = cast(str | None, state.get("review_error"))
            status = (
                DigitizationStatus.COMPLETED
                if validation.is_valid
                else DigitizationStatus.NEEDS_REVIEW
            )

        result = DigitizationResult(
            file_name=prepared.file_name,
            file_hash=prepared.file_hash,
            status=status,
            classification=classification,
            ocr=ocr_result,
            extraction=extraction,
            validation=validation,
            audit_trail=audit,
            error_message=review_error,
        )
        saved = repository.save_run(result, workflow=workflow)

        exported_paths: list[str] = []
        if workflow is not None:
            if excel_exporter is not None and settings.auto_export_excel:
                xlsx_path = excel_exporter.upsert_result(saved)
                exported_paths.append(str(xlsx_path))
            if file_exporter is not None and settings.auto_export_files:
                json_path, csv_path = file_exporter.export_result(saved)
                exported_paths.append(str(json_path))
                if csv_path is not None:
                    exported_paths.append(str(csv_path))

        saved.exported_files = exported_paths
        return {"result": saved}

    def route_after_classify(state: DocumentPipelineState) -> str:
        if state.get("workflow") is None:
            return "persist"
        return "extract_validate"

    def route_after_validation(state: DocumentPipelineState) -> str:
        validation = cast(ValidationResult, _require(state, "validation"))
        if validation.is_valid or cast(int, _require(state, "attempt")) > (
            1 + settings.max_extraction_retries
        ):
            return "persist"
        return "extract_validate"

    graph = StateGraph(DocumentPipelineState)
    graph.add_node("preprocess", preprocess)
    graph.add_node("ocr", ocr)
    graph.add_node("classify", classify)
    graph.add_node("extract_validate", extract_validate)
    graph.add_node("persist", persist)
    graph.add_edge(START, "preprocess")
    graph.add_edge("preprocess", "ocr")
    graph.add_edge("ocr", "classify")
    graph.add_conditional_edges(
        "classify",
        route_after_classify,
        {"extract_validate": "extract_validate", "persist": "persist"},
    )
    graph.add_conditional_edges(
        "extract_validate",
        route_after_validation,
        {"extract_validate": "extract_validate", "persist": "persist"},
    )
    graph.add_edge("persist", END)
    return graph.compile()
