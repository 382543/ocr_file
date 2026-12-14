"""End-to-end stateful orchestrator for document digitization workflows."""

from __future__ import annotations

import time
from pathlib import Path

from src.agents.classifier import ClassificationAgent
from src.agents.extractor import ExtractionAgent
from src.agents.validator import ValidationAgent
from src.config import Settings
from src.db.repository import DigitizationRepository
from src.exporters.excel_exporter import ExcelExporter
from src.exporters.file_exporter import FileExporter
from src.llm.base import BaseVisionLLM
from src.models import (
    AuditStep,
    ClassificationResult,
    DigitizationResult,
    DigitizationStatus,
    OCRResult,
    ValidationResult,
)
from src.ocr.base import BaseOCREngine
from src.ocr.preprocess import PreparedDocument, prepare_document
from src.workflows.registry import WorkflowRegistry


class DigitizationOrchestrator:
    """Runs classification -> OCR -> extraction -> validation/repair -> DB upsert."""

    def __init__(
        self,
        *,
        settings: Settings,
        registry: WorkflowRegistry,
        ocr_engine: BaseOCREngine,
        llm: BaseVisionLLM,
        repository: DigitizationRepository,
        excel_exporter: ExcelExporter | None = None,
        file_exporter: FileExporter | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.ocr_engine = ocr_engine
        self.llm = llm
        self.repository = repository
        self.excel_exporter = excel_exporter
        self.file_exporter = file_exporter

        self.classifier = ClassificationAgent(llm)
        self.extractor = ExtractionAgent(llm)
        self.validator = ValidationAgent()

    def process_file(
        self,
        file_path: str | Path | None = None,
        *,
        file_bytes: bytes | None = None,
        file_name: str | None = None,
        forced_doc_type: str | None = None,
    ) -> DigitizationResult:
        """Execute the full digitization workflow on a single document."""
        audit: list[AuditStep] = []

        # 1. Ingestion & Preprocessing
        t0 = time.perf_counter()
        prepared: PreparedDocument = prepare_document(
            file_path, file_bytes=file_bytes, file_name=file_name
        )
        audit.append(
            AuditStep(
                stage="preprocess",
                status="ok",
                detail=f"Prepared '{prepared.file_name}' ({prepared.page_count} page(s), sha256={prepared.file_hash[:12]}).",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
        )

        # 2. OCR Extraction
        t0 = time.perf_counter()
        ocr_result: OCRResult = self.ocr_engine.extract(prepared)
        ocr_status = "ok" if ocr_result.full_text.strip() else "warning"
        audit.append(
            AuditStep(
                stage="ocr",
                status=ocr_status,
                detail=(
                    f"Engine '{ocr_result.engine}' extracted {len(ocr_result.full_text)} chars "
                    f"(avg_conf={ocr_result.average_confidence:.2f})."
                ),
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
        )

        # 3. Document Classification
        t0 = time.perf_counter()
        workflows = self.registry.list_workflows()
        if forced_doc_type:
            classification = ClassificationResult(
                doc_type=forced_doc_type,
                confidence=1.0,
                reasoning="Explicit doc_type override supplied by caller.",
                candidate_scores={forced_doc_type: 1.0},
            )
        else:
            classification = self.classifier.classify(prepared, ocr_result, workflows)

        workflow = self.registry.get(classification.doc_type)
        if workflow is None or classification.confidence < self.settings.min_classification_confidence:
            if self.settings.allow_general_fallback:
                workflow = self.registry.get_fallback_workflow()
                classification.doc_type = workflow.doc_type
                audit.append(
                    AuditStep(
                        stage="classify",
                        status="warning",
                        detail=(
                            f"Low/unmatched category; routed to '{workflow.doc_type}' "
                            f"universal extractor (orig_conf={classification.confidence:.2f})."
                        ),
                        duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                    )
                )
            else:
                audit.append(
                    AuditStep(
                        stage="classify",
                        status="warning",
                        detail=(
                            f"Routed to review: doc_type='{classification.doc_type}', "
                            f"confidence={classification.confidence:.2f}."
                        ),
                        duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                    )
                )
                result = DigitizationResult(
                    file_name=prepared.file_name,
                    file_hash=prepared.file_hash,
                    status=DigitizationStatus.NEEDS_REVIEW,
                    classification=classification,
                    ocr=ocr_result,
                    audit_trail=audit,
                    error_message="Document could not be confidently matched to a registered workflow.",
                )
                return self.repository.save_run(result, workflow=None)
        else:
            audit.append(
                AuditStep(
                    stage="classify",
                    status="ok",
                    detail=f"Matched workflow '{workflow.doc_type}' (confidence={classification.confidence:.2f}).",
                    duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                )
            )

        # 4. Workflow-driven Extraction + Self-Correction Loop
        extraction = None
        validation: ValidationResult | None = None
        max_attempts = 1 + self.settings.max_extraction_retries
        previous_errors: list[str] | None = None
        previous_data = None

        for attempt in range(1, max_attempts + 1):
            t0 = time.perf_counter()
            extraction = self.extractor.extract(
                prepared,
                ocr_result,
                workflow,
                attempt=attempt,
                previous_data=previous_data,
                previous_errors=previous_errors,
            )
            validation = self.validator.validate(
                workflow,
                extraction,
                min_confidence=workflow.min_confidence,
            )
            elapsed = round((time.perf_counter() - t0) * 1000, 2)

            if validation.is_valid:
                audit.append(
                    AuditStep(
                        stage=f"extract_validate_attempt_{attempt}",
                        status="ok",
                        detail=f"Extracted and validated {len(extraction.data)} fields (conf={extraction.overall_confidence:.2f}).",
                        duration_ms=elapsed,
                    )
                )
                break

            previous_errors = validation.error_messages
            previous_data = extraction.data
            audit.append(
                AuditStep(
                    stage=f"extract_validate_attempt_{attempt}",
                    status="warning",
                    detail=f"Validation issues ({len(previous_errors)}): {'; '.join(previous_errors[:3])}",
                    duration_ms=elapsed,
                )
            )

        # 5. Finalize Status & Persist to Database
        is_valid = bool(validation and validation.is_valid)
        final_status = DigitizationStatus.COMPLETED if is_valid else DigitizationStatus.NEEDS_REVIEW

        result = DigitizationResult(
            file_name=prepared.file_name,
            file_hash=prepared.file_hash,
            status=final_status,
            classification=classification,
            ocr=ocr_result,
            extraction=extraction,
            validation=validation,
            audit_trail=audit,
        )
        saved = self.repository.save_run(result, workflow=workflow)

        exported_paths: list[str] = []
        if self.excel_exporter is not None and self.settings.auto_export_excel:
            xlsx_path = self.excel_exporter.upsert_result(saved)
            exported_paths.append(str(xlsx_path))
        if self.file_exporter is not None and self.settings.auto_export_files:
            json_path, csv_path = self.file_exporter.export_result(saved)
            exported_paths.append(str(json_path))
            if csv_path is not None:
                exported_paths.append(str(csv_path))

        saved.exported_files = exported_paths
        return saved
