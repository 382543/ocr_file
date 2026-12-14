"""End-to-end stateful orchestrator for document digitization workflows."""

from __future__ import annotations

from pathlib import Path
from typing import cast

from src.agents.classifier import ClassificationAgent
from src.agents.document_graph import DocumentPipelineState, build_document_graph
from src.agents.extractor import ExtractionAgent
from src.agents.validator import ValidationAgent
from src.config import Settings
from src.db.repository import DigitizationRepository
from src.exporters.excel_exporter import ExcelExporter
from src.exporters.file_exporter import FileExporter
from src.llm.base import BaseVisionLLM
from src.models import DigitizationResult
from src.ocr.base import BaseOCREngine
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
        self.graph = build_document_graph(
            settings=settings,
            registry=registry,
            ocr_engine=ocr_engine,
            classifier=self.classifier,
            extractor=self.extractor,
            validator=self.validator,
            repository=repository,
            excel_exporter=excel_exporter,
            file_exporter=file_exporter,
        )

    def process_file(
        self,
        file_path: str | Path | None = None,
        *,
        file_bytes: bytes | None = None,
        file_name: str | None = None,
        forced_doc_type: str | None = None,
    ) -> DigitizationResult:
        """Execute the full digitization workflow on a single document."""
        state = cast(
            DocumentPipelineState,
            {
                "file_path": file_path,
                "file_bytes": file_bytes,
                "file_name": file_name,
                "forced_doc_type": forced_doc_type,
                "prepared": None,
                "ocr_result": None,
                "classification": None,
                "workflow": None,
                "extraction": None,
                "validation": None,
                "attempt": 1,
                "previous_data": None,
                "previous_errors": None,
                "audit_trail": [],
                "review_error": None,
                "result": None,
            },
        )
        result = self.graph.invoke(state).get("result")
        if result is None:
            raise RuntimeError("Document graph completed without a persisted result.")
        return result
