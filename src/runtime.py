"""Application dependency wiring for orchestrator, workflow builder, and DB."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import Engine

from src.agents.orchestrator import DigitizationOrchestrator
from src.assistant.client import LMStudioClient
from src.assistant.corpus import AssistantCorpus
from src.assistant.graph import build_assistant_graph
from src.assistant.index import LocalVectorIndex
from src.assistant.service import AssistantService
from src.assistant.tools import AssistantTools
from src.config import Settings, get_settings
from src.db.repository import DigitizationRepository
from src.db.session import create_db_engine, create_session_factory, init_db
from src.excel_ai.analyst import ExcelFeedbackAgent
from src.excel_ai.store import ExcelStore
from src.exporters.excel_exporter import ExcelExporter
from src.exporters.file_exporter import FileExporter
from src.llm.base import BaseVisionLLM
from src.llm.providers import build_llm_provider
from src.ocr.base import BaseOCREngine
from src.ocr.engines import build_ocr_engine
from src.workflows.builder import WorkflowBuilderAgent
from src.workflows.registry import WorkflowRegistry


@dataclass
class PipelineContext:
    """Bundled runtime services for CLI, FastAPI, and programmatic use."""

    settings: Settings
    engine: Engine
    registry: WorkflowRegistry
    llm: BaseVisionLLM
    ocr_engine: BaseOCREngine
    repository: DigitizationRepository
    orchestrator: DigitizationOrchestrator
    workflow_builder: WorkflowBuilderAgent
    excel_exporter: ExcelExporter
    file_exporter: FileExporter
    excel_store: ExcelStore
    excel_ai: ExcelFeedbackAgent
    assistant: AssistantService

    def close(self) -> None:
        """Close assistant resources and dispose the SQLAlchemy pool."""
        self.assistant.close()
        self.engine.dispose()


def build_pipeline(
    settings: Settings | None = None,
    *,
    llm: BaseVisionLLM | None = None,
    ocr_engine: BaseOCREngine | None = None,
    assistant_client: LMStudioClient | None = None,
) -> PipelineContext:
    """Instantiate and wire all pipeline components."""
    cfg = settings or get_settings()
    engine = create_db_engine(cfg.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    registry = WorkflowRegistry(cfg.workflows_dir)
    resolved_llm = llm or build_llm_provider(cfg)
    resolved_ocr = ocr_engine or build_ocr_engine(cfg, resolved_llm)
    repository = DigitizationRepository(session_factory)
    excel_exporter = ExcelExporter(cfg.excel_export_path)
    file_exporter = FileExporter(cfg.files_export_dir)
    excel_store = ExcelStore(cfg.excel_store_dir, default_workbook=cfg.excel_export_path)
    excel_ai = ExcelFeedbackAgent(resolved_llm, excel_store)
    resolved_assistant_client = assistant_client or LMStudioClient(
        cfg.lm_studio_base_url,
        cfg.lm_studio_chat_model,
        cfg.lm_studio_embedding_model,
    )
    assistant_corpus = AssistantCorpus(
        repository,
        excel_store,
        LocalVectorIndex(cfg.assistant_index_path),
        resolved_assistant_client,
    )
    assistant_tools = AssistantTools(repository, excel_store, assistant_corpus)
    assistant = AssistantService(
        resolved_assistant_client,
        build_assistant_graph(resolved_assistant_client, assistant_corpus, assistant_tools),
    )
    orchestrator = DigitizationOrchestrator(
        settings=cfg,
        registry=registry,
        ocr_engine=resolved_ocr,
        llm=resolved_llm,
        repository=repository,
        excel_exporter=excel_exporter,
        file_exporter=file_exporter,
    )
    workflow_builder = WorkflowBuilderAgent(resolved_llm, registry)

    return PipelineContext(
        settings=cfg,
        engine=engine,
        registry=registry,
        llm=resolved_llm,
        ocr_engine=resolved_ocr,
        repository=repository,
        orchestrator=orchestrator,
        workflow_builder=workflow_builder,
        excel_exporter=excel_exporter,
        file_exporter=file_exporter,
        excel_store=excel_store,
        excel_ai=excel_ai,
        assistant=assistant,
    )
