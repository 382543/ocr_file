"""FastAPI REST API for document digitization, HITL review, and workflow management."""

from __future__ import annotations

from threading import Lock
from typing import Any
from zipfile import BadZipFile

from fastapi import FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from src.api.ui import EXCEL_AI_HTML
from src.assistant.client import (
    LMStudioConfigurationError,
    LMStudioRequestError,
    LMStudioResponseError,
)
from src.assistant.graph import AssistantGraphError
from src.assistant.schemas import (
    AssistantChatRequest,
    AssistantResponse,
    AssistantStatus,
)
from src.exporters.document_cleanup import remove_document_exports
from src.models import (
    DigitizationResult,
    ExcelAnswer,
    ExcelAskRequest,
    StoredExcelFile,
    WorkflowDefinition,
)
from src.ocr.converters import DocumentConversionError
from src.ocr.preprocess import InvalidDocumentError
from src.runtime import PipelineContext, build_pipeline


class CreateWorkflowRequest(BaseModel):
    """Request payload to generate a new workflow via WorkflowBuilderAgent."""

    name: str = Field(..., min_length=2, description="Snake-case document type identifier")
    description: str = Field(..., min_length=5, description="Description of document type and fields")
    sample_text: str = Field(default="", description="Optional sample OCR text from a representative doc")
    target_table: str = Field(default="extracted_records")


class ApproveDocumentRequest(BaseModel):
    """Optional field overrides when approving a needs_review document."""

    overrides: dict[str, Any] = Field(default_factory=dict)


def create_app(context: PipelineContext | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    ctx = context or build_pipeline()
    export_lock = Lock()

    app = FastAPI(
        title="Agentic Document Digitization API",
        version="0.1.0",
        description="End-to-end classification, OCR, Vision LM extraction, validation, and DB upsert.",
    )
    app.state.ctx = ctx

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "llm_provider": ctx.llm.name,
            "vision_enabled": ctx.llm.supports_vision(),
            "workflows_loaded": len(ctx.registry.list_workflows()),
            "database_url": ctx.settings.database_url.split("@")[-1],
        }

    @app.get("/workflows", response_model=list[WorkflowDefinition])
    def list_workflows() -> list[WorkflowDefinition]:
        return ctx.registry.list_workflows()

    @app.post("/workflows", response_model=WorkflowDefinition)
    def register_workflow(workflow: WorkflowDefinition) -> WorkflowDefinition:
        return ctx.registry.register(workflow, save=True)

    @app.post("/workflows/generate", response_model=WorkflowDefinition)
    def generate_workflow(req: CreateWorkflowRequest) -> WorkflowDefinition:
        return ctx.workflow_builder.build_and_register(
            name=req.name,
            description=req.description,
            sample_text=req.sample_text,
            target_table=req.target_table,
        )

    async def process_upload(file: UploadFile, doc_type: str | None = None) -> DigitizationResult:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        try:
            with export_lock:
                return ctx.orchestrator.process_file(
                    file_bytes=raw,
                    file_name=file.filename or "document.bin",
                    forced_doc_type=doc_type or None,
                )
        except (InvalidDocumentError, DocumentConversionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/documents/digitize", response_model=DigitizationResult)
    async def digitize_document(
        file: UploadFile = File(...),
        doc_type: str | None = Form(default=None),
    ) -> DigitizationResult:
        return await process_upload(file, doc_type)

    @app.post("/documents/batch", response_model=list[DigitizationResult])
    async def digitize_batch(files: list[UploadFile] = File(...)) -> list[DigitizationResult]:
        return [await process_upload(file) for file in files]

    @app.get("/documents")
    def list_documents(
        doc_type: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        return ctx.repository.list_documents(doc_type=doc_type, status=status, limit=limit)

    @app.get("/documents/{document_id}")
    def get_document(document_id: int) -> dict[str, Any]:
        doc = ctx.repository.get_document(document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        return doc

    @app.delete("/documents/{document_id}", status_code=204)
    def delete_document(document_id: int, if_match: str | None = Header(None)) -> Response:
        with export_lock:
            doc = get_document(document_id)
            file_hash = doc["file_hash"]
            if if_match is not None and if_match != f'"{file_hash}"':
                raise HTTPException(412, "This document changed. Refresh the list and try again.")
            try:
                with remove_document_exports(
                    file_hash, ctx.settings.excel_export_path, ctx.settings.files_export_dir
                ):
                    if not ctx.repository.delete_document(document_id, file_hash):
                        raise HTTPException(404, "Document not found.")
            except (OSError, BadZipFile, ValueError) as exc:
                raise HTTPException(
                    409, "Could not update exports. Close any open export files and try again."
                ) from exc
        return Response(status_code=204)

    @app.post("/documents/{document_id}/approve")
    def approve_document(document_id: int, body: ApproveDocumentRequest) -> dict[str, Any]:
        doc = ctx.repository.get_document(document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        wf = ctx.registry.get(doc["doc_type"])
        if wf is None:
            raise HTTPException(
                status_code=400,
                detail=f"No workflow registered for doc_type '{doc['doc_type']}'.",
            )
        return ctx.repository.approve_and_upsert(
            document_id, wf, overrides=body.overrides
        )

    @app.get("/records/{doc_type}")
    def list_domain_records(doc_type: str, limit: int = 100) -> list[dict[str, Any]]:
        return ctx.repository.list_domain_records(doc_type, limit=limit)

    @app.post("/export/sync")
    def sync_excel_export() -> dict[str, str]:
        with export_lock:
            out_path = ctx.excel_exporter.sync_from_repository(ctx.repository)
        return {"excel_path": str(out_path)}

    @app.get("/export/excel")
    def download_excel() -> FileResponse:
        with export_lock:
            out_path = ctx.excel_exporter.sync_from_repository(ctx.repository)
        return FileResponse(
            path=out_path,
            filename=out_path.name,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    @app.get("/excel-ai", response_class=HTMLResponse)
    def excel_ai_ui() -> HTMLResponse:
        return HTMLResponse(content=EXCEL_AI_HTML)

    @app.post("/assistant/chat", response_model=AssistantResponse)
    def chat_with_assistant(req: AssistantChatRequest) -> AssistantResponse:
        try:
            return ctx.assistant.ask(req.question, req.history[-12:])
        except (LMStudioConfigurationError, LMStudioRequestError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (LMStudioResponseError, AssistantGraphError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/assistant/status", response_model=AssistantStatus)
    def assistant_status() -> AssistantStatus:
        return ctx.assistant.status()

    @app.get("/excel-ai/files", response_model=list[StoredExcelFile])
    def list_excel_files() -> list[StoredExcelFile]:
        return ctx.excel_store.list_files()

    @app.post("/excel-ai/upload", response_model=StoredExcelFile)
    async def upload_excel_file(file: UploadFile = File(...)) -> StoredExcelFile:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded Excel file is empty.")
        try:
            return ctx.excel_store.save_upload(raw, file.filename or "workbook.xlsx")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/excel-ai/ask", response_model=ExcelAnswer)
    def ask_excel_ai(req: ExcelAskRequest) -> ExcelAnswer:
        try:
            return ctx.excel_ai.ask(
                req.question,
                file_id=req.file_id,
                sheet_name=req.sheet_name,
                history=req.history,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()
