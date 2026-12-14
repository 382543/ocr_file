"""Core Pydantic domain, workflow, OCR, and pipeline result models."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class DigitizationStatus(str, Enum):
    """Final or intermediate state of a digitized document."""

    COMPLETED = "completed"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


class BoundingBox(BaseModel):
    """Normalized or pixel bounding box for an OCR text block."""

    x1: float
    y1: float
    x2: float
    y2: float


class OCRTextBlock(BaseModel):
    """Single text segment extracted by an OCR engine."""

    text: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    page: int = Field(default=1, ge=1)
    bbox: BoundingBox | None = None


class OCRResult(BaseModel):
    """Output of the OCR stage."""

    engine: str
    full_text: str
    blocks: list[OCRTextBlock] = Field(default_factory=list)
    page_count: int = Field(default=1, ge=1)
    average_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)


class WorkflowFieldSpec(BaseModel):
    """Schema definition for one extracted field in a workflow."""

    name: str
    field_type: Literal["string", "number", "integer", "date", "boolean", "list", "object"] = "string"
    required: bool = False
    description: str = ""
    example: Any = None
    regex: str | None = None
    allowed_values: list[str] | None = None


class WorkflowRuleSpec(BaseModel):
    """Cross-field or domain validation rule in a workflow."""

    name: str
    rule_type: Literal["sum_equals", "date_lte", "non_negative", "non_empty_if"]
    params: dict[str, Any] = Field(default_factory=dict)
    message: str


class WorkflowDefinition(BaseModel):
    """Declarative workflow specification for a document category."""

    doc_type: str
    display_name: str
    description: str
    keywords: list[str] = Field(default_factory=list)
    target_table: str = "extracted_records"
    upsert_key: list[str] = Field(default_factory=list)
    min_confidence: float = Field(default=0.70, ge=0.0, le=1.0)
    extraction_instructions: str = ""
    fields: list[WorkflowFieldSpec] = Field(default_factory=list)
    validation_rules: list[WorkflowRuleSpec] = Field(default_factory=list)


class ClassificationResult(BaseModel):
    """Output of the Classification Agent."""

    doc_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""
    candidate_scores: dict[str, float] = Field(default_factory=dict)


class ValidationIssue(BaseModel):
    """Single validation failure or warning."""

    field: str
    message: str
    severity: Literal["error", "warning"] = "error"


class ValidationResult(BaseModel):
    """Validation result for extracted structured data."""

    is_valid: bool
    issues: list[ValidationIssue] = Field(default_factory=list)

    @property
    def error_messages(self) -> list[str]:
        return [f"{i.field}: {i.message}" for i in self.issues if i.severity == "error"]


class ExtractionResult(BaseModel):
    """Structured data extracted by the Extraction Agent."""

    doc_type: str
    data: dict[str, Any] = Field(default_factory=dict)
    field_confidences: dict[str, float] = Field(default_factory=dict)
    overall_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    attempts: int = Field(default=1, ge=1)
    provider: str = ""


class AuditStep(BaseModel):
    """One recorded step in the agentic pipeline execution."""

    stage: str
    status: Literal["ok", "warning", "error"]
    detail: str
    duration_ms: float = 0.0
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DigitizationResult(BaseModel):
    """End-to-end result returned by the Digitization Orchestrator."""

    document_id: int | None = None
    file_name: str
    file_hash: str
    status: DigitizationStatus
    classification: ClassificationResult
    ocr: OCRResult
    extraction: ExtractionResult | None = None
    validation: ValidationResult | None = None
    db_table: str | None = None
    db_record_id: str | None = None
    exported_files: list[str] = Field(default_factory=list)
    audit_trail: list[AuditStep] = Field(default_factory=list)
    error_message: str | None = None


class StoredExcelFile(BaseModel):
    """Metadata for an Excel/CSV workbook stored for AI Q&A and feedback."""

    file_id: str
    file_name: str
    path: str
    is_default: bool = False
    sheets: list[str] = Field(default_factory=list)
    row_counts: dict[str, int] = Field(default_factory=dict)
    size_bytes: int = 0
    updated_at: str = ""


class ExcelChatMessage(BaseModel):
    """One turn in a conversation with the Excel Feedback AI."""

    role: Literal["user", "assistant"]
    content: str


class ExcelAskRequest(BaseModel):
    """Question request sent to the Excel Feedback AI."""

    question: str = Field(..., min_length=1)
    file_id: str | None = Field(default=None, description="Target stored Excel file ID or filename; defaults to digitized workbook or latest uploaded file.")
    sheet_name: str | None = Field(default=None, description="Optional specific sheet to focus on.")
    history: list[ExcelChatMessage] = Field(default_factory=list)


class ExcelAnswer(BaseModel):
    """Structured answer and actionable feedback returned by the Excel Feedback AI."""

    file_id: str
    file_name: str
    question: str
    answer: str
    feedback_points: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    referenced_sheets: list[str] = Field(default_factory=list)
    matched_rows_count: int = 0
    provider: str = ""
