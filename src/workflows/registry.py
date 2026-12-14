"""Load, validate, and persist YAML document digitization workflows."""

from __future__ import annotations

from pathlib import Path

import yaml

from src.models import WorkflowDefinition, WorkflowFieldSpec

GENERAL_FALLBACK_WORKFLOW = WorkflowDefinition(
    doc_type="general_document",
    display_name="General Document",
    description=(
        "Universal fallback workflow for any arbitrary document type not covered by "
        "a specialized schema (e.g., letters, reports, certificates, contracts, notes)."
    ),
    keywords=[],
    target_table="extracted_records",
    upsert_key=["title", "document_date"],
    min_confidence=0.45,
    extraction_instructions=(
        "Identify the document's natural category, title, dates (YYYY-MM-DD), "
        "people/organizations, monetary amounts, key-value metadata, and a concise summary."
    ),
    fields=[
        WorkflowFieldSpec(
            name="detected_category",
            field_type="string",
            required=False,
            description="Inferred document category (e.g., medical_report, contract, letter)",
        ),
        WorkflowFieldSpec(
            name="title",
            field_type="string",
            required=False,
            description="Document title or heading",
        ),
        WorkflowFieldSpec(
            name="document_date",
            field_type="date",
            required=False,
            description="Primary document date in YYYY-MM-DD format",
        ),
        WorkflowFieldSpec(
            name="parties",
            field_type="list",
            required=False,
            description="People or organizations mentioned in the document",
        ),
        WorkflowFieldSpec(
            name="amounts",
            field_type="list",
            required=False,
            description="Important monetary amounts or numbers found",
        ),
        WorkflowFieldSpec(
            name="key_fields",
            field_type="object",
            required=False,
            description="Key-value pairs of important structured attributes extracted from text",
        ),
        WorkflowFieldSpec(
            name="summary",
            field_type="string",
            required=True,
            description="Concise summary of the document's important information",
        ),
    ],
    validation_rules=[],
)


class WorkflowRegistry:
    """In-memory and YAML-backed registry of digitization workflows."""

    def __init__(self, workflows_dir: Path | str = Path("workflows")) -> None:
        self.workflows_dir = Path(workflows_dir)
        self.workflows_dir.mkdir(parents=True, exist_ok=True)
        self._workflows: dict[str, WorkflowDefinition] = {}
        self.reload()

    def reload(self) -> None:
        """Reload all workflow YAML specs from disk."""
        self._workflows.clear()
        for path in sorted(self.workflows_dir.glob("*.y*ml")):
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not raw:
                continue
            wf = WorkflowDefinition.model_validate(raw)
            self._workflows[wf.doc_type] = wf

    def list_workflows(self) -> list[WorkflowDefinition]:
        """Return all registered workflows sorted by doc_type."""
        return [self._workflows[k] for k in sorted(self._workflows)]

    def get(self, doc_type: str) -> WorkflowDefinition | None:
        """Retrieve a workflow by doc_type (including built-in general fallback)."""
        if doc_type == GENERAL_FALLBACK_WORKFLOW.doc_type:
            return GENERAL_FALLBACK_WORKFLOW
        return self._workflows.get(doc_type)

    @staticmethod
    def get_fallback_workflow() -> WorkflowDefinition:
        """Return the universal fallback workflow for arbitrary document types."""
        return GENERAL_FALLBACK_WORKFLOW

    def register(self, workflow: WorkflowDefinition, *, save: bool = True) -> WorkflowDefinition:
        """Register (or update) a workflow in memory and optionally save as YAML."""
        self._workflows[workflow.doc_type] = workflow
        if save:
            target_path = self.workflows_dir / f"{workflow.doc_type}.yaml"
            payload = workflow.model_dump(mode="json")
            target_path.write_text(
                yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
        return workflow
