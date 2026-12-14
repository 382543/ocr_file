"""Agent that generates new YAML digitization workflows from descriptions or samples."""

from __future__ import annotations

from src.llm.base import BaseVisionLLM
from src.models import WorkflowDefinition
from src.workflows.registry import WorkflowRegistry


class WorkflowBuilderAgent:
    """Synthesizes a WorkflowDefinition using the configured Vision LM / LLM."""

    SYSTEM_PROMPT = (
        "You are an expert document automation architect. "
        "Design a clean, practical document digitization workflow schema as JSON."
    )

    def __init__(self, llm: BaseVisionLLM, registry: WorkflowRegistry) -> None:
        self.llm = llm
        self.registry = registry

    def build_and_register(
        self,
        *,
        name: str,
        description: str,
        sample_text: str = "",
        sample_images_png: list[bytes] | None = None,
        target_table: str = "extracted_records",
    ) -> WorkflowDefinition:
        """Generate a WorkflowDefinition and persist it to the workflow registry."""
        normalized_name = name.strip().lower().replace(" ", "_")
        prompt = (
            "BUILD_WORKFLOW\n"
            f"WORKFLOW_NAME: {normalized_name}\n"
            f"DESCRIPTION: {description}\n"
            f"TARGET_TABLE: {target_table}\n\n"
            "Return a JSON object matching this structure:\n"
            "{\n"
            '  "doc_type": "<snake_case_id>",\n'
            '  "display_name": "<Human Name>",\n'
            '  "description": "<clear classification criteria>",\n'
            '  "keywords": ["kw1", "kw2"],\n'
            f'  "target_table": "{target_table}",\n'
            '  "upsert_key": ["primary_id_field"],\n'
            '  "min_confidence": 0.7,\n'
            '  "extraction_instructions": "<rules for normalizing dates/numbers>",\n'
            '  "fields": [\n'
            '    {"name": "field_name", "field_type": "string|number|integer|date|boolean|list|object", '
            '"required": true, "description": "...", "example": "..."}\n'
            "  ],\n"
            '  "validation_rules": []\n'
            "}\n"
        )
        if sample_text.strip():
            prompt += f"\n--- SAMPLE TEXT ---\n{sample_text.strip()}\n--- END SAMPLE TEXT ---\n"

        raw = self.llm.generate_json(
            prompt,
            images_png=sample_images_png,
            system_prompt=self.SYSTEM_PROMPT,
        )
        raw["doc_type"] = normalized_name
        raw.setdefault("target_table", target_table)
        workflow = WorkflowDefinition.model_validate(raw)
        return self.registry.register(workflow, save=True)
