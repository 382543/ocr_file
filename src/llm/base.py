"""Abstract Vision LM / LLM interface and JSON parsing utilities."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from an LLM response string."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object at top level of LLM response.")
    return parsed


class BaseVisionLLM(ABC):
    """Contract for multimodal Vision-Language and text LLM backends."""

    name: str = "base"

    @abstractmethod
    def supports_vision(self) -> bool:
        """Whether this provider accepts image inputs."""

    @abstractmethod
    def generate_json(
        self,
        prompt: str,
        *,
        images_png: list[bytes] | None = None,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Generate a structured JSON dictionary given prompt and optional images."""

    def transcribe_images(self, images_png: list[bytes]) -> str:
        """Optional OCR fallback using the Vision LM directly."""
        payload = self.generate_json(
            "Transcribe all visible text in these document pages verbatim, preserving line breaks. "
            'Return JSON: {"text": "<full transcription>"}',
            images_png=images_png,
            system_prompt="You are a high-precision OCR transcription engine.",
        )
        return str(payload.get("text", "")).strip()
