"""Validated request and response models for the cross-source assistant."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class AssistantMessage(BaseModel):
    """One user or assistant transcript message."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class AssistantChatRequest(BaseModel):
    """Question and optional browser-provided conversation context."""

    question: str = Field(min_length=1, max_length=4000)
    history: list[AssistantMessage] = Field(default_factory=list, max_length=100)


class AssistantSource(BaseModel):
    """Evidence locator validated against this turn's retrieved/tool data."""

    id: str
    kind: Literal["document", "workbook", "sql"]
    label: str
    locator: str
    excerpt: str
    status: str | None = None


class AssistantResponse(BaseModel):
    """Grounded answer, recommendations, deterministic metrics, and citations."""

    answer: str
    recommendations: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    sources: list[AssistantSource] = Field(default_factory=list)
    provider: str = ""


class AssistantStatus(BaseModel):
    """Local LM Studio configuration and model availability."""

    ready: bool
    base_url: str
    chat_model: str
    embedding_model: str
    message: str
