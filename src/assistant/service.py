"""Public assistant operations used by the FastAPI application."""

from __future__ import annotations

from typing import Any

from langgraph.graph.state import CompiledStateGraph

from src.assistant.client import LMStudioClient
from src.assistant.graph import AssistantGraphError
from src.assistant.schemas import AssistantMessage, AssistantResponse, AssistantStatus


class AssistantService:
    """Encapsulate chat graph invocation, model status, and client cleanup."""

    def __init__(self, client: LMStudioClient, graph: CompiledStateGraph) -> None:
        self.client = client
        self.graph = graph

    def ask(
        self, question: str, history: list[AssistantMessage]
    ) -> AssistantResponse:
        """Generate a grounded answer using the supplied recent history."""
        result: dict[str, Any] = self.graph.invoke(
            {
                "question": question,
                "history": [message.model_dump() for message in history[-12:]],
            }
        )
        response = result.get("response")
        if not isinstance(response, AssistantResponse):
            raise AssistantGraphError("Assistant graph returned no validated response.")
        return response

    def status(self) -> AssistantStatus:
        """Report local model setup without requiring it during app startup."""
        return AssistantStatus.model_validate(self.client.status())

    def close(self) -> None:
        """Close the LM Studio client when the pipeline shuts down."""
        self.client.close()
