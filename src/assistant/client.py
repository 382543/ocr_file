"""OpenAI-compatible HTTP client for LM Studio chat and embedding models."""

from __future__ import annotations

import math
from typing import Any

import httpx


class LMStudioError(RuntimeError):
    """Base class for explicit LM Studio integration errors."""


class LMStudioConfigurationError(LMStudioError):
    """Raised when required local model settings are missing."""


class LMStudioRequestError(LMStudioError):
    """Raised when the local LM Studio server cannot complete a request."""


class LMStudioResponseError(LMStudioError):
    """Raised when LM Studio returns an invalid OpenAI-compatible response."""


class LMStudioClient:
    """Send chat/tool and embedding requests to a local LM Studio server."""

    def __init__(
        self,
        base_url: str,
        chat_model: str,
        embedding_model: str,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.chat_model = chat_model.strip()
        self.embedding_model = embedding_model.strip()
        self._owns_http_client = http_client is None
        self._http_client = http_client or httpx.Client(
            timeout=httpx.Timeout(120.0, connect=5.0)
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Return the assistant message from a chat completion response."""
        if not self.chat_model:
            raise LMStudioConfigurationError(
                "Set LM_STUDIO_CHAT_MODEL to a tool-capable model ID loaded in LM Studio."
            )

        try:
            response = self._http_client.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": self.chat_model,
                    "messages": messages,
                    "tools": tools,
                    "temperature": 0.1,
                },
            )
        except httpx.HTTPError as exc:
            raise LMStudioRequestError(
                "Cannot reach LM Studio chat completions. Check LM_STUDIO_BASE_URL and start its local server."
            ) from exc

        if not response.is_success:
            raise LMStudioRequestError(
                f"LM Studio chat completions returned HTTP {response.status_code}."
            )

        payload = self._json_response(response, "chat completions")
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LMStudioResponseError("LM Studio returned no chat completion choices.")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise LMStudioResponseError("LM Studio returned an invalid assistant message.")
        return message

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed text strings and return vectors in the same order as the input."""
        if not self.embedding_model:
            raise LMStudioConfigurationError(
                "Set LM_STUDIO_EMBEDDING_MODEL to an embedding model ID loaded in LM Studio."
            )
        if not texts:
            return []

        try:
            response = self._http_client.post(
                f"{self.base_url}/embeddings",
                json={"model": self.embedding_model, "input": texts},
            )
        except httpx.HTTPError as exc:
            raise LMStudioRequestError(
                "Cannot reach LM Studio embeddings. Check LM_STUDIO_BASE_URL and start its local server."
            ) from exc

        if not response.is_success:
            raise LMStudioRequestError(
                f"LM Studio embeddings returned HTTP {response.status_code}."
            )

        payload = self._json_response(response, "embeddings")
        data = payload.get("data")
        if not isinstance(data, list) or len(data) != len(texts):
            raise LMStudioResponseError("LM Studio returned an incomplete embeddings response.")

        indexed_vectors: dict[int, list[float]] = {}
        dimensions: int | None = None
        for item in data:
            if not isinstance(item, dict):
                raise LMStudioResponseError("LM Studio returned an invalid embedding item.")
            index = item.get("index")
            vector = item.get("embedding")
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index < 0
                or index >= len(texts)
                or index in indexed_vectors
                or not isinstance(vector, list)
                or not vector
            ):
                raise LMStudioResponseError("LM Studio returned an invalid embedding index or vector.")

            numbers: list[float] = []
            for value in vector:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise LMStudioResponseError("LM Studio returned a non-numeric embedding value.")
                number = float(value)
                if not math.isfinite(number):
                    raise LMStudioResponseError("LM Studio returned a non-finite embedding value.")
                numbers.append(number)
            if dimensions is not None and len(numbers) != dimensions:
                raise LMStudioResponseError("LM Studio returned embedding vectors with different sizes.")
            dimensions = len(numbers)
            indexed_vectors[index] = numbers

        if set(indexed_vectors) != set(range(len(texts))):
            raise LMStudioResponseError("LM Studio returned missing embedding indexes.")
        return [indexed_vectors[index] for index in range(len(texts))]

    def status(self) -> dict[str, Any]:
        """Report whether the configured chat and embedding models are available."""
        result: dict[str, Any] = {
            "ready": False,
            "base_url": self.base_url,
            "chat_model": self.chat_model,
            "embedding_model": self.embedding_model,
        }
        if not self.chat_model or not self.embedding_model:
            result["message"] = (
                "Set LM_STUDIO_CHAT_MODEL and LM_STUDIO_EMBEDDING_MODEL to model IDs loaded in LM Studio."
            )
            return result

        try:
            response = self._http_client.get(f"{self.base_url}/models")
        except httpx.HTTPError:
            result["message"] = (
                "Cannot reach LM Studio. Check LM_STUDIO_BASE_URL and start its local server."
            )
            return result
        if not response.is_success:
            result["message"] = f"LM Studio models endpoint returned HTTP {response.status_code}."
            return result

        try:
            payload = response.json()
        except ValueError:
            result["message"] = "LM Studio returned invalid JSON from its models endpoint."
            return result

        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            result["message"] = "LM Studio returned an invalid models list."
            return result
        available = {
            model.get("id")
            for model in data
            if isinstance(model, dict) and isinstance(model.get("id"), str)
        }
        missing = [
            model_id
            for model_id in (self.chat_model, self.embedding_model)
            if model_id not in available
        ]
        if missing:
            result["message"] = (
                "Configured model IDs are not loaded in LM Studio: " + ", ".join(missing)
            )
            return result

        result["ready"] = True
        result["message"] = "Configured chat and embedding models are available."
        return result

    def close(self) -> None:
        """Close only the HTTP client owned by this instance."""
        if self._owns_http_client:
            self._http_client.close()

    @staticmethod
    def _json_response(response: httpx.Response, endpoint: str) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise LMStudioResponseError(
                f"LM Studio returned invalid JSON from its {endpoint} endpoint."
            ) from exc
        if not isinstance(payload, dict):
            raise LMStudioResponseError(
                f"LM Studio returned an invalid response from its {endpoint} endpoint."
            )
        return payload
