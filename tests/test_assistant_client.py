from __future__ import annotations

import json
import unittest

import httpx

from src.assistant.client import (
    LMStudioClient,
    LMStudioConfigurationError,
    LMStudioRequestError,
    LMStudioResponseError,
)


class LMStudioClientTests(unittest.TestCase):
    def make_client(self, handler, *, chat_model="chat-model", embedding_model="embed-model"):
        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        return LMStudioClient(
            "http://localhost:1234/v1/",
            chat_model,
            embedding_model,
            http_client=http_client,
        )

    def test_embedding_request_uses_model_and_orders_vectors(self) -> None:
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [0.0, 1.0]},
                        {"index": 0, "embedding": [1.0, 0.0]},
                    ]
                },
            )

        client = self.make_client(handler)
        try:
            self.assertEqual(client.embed(["first", "second"]), [[1.0, 0.0], [0.0, 1.0]])
            self.assertEqual(str(requests[0].url), "http://localhost:1234/v1/embeddings")
            self.assertEqual(json.loads(requests[0].content)["model"], "embed-model")
            self.assertEqual(json.loads(requests[0].content)["input"], ["first", "second"])
        finally:
            client.close()

    def test_completion_sends_tool_schemas_and_returns_tool_call_message(self) -> None:
        requests = []
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search_documents", "arguments": '{"query":"resume"}'},
                }
            ],
        }

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json={"choices": [{"message": message}]})

        tools = [{"type": "function", "function": {"name": "search_documents"}}]
        client = self.make_client(handler)
        try:
            result = client.complete([{"role": "user", "content": "Find resume skills"}], tools)
            self.assertEqual(result, message)
            body = json.loads(requests[0].content)
            self.assertEqual(requests[0].url.path, "/v1/chat/completions")
            self.assertEqual(body["model"], "chat-model")
            self.assertEqual(body["tools"], tools)
        finally:
            client.close()

    def test_missing_model_configuration_fails_before_network_request(self) -> None:
        client = self.make_client(
            lambda _request: self.fail("The request must not be sent."),
            chat_model="",
        )
        try:
            with self.assertRaises(LMStudioConfigurationError):
                client.complete([], [])
        finally:
            client.close()

    def test_http_error_does_not_include_submitted_prompt(self) -> None:
        client = self.make_client(
            lambda _request: httpx.Response(503, text="private prompt data")
        )
        try:
            with self.assertRaises(LMStudioRequestError) as raised:
                client.complete([{"role": "user", "content": "private prompt data"}], [])
            self.assertNotIn("private prompt data", str(raised.exception))
        finally:
            client.close()

    def test_invalid_embedding_response_is_rejected(self) -> None:
        client = self.make_client(
            lambda _request: httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [0.1]}, {"index": 0, "embedding": [0.2]}]},
            )
        )
        try:
            with self.assertRaises(LMStudioResponseError):
                client.embed(["one", "two"])
        finally:
            client.close()

    def test_status_checks_configured_chat_and_embedding_models(self) -> None:
        client = self.make_client(
            lambda _request: httpx.Response(
                200,
                json={"data": [{"id": "chat-model"}, {"id": "embed-model"}]},
            )
        )
        try:
            status = client.status()
            self.assertTrue(status["ready"])
            self.assertEqual(status["chat_model"], "chat-model")
            self.assertEqual(status["embedding_model"], "embed-model")
        finally:
            client.close()

    def test_status_reports_missing_models_without_requesting(self) -> None:
        client = self.make_client(
            lambda _request: self.fail("The request must not be sent."),
            chat_model="",
        )
        try:
            status = client.status()
            self.assertFalse(status["ready"])
            self.assertIn("model", status["message"].lower())
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
