from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from src.assistant.client import LMStudioClient
from src.api.app import create_app
from src.config import Settings
from src.db.orm import DocumentRecord
from src.llm.providers import HeuristicFallbackLLM
from src.runtime import build_pipeline


class AssistantAPITests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="assistant_api_"))
        workflows_dir = self.tmp_dir / "workflows"
        shutil.copytree(Path("workflows"), workflows_dir)
        self.settings = Settings(
            database_url=f"sqlite:///{self.tmp_dir / 'api.db'}",
            workflows_dir=workflows_dir,
            excel_export_path=self.tmp_dir / "exports" / "api_export.xlsx",
            files_export_dir=self.tmp_dir / "exports" / "files",
            excel_store_dir=self.tmp_dir / "workbooks",
            assistant_index_path=self.tmp_dir / "assistant_index.sqlite3",
            lm_studio_chat_model="chat-model",
            lm_studio_embedding_model="embed-model",
        )
        self.ctx = build_pipeline(self.settings, llm=HeuristicFallbackLLM())
        self.client = TestClient(create_app(self.ctx))

    def tearDown(self) -> None:
        self.ctx.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_status_reports_unavailable_models_without_startup_failure(self) -> None:
        response = self.client.get("/assistant/status")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["ready"])
        self.assertIn("model", response.json()["message"].lower())

    def test_chat_validates_question_and_history(self) -> None:
        empty = self.client.post("/assistant/chat", json={"question": ""})
        invalid_history = self.client.post(
            "/assistant/chat",
            json={"question": "Find facts.", "history": [{"role": "system", "content": "bad"}]},
        )
        self.assertEqual(empty.status_code, 422)
        self.assertEqual(invalid_history.status_code, 422)

    def test_chat_returns_grounded_citation_and_sends_only_latest_12_messages(self) -> None:
        requests: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/embeddings"):
                body = json.loads(request.content)
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {"index": index, "embedding": [1.0, 0.0]}
                            for index, _ in enumerate(body["input"])
                        ]
                    },
                )
            if request.url.path.endswith("/chat/completions"):
                body = json.loads(request.content)
                requests.append(body)
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": json.dumps(
                                        {
                                            "answer": "Python is listed. [S1]",
                                            "recommendations": [],
                                            "source_ids": ["S1"],
                                        }
                                    ),
                                }
                            }
                        ]
                    },
                )
            if request.url.path.endswith("/models"):
                return httpx.Response(
                    200,
                    json={"data": [{"id": "chat-model"}, {"id": "embed-model"}]},
                )
            return httpx.Response(404)

        injected = LMStudioClient(
            self.settings.lm_studio_base_url,
            "chat-model",
            "embed-model",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        context = build_pipeline(
            self.settings,
            llm=HeuristicFallbackLLM(),
            assistant_client=injected,
        )
        try:
            with context.repository.session_factory.begin() as session:
                session.add(
                    DocumentRecord(
                        file_name="resume.pdf",
                        file_hash="c" * 64,
                        doc_type="resume",
                        status="completed",
                        ocr_text="Stored candidate has skills in Python.",
                        extracted_json={"skills": ["Python"]},
                    )
                )
            client = TestClient(create_app(context))
            response = client.post(
                "/assistant/chat",
                json={
                    "question": "Which skills are listed?",
                    "history": [
                        {"role": "user", "content": f"old-{index}"}
                        for index in range(15)
                    ],
                },
            )

            self.assertEqual(response.status_code, 200, response.text)
            body = response.json()
            self.assertEqual(body["answer"], "Python is listed. [S1]")
            self.assertEqual(body["sources"][0]["id"], "S1")
            self.assertEqual(body["sources"][0]["label"], "resume.pdf")
            submitted = requests[0]["messages"]
            history_messages = [
                message for message in submitted if message["content"].startswith("old-")
            ]
            self.assertEqual(len(history_messages), 12)
            self.assertEqual(history_messages[0]["content"], "old-3")
        finally:
            context.close()

    def test_chat_maps_missing_local_models_to_503(self) -> None:
        missing = LMStudioClient(
            self.settings.lm_studio_base_url,
            "",
            "",
            http_client=httpx.Client(transport=httpx.MockTransport(lambda _request: self.fail())),
        )
        context = build_pipeline(
            self.settings,
            llm=HeuristicFallbackLLM(),
            assistant_client=missing,
        )
        try:
            response = TestClient(create_app(context)).post(
                "/assistant/chat", json={"question": "Find stored data."}
            )
            self.assertEqual(response.status_code, 503)
            self.assertIn("LM_STUDIO_EMBEDDING_MODEL", response.json()["detail"])
        finally:
            context.close()

    def test_chat_maps_malformed_model_responses_to_502(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/embeddings"):
                body = json.loads(request.content)
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {"index": index, "embedding": [1.0, 0.0]}
                            for index, _ in enumerate(body["input"])
                        ]
                    },
                )
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant"}}]})

        client = LMStudioClient(
            self.settings.lm_studio_base_url,
            "chat-model",
            "embed-model",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        context = build_pipeline(
            self.settings,
            llm=HeuristicFallbackLLM(),
            assistant_client=client,
        )
        try:
            response = TestClient(create_app(context)).post(
                "/assistant/chat", json={"question": "Find stored data."}
            )
            self.assertEqual(response.status_code, 502)
        finally:
            context.close()


if __name__ == "__main__":
    unittest.main()
