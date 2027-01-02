from __future__ import annotations

import json
import unittest
from typing import Any

from src.assistant.graph import (
    AssistantGraphError,
    AssistantGraphIterationError,
    build_assistant_graph,
)
from src.assistant.index import IndexChunk
from src.assistant.schemas import AssistantResponse


class FakeCorpus:
    def __init__(self, chunks: list[IndexChunk] | None = None) -> None:
        self.chunks = chunks or []
        self.questions: list[str] = []

    def search(self, question: str, *, limit: int = 8) -> list[IndexChunk]:
        self.questions.append(question)
        return self.chunks[:limit]


class FakeTools:
    def __init__(self, results: dict[str, Any] | None = None) -> None:
        self.results = results or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, arguments))
        if name not in self.results:
            raise ValueError(f"Unknown fake tool {name}")
        return self.results[name]


class ScriptedClient:
    chat_model = "local-chat"

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = responses
        self.calls: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]):
        self.calls.append(messages)
        if not self.responses:
            raise AssertionError("No scripted model response remains.")
        return self.responses.pop(0)


def tool_call(name: str, arguments: str, call_id: str = "call-1") -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ],
    }


def final_message(source_ids: list[str], answer: str = "Python is listed.") -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": json.dumps(
            {
                "answer": answer,
                "recommendations": ["Consider roles that use Python."],
                "source_ids": source_ids,
            }
        ),
    }


class AssistantGraphTests(unittest.TestCase):
    def test_retrieval_tool_call_and_final_citation_are_validated(self) -> None:
        corpus = FakeCorpus(
            [
                IndexChunk(
                    "chunk-1",
                    "document:12",
                    "Candidate skills include Python and SQL.",
                    {
                        "source_kind": "document",
                        "document_id": 12,
                        "file_name": "resume.pdf",
                        "doc_type": "resume",
                        "status": "completed",
                        "start_offset": 0,
                        "end_offset": 40,
                    },
                    [1.0, 0.0],
                    0.98,
                )
            ]
        )
        tools = FakeTools(
            {
                "query_records": {
                    "table": "invoices",
                    "aggregate": {
                        "function": "sum",
                        "field": "total_amount",
                        "value": 25.0,
                        "matched_records": 1,
                    },
                    "source": {"kind": "sql", "table": "invoices", "matched_records": 1},
                }
            }
        )
        client = ScriptedClient(
            [
                tool_call(
                    "query_records",
                    '{"table":"invoices","aggregate":{"function":"sum","field":"total_amount"}}',
                ),
                final_message(["S1"]),
            ]
        )

        graph = build_assistant_graph(client, corpus, tools)
        result = graph.invoke({"question": "Which skills are listed?", "history": []})
        response = result["response"]

        self.assertIsInstance(response, AssistantResponse)
        self.assertTrue(response.answer.startswith("Python"))
        self.assertEqual(response.sources[0].id, "S1")
        self.assertEqual(response.sources[0].status, "completed")
        self.assertEqual(response.metrics["call-1"]["value"], 25.0)
        self.assertEqual(corpus.questions, ["Which skills are listed?"])
        self.assertEqual(tools.calls[0][0], "query_records")
        context_payload = json.loads(client.calls[1][-1]["content"].split("\n", 1)[1])
        self.assertEqual(context_payload["sources"][0]["id"], "S1")
        self.assertIn("Candidate skills include Python and SQL.", context_payload["sources"][0]["excerpt"])

    def test_empty_semantic_search_still_allows_sql_evidence(self) -> None:
        tools = FakeTools(
            {
                "query_records": {
                    "table": "invoices",
                    "rows": [
                        {
                            "id": 4,
                            "invoice_number": "INV-4",
                            "source": {"kind": "sql", "table": "invoices", "record_id": 4},
                        }
                    ],
                    "matched_records": 1,
                    "truncated": False,
                    "source": {"kind": "sql", "table": "invoices"},
                }
            }
        )
        client = ScriptedClient(
            [
                tool_call("query_records", '{"table":"invoices"}'),
                final_message(["S1"], "Invoice INV-4 is stored."),
            ]
        )
        graph = build_assistant_graph(client, FakeCorpus(), tools)

        response = graph.invoke({"question": "Find invoice four.", "history": []})["response"]

        self.assertIn("INV-4", response.answer)
        self.assertEqual(response.sources[0].kind, "sql")

    def test_malformed_tool_json_raises_typed_error(self) -> None:
        client = ScriptedClient([tool_call("query_records", "{")])
        graph = build_assistant_graph(client, FakeCorpus(), FakeTools())
        with self.assertRaises(AssistantGraphError):
            graph.invoke({"question": "Query invoices.", "history": []})

    def test_unknown_tool_name_raises_typed_error(self) -> None:
        client = ScriptedClient([tool_call("run_sql", '{"sql":"DELETE FROM invoices"}')])
        graph = build_assistant_graph(client, FakeCorpus(), FakeTools())
        with self.assertRaises(AssistantGraphError):
            graph.invoke({"question": "Query invoices.", "history": []})

    def test_more_than_four_tool_rounds_raises_iteration_error(self) -> None:
        client = ScriptedClient(
            [
                tool_call("search_documents", '{"query":"resume"}', f"call-{index}")
                for index in range(5)
            ]
        )
        tools = FakeTools({"search_documents": {"results": []}})
        graph = build_assistant_graph(client, FakeCorpus(), tools)
        with self.assertRaises(AssistantGraphIterationError):
            graph.invoke({"question": "Find a resume.", "history": []})

    def test_fabricated_citations_and_answers_without_evidence_abstain(self) -> None:
        corpus = FakeCorpus(
            [
                IndexChunk(
                    "chunk-1",
                    "document:1",
                    "Stored fact.",
                    {
                        "source_kind": "document",
                        "document_id": 1,
                        "file_name": "record.pdf",
                        "doc_type": "other",
                        "status": "completed",
                        "start_offset": 0,
                        "end_offset": 12,
                    },
                    [1.0, 0.0],
                )
            ]
        )
        fabricated = ScriptedClient([final_message(["S99"], "Fabricated.")])
        response = build_assistant_graph(fabricated, corpus, FakeTools()).invoke(
            {"question": "What is the secret?", "history": []}
        )["response"]
        self.assertIn("insufficient", response.answer.lower())
        self.assertEqual(response.sources, [])
        self.assertEqual(response.metrics, {})

        empty_corpus_response = build_assistant_graph(
            ScriptedClient([final_message([], "Unsupported.")]),
            FakeCorpus(),
            FakeTools(),
        ).invoke({"question": "Unknown question.", "history": []})["response"]
        self.assertIn("insufficient", empty_corpus_response.answer.lower())
        self.assertEqual(empty_corpus_response.sources, [])


if __name__ == "__main__":
    unittest.main()
