# Cross-Source AI Assistant Design

**Status:** Design approved in conversation; awaiting written-spec review

## Context

The application already stores uploaded-document OCR text and extracted fields in
`documents`, with structured records in `invoices`, `invoice_line_items`,
`receipts`, `identity_documents`, and `extracted_records`. It has a separate
`ExcelStore` and `ExcelFeedbackAgent`, and its existing LangGraph handles
document digitization. The React workspace currently supports document upload,
history, and export, but has no chatbot. The Excel Q&A API accepts history in
each request but does not persist it.

The current database has no user or ownership model. The application is treated
as a shared-data instance: assistant users may search the same stored records,
documents, and workbooks that existing endpoints expose. Chat transcripts are
not shared or stored on the server.

## Goals

- Add an inline React chat that answers questions using all stored documents,
  SQL records, and workbooks by default.
- Use local LM Studio chat completions, tool calling, and embeddings through its
  OpenAI-compatible API.
- Use LangGraph to coordinate retrieval, validated tools, calculations, and
  evidence-grounded responses.
- Return source references for factual claims and say when stored evidence is
  insufficient.
- Support summaries, comparisons, deterministic calculations, and
  recommendations grounded in retrieved information.
- Preserve existing document digitization and Excel Q&A behavior.

## Non-goals

- User accounts, authentication, per-user data ownership, or private source
  collections.
- Server-side conversation persistence.
- Arbitrary model-generated SQL execution.
- Reworking document OCR or adding page-level OCR persistence solely to produce
  page citations.
- Replacing the existing Excel feedback agent or digitization graph.

## Architecture

Add a bounded assistant subsystem under `src/assistant/` and wire it into
`PipelineContext` and FastAPI. Keep existing `/excel-ai/*` and document routes
unchanged. Reuse `DigitizationRepository` and `ExcelStore`; do not modify the
document ingestion graph.

The assistant subsystem contains:

1. **LM Studio client** — sends chat/tool requests and embedding requests to the
   configured local OpenAI-compatible API.
2. **Index and retriever** — maintains a rebuildable semantic index of document
   passages and workbook rows.
3. **Read-only tools** — searches stored documents, retrieves allowlisted
   structured SQL records, and analyzes workbook data.
4. **LangGraph workflow** — executes a bounded tool-calling loop, validates
   evidence references, and assembles the answer.
5. **Assistant API and React panel** — transports a question, bounded history,
   answer, metrics, and source references.

The LangGraph can call only declared tools with schema-validated arguments.
Structured SQL retrieval uses parameterized SQLAlchemy ORM `SELECT` statements
over explicitly allowlisted models, fields, filters, and aggregate operations
(`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`). There is no general SQL execution tool,
and assistant retrieval does not write to business tables. Aggregate results
cover the full matching record set, not a truncated sample. Row-level results
are bounded, with truncation reported rather than hidden. Workbook summaries
and numeric comparisons are computed deterministically over the full relevant
worksheet rather than guessed by the language model.

## Sources, indexing, and retrieval

Use a separate, rebuildable local index at `data/assistant_index.sqlite3`.
It is derived cache data, not an authoritative record store or a modification
to the configured business database. The index stores chunks, embeddings,
source metadata, and source/model versions. Reconcile it lazily against current
source identities so reprocessed documents, changed workbooks, and deleted
documents do not leave stale evidence. A changed embedding model invalidates
the corresponding cached embeddings.

Index:

- Non-empty `documents.ocr_text` and relevant `extracted_json` fields,
  retaining document ID, filename, status, and text offsets. Preserve
  `needs_review` status; never present pending extracted fields as approved
  records.
- Every non-empty row in each workbook available through `ExcelStore`,
  retaining workbook identity/name, sheet, and original row number. Add an
  iterator for complete workbook traversal rather than using the existing
  500-row Q&A sample limit.
- The default digitized workbook and any uploaded `.xlsx`, `.xlsm`, or `.csv`
  workbook in the existing Excel store.

For each question, embed the query with LM Studio and retrieve a bounded set of
relevant chunks. The graph can also call structured-record and workbook
calculation tools when the question requires exact values, filtering, totals,
or comparisons. Keep retrieved context bounded before sending it to the chat
model.

Add an Excel/CSV upload control to the assistant panel and reuse the existing
`/excel-ai/upload` API and `ExcelStore`. The existing document-upload flow
continues to digitize documents as it does today.

## Evidence and answer contract

Each retrieved item has an opaque per-turn source ID. The response includes
source references that map to:

- A document filename and document ID, with the retrieved text excerpt.
- A SQL table and record ID for row-level results, with relevant returned
  fields; aggregate citations identify the table, applied filters, and number
  of contributing records.
- A workbook filename, sheet, and original row number.

The current document schema stores flattened OCR text rather than page spans;
document citations therefore do not claim a page number. Do not fabricate page
locations.

The model must distinguish facts supported by retrieved evidence from
recommendations inferred from those facts. Numerical comparisons and totals
come from deterministic tools. The API validates cited source IDs against the
current turn's retrieved results; if evidence is missing or references cannot
be validated, return an explicit insufficient-evidence answer rather than
presenting unsupported claims. This validation reduces unsupported output but
does not claim to prove every natural-language statement is entailed by its
citation.

## LM Studio configuration

Use dedicated settings, independent of the existing OCR/extraction
`LLM_PROVIDER` configuration:

```dotenv
LM_STUDIO_BASE_URL=http://127.0.0.1:1234/v1
LM_STUDIO_CHAT_MODEL=
LM_STUDIO_EMBEDDING_MODEL=
```

The chat and embedding model IDs must identify models served by the local
LM Studio instance. The chat model must support OpenAI-compatible tool calls;
the embedding model must support `/v1/embeddings`. Use the existing `httpx`
dependency to call `/v1/chat/completions` and `/v1/embeddings`. Do not silently
fall back to a cloud provider or heuristic model.

Expose `GET /assistant/status` to report model configuration/connectivity and
index readiness. A missing or unreachable model, unsupported tool-call
response, or embedding failure is an explicit service error with actionable
setup guidance; it is never presented as a successful grounded answer.

## API and frontend behavior

Add `POST /assistant/chat` with a non-empty question and an optional bounded
list of user/assistant history messages. The server considers only the latest
12 messages, validates roles/content, and does not persist the history. The
LangGraph allows at most four tool-call rounds per answer. Return the answer,
recommendations, deterministic metrics when applicable, provider status, and
source references.

Add an inline assistant panel to the existing React workspace, positioned with
the upload/history tools. It includes:

- A question composer and pending/error states.
- A separate Excel/CSV upload control.
- An answer view with source cards/snippets and clearly labeled
  recommendations.
- A reset/clear-chat action.

Persist the current conversation in that browser's `localStorage`, surviving
page reloads. Send only the latest 12 messages with each request; the full
transcript stays in the browser and is not stored server-side. Existing
document uploads and stored records remain globally shared, matching the
current application behavior.

## Validation and tests

Backend tests should cover:

- Document/workbook indexing, source-version refresh, deletion cleanup, and
  citations with correct document IDs, workbook sheet names, and row numbers.
- Complete workbook traversal and deterministic totals/comparisons beyond the
  existing 500-row sample limit.
- ORM tool allowlists and parameter validation; ensure no tool accepts or
  executes model-authored SQL or performs writes.
- LangGraph tool routing, bounded tool-call iterations, citation validation,
  and insufficient-evidence behavior.
- LM Studio unavailable/misconfigured responses and malformed tool-call
  handling.
- API request/response validation and reuse of existing services.

Frontend tests should cover local transcript persistence/clearing, chat
submission and errors, workbook upload, and rendering source references.
Run the existing backend test suite and the frontend tests/build/linter
covering the changed code.

Update `.env.example` and the README with LM Studio model setup, the local
endpoint, supported workbook uploads, citation behavior, and the shared-data
model.
