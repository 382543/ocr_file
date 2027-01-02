# Cross-Source AI Assistant Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a locally grounded, tool-calling LangGraph assistant to the existing React document workspace that answers from stored documents, SQL records, and Excel/CSV workbooks with verifiable source references.

**Architecture:** Add an `src/assistant/` subsystem that uses LM Studio's OpenAI-compatible chat and embeddings endpoints, a rebuildable SQLite vector cache under ignored `data/`, allowlisted ORM queries, full-sheet workbook iteration, and a bounded LangGraph tool loop. Wire it into `PipelineContext` and new assistant API routes; keep chat history in browser `localStorage` and render the chat inline without changing existing digitization or Excel-Q&A behavior.

**Tech Stack:** Python 3.11+, FastAPI, Pydantic, SQLAlchemy 2, stdlib `sqlite3`, existing `httpx`, LangGraph, openpyxl, React 19, Node's built-in test runner.

---

## File Map

| File | Responsibility |
| --- | --- |
| `src/config.py` | Dedicated LM Studio model/endpoint settings and assistant index path. |
| `src/assistant/__init__.py` | Public assistant package exports. |
| `src/assistant/client.py` | OpenAI-compatible LM Studio chat, embeddings, and model-status requests over `httpx`. |
| `src/assistant/schemas.py` | Validated chat, tool, source, and status models. |
| `src/assistant/index.py` | Rebuildable SQLite chunk/embedding store and cosine retrieval. |
| `src/assistant/corpus.py` | Build/version document and workbook chunks; reconcile and refresh the local index. |
| `src/assistant/tools.py` | Semantic search, allowlisted read-only SQL tools, and deterministic workbook analysis. |
| `src/assistant/graph.py` | LangGraph state, tool-call loop, bounded routing, and citation validation. |
| `src/assistant/service.py` | Public `ask` and `status` operations used by FastAPI. |
| `src/excel_ai/store.py` | Add a streaming iterator that preserves workbook sheet and original row numbers; retain existing capped loader behavior. |
| `src/runtime.py` | Construct and expose the assistant service through `PipelineContext`. |
| `src/api/app.py` | Add `/assistant/chat` and `/assistant/status`; reuse current workbook upload/list routes. |
| `tests/test_assistant_client.py` | Mocked LM Studio HTTP protocol and failure cases. |
| `tests/test_assistant_excel.py` | Workbook/CSV full traversal and original row-number tests. |
| `tests/test_assistant_index.py` | Local index persistence, ranking, version replacement, and pruning tests. |
| `tests/test_assistant_corpus.py` | Document/workbook source extraction and index reconciliation tests. |
| `tests/test_assistant_tools.py` | Read-only query allowlists, exact aggregation, workbook analysis, and citation metadata tests. |
| `tests/test_assistant_graph.py` | Tool routing, iteration limit, citation validation, and abstention tests. |
| `tests/test_assistant_api.py` | FastAPI request/status/error/response integration tests. |
| `frontend/src/api.js` | Assistant chat/status and workbook upload/list API helpers. |
| `frontend/src/chatHistory.js` | Validated browser transcript read/write/clear helpers. |
| `frontend/src/AssistantPanel.jsx` | Inline chat, workbook upload, source cards, and transcript controls. |
| `frontend/src/AssistantPanel.css` | Responsive styles for the assistant panel and evidence cards. |
| `frontend/src/api.test.js` | Assistant API and browser-history helper tests. |
| `frontend/src/App.jsx` | Place the assistant panel in the existing document workspace. |
| `frontend/src/App.css` | Only shared spacing/layout adjustments needed for the inline panel. |
| `.env.example` | Document the dedicated local LM Studio settings. |
| `README.md` | Document setup, supported assistant sources, citations, and shared-data behavior. |

Run implementation in a dedicated worktree before editing application code. The current main worktree was clean when this plan was prepared.

## Task 1: Add LM Studio configuration and client

**Files:**
- Modify: `src/config.py`
- Create: `src/assistant/__init__.py`
- Create: `src/assistant/client.py`
- Create: `tests/test_assistant_client.py`
- Modify: `.env.example`

- [ ] **Step 1: Write failing client protocol tests**

Create tests using `httpx.MockTransport` that assert:
1. `embed(["resume text"])` posts to `/v1/embeddings` with the configured embedding model and returns vectors ordered by response `index`.
2. `complete(messages, tools)` posts to `/v1/chat/completions` with the configured chat model and declared tools, then returns the assistant message including `tool_calls`.
3. Missing model IDs, non-2xx responses, malformed JSON, or missing vectors raise explicit assistant client exceptions.

```python
def test_embedding_request_uses_configured_model():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})

    client = LMStudioClient(
        "http://localhost:1234/v1",
        "chat-model",
        "embed-model",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.embed(["resume text"]) == [[0.1, 0.2]]
    assert requests[0].url.path == "/v1/embeddings"
    assert json.loads(requests[0].content)["model"] == "embed-model"
```

- [ ] **Step 2: Run the client tests and confirm they fail**

Run: `python -m unittest tests.test_assistant_client -v`
Expected: FAIL because `src.assistant.client` does not exist.

- [ ] **Step 3: Add settings and the HTTP client**

Add these settings to `Settings`:

```python
lm_studio_base_url: str = "http://127.0.0.1:1234/v1"
lm_studio_chat_model: str = ""
lm_studio_embedding_model: str = ""
assistant_index_path: Path = Path("data/assistant_index.sqlite3")
```

Implement `LMStudioClient(base_url, chat_model, embedding_model, http_client=None)` with `embed(texts)`, `complete(messages, tools)`, and `status()`. Normalize the base URL once, post to `/embeddings` and `/chat/completions`, check HTTP status and response shape, and raise typed errors containing setup guidance but not submitted document contents. `status()` calls `/models` and checks that both configured model IDs are present. Reuse `httpx`; do not require the optional OpenAI SDK.

- [ ] **Step 4: Run targeted tests**

Run: `python -m unittest tests.test_assistant_client -v`
Expected: all endpoint, response-order, configuration, and failure tests PASS without a live LM Studio process.

- [ ] **Step 5: Document the new settings and commit**

Add the three `LM_STUDIO_*` values to `.env.example`, including the default base URL and blank model IDs. Commit the settings, client, and tests:

```powershell
git add src/config.py src/assistant/__init__.py src/assistant/client.py tests/test_assistant_client.py .env.example
git commit -m "feat: add local LM Studio assistant client" -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

## Task 2: Stream every workbook row with source locations

**Files:**
- Modify: `src/excel_ai/store.py`
- Create: `tests/test_assistant_excel.py`

- [ ] **Step 1: Write failing iterator tests**

Build one `.xlsx` with a named sheet and 501 data rows, plus one CSV. Assert iteration returns every non-empty row, original worksheet row numbers (header is row 1), the real sheet name, and CSV row numbers starting at 2. Assert blank rows are omitted without renumbering later rows.

```python
rows = list(store.iter_sheet_rows(store.resolve_file("large.xlsx")))
assert len(rows) == 501
assert rows[0] == ("Data", 2, {"Month": "M0", "Usage": 0})
assert rows[-1][1] == 502
```

- [ ] **Step 2: Run the workbook tests and confirm they fail**

Run: `python -m unittest tests.test_assistant_excel -v`
Expected: FAIL because `ExcelStore.iter_sheet_rows` does not exist.

- [ ] **Step 3: Implement a streaming iterator**

Add `iter_sheet_rows(stored) -> Iterator[tuple[str, int, dict[str, Any]]]`. For `.csv`, use `csv.DictReader` and enumerate physical rows starting at 2. For Excel, open read-only/data-only, use the first row as headers, enumerate source row coordinates starting at 2, skip empty rows, yield each row, and close the workbook in `finally`. Leave `load_sheets(max_rows_per_sheet=500)` unchanged for existing Excel Q&A callers.

- [ ] **Step 4: Run Excel and existing Excel-Q&A tests**

Run: `python -m unittest tests.test_assistant_excel tests.test_excel_ai -v`
Expected: new full-traversal tests and existing Excel behavior PASS.

- [ ] **Step 5: Commit the iterator**

```powershell
git add src/excel_ai/store.py tests/test_assistant_excel.py
git commit -m "feat: stream complete workbook rows for assistant" -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

## Task 3: Create the rebuildable local semantic index

**Files:**
- Create: `src/assistant/index.py`
- Create: `tests/test_assistant_index.py`

- [ ] **Step 1: Write failing index persistence and ranking tests**

Use a temporary `.sqlite3` path and fixed vectors. Verify that a reopened index returns the nearest chunk, `replace_source` replaces all old chunks for a source in one operation, model IDs are isolated, and `prune_sources` removes chunks for deleted source keys.

```python
index.replace_source("document:4", "v1", "embed-a", [
    IndexChunk("c1", "document:4", "resume skills", {"document_id": 4}, [1.0, 0.0])
])
assert index.search([0.9, 0.1], model="embed-a", limit=1)[0].chunk_id == "c1"
```

- [ ] **Step 2: Run the index tests and confirm they fail**

Run: `python -m unittest tests.test_assistant_index -v`
Expected: FAIL because the index module and `IndexChunk` do not exist.

- [ ] **Step 3: Implement the SQLite cache**

Implement `IndexChunk(chunk_id, source_key, content, metadata, embedding)`, `LocalVectorIndex(path)`, `replace_source(source_key, source_version, model, chunks)`, `search(query_vector, model, limit)`, `prune_sources(active_source_keys)`, and `source_versions(model)`. Create the parent directory and SQLite schema only on the first index operation, not when the API starts. Store source key/version, embedding model, chunk ID, content, JSON metadata, and JSON vector. Replace each source transactionally. Rank matching-model vectors with cosine similarity in Python and return only the requested top results; reject empty/mismatched vectors rather than silently treating them as matches.

- [ ] **Step 4: Run index tests**

Run: `python -m unittest tests.test_assistant_index -v`
Expected: persistence, ranking, model isolation, atomic source replacement, and pruning PASS.

- [ ] **Step 5: Commit the local index**

```powershell
git add src/assistant/index.py tests/test_assistant_index.py
git commit -m "feat: add local semantic index cache" -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

## Task 4: Build and reconcile the source corpus

**Files:**
- Create: `src/assistant/corpus.py`
- Create: `tests/test_assistant_corpus.py`
- Modify: `src/assistant/index.py` only if the corpus tests expose a missing index interface

- [ ] **Step 1: Write failing document/workbook corpus tests**

Create a temporary pipeline database and workbook store. Insert document rows with `ocr_text`, `extracted_json`, `status`, `file_hash`, and timestamps. Assert corpus chunks retain document ID, filename, status, and text offsets; workbook chunks retain workbook ID, sheet, and original row number. Include a `needs_review` document and assert its status remains marked in every indexed chunk.

- [ ] **Step 2: Write failing refresh and deletion tests**

Use a deterministic fake embedding client. Assert the first refresh embeds source chunks, a second unchanged refresh reuses the index, changing a document version replaces its chunks, and removing a workbook/document prunes its old chunks. Assert an embedding failure leaves the previous source version intact.

- [ ] **Step 3: Run corpus tests and confirm they fail**

Run: `python -m unittest tests.test_assistant_corpus -v`
Expected: FAIL because the corpus builder and refresh operation do not exist.

- [ ] **Step 4: Implement versioned source synchronization**

Implement `AssistantCorpus(repository, excel_store, index, embedding_client)` with `refresh()` and `search(question, limit=8)`. Read `DocumentRecord` rows through the repository's existing SQLAlchemy session factory, not through model-generated SQL. Chunk document OCR text with stable offsets and include extracted fields with review status. Traverse workbooks using `iter_sheet_rows`; hash file bytes for workbook versions and include the embedding model ID in cache keys. Batch embeddings, replace only after all embeddings for a source succeed, prune source keys no longer present, and return evidence metadata with similarity scores.

- [ ] **Step 5: Run corpus, index, and workbook tests**

Run: `python -m unittest tests.test_assistant_corpus tests.test_assistant_index tests.test_assistant_excel -v`
Expected: all source-version, reprocessing, pruning, and row-location cases PASS.

- [ ] **Step 6: Commit corpus retrieval**

```powershell
git add src/assistant/corpus.py tests/test_assistant_corpus.py
git commit -m "feat: index stored documents and workbooks" -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

## Task 5: Add allowlisted SQL and deterministic workbook tools

**Files:**
- Create: `src/assistant/tools.py`
- Create: `tests/test_assistant_tools.py`

- [ ] **Step 1: Write failing SQL read-only tests**

Seed a temporary database with more than 100 invoice rows. Verify an allowlisted `SUM`/`COUNT` query covers every matching row, row-level queries report their cap/truncation, invalid tables/columns/operators are rejected, and the row count remains unchanged after rejected calls. Do not test SQL by matching implementation strings; test allowed and rejected operations through the public tool interface.

- [ ] **Step 2: Write failing workbook analysis tests**

Create a workbook with more than 500 numeric rows. Verify `sum`, `average`, `min`, `max`, and grouped comparisons use the entire sheet and return a workbook/sheet plus original row numbers or the exact analyzed row range as the source locator. Verify a missing workbook, sheet, or column raises a user-actionable error.

- [ ] **Step 3: Run tool tests and confirm they fail**

Run: `python -m unittest tests.test_assistant_tools -v`
Expected: FAIL because the assistant tool service does not exist.

- [ ] **Step 4: Implement the fixed tool interface**

Implement `AssistantTools` with `search_documents(query, limit)`, `query_records(table, filters, aggregate, limit)`, `analyze_workbook(file_id, sheet_name, operation, column, group_by)`, and `execute(name, arguments)`. Map table names, fields, filter operators, and aggregate functions through explicit Python allowlists. Construct ORM `select()` expressions and SQLAlchemy `func` aggregates; never accept a SQL string or execute model-authored SQL. Use the full matching SQL set for aggregates, cap raw rows at 100 and report truncation, and use `ExcelStore.iter_sheet_rows` for complete workbook calculations.

- [ ] **Step 5: Run tool tests and verify no writes**

Run: `python -m unittest tests.test_assistant_tools -v`
Expected: complete aggregate totals, full-sheet metrics, correct source locators, and invalid-operation rejection PASS; seeded SQL rows remain unchanged.

- [ ] **Step 6: Commit the tools**

```powershell
git add src/assistant/tools.py tests/test_assistant_tools.py
git commit -m "feat: add safe assistant data tools" -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

## Task 6: Orchestrate grounded answers with LangGraph

**Files:**
- Create: `src/assistant/graph.py`
- Create: `tests/test_assistant_graph.py`
- Modify: `src/assistant/schemas.py`

- [ ] **Step 1: Define graph types and write failing routing tests**

Define `AssistantMessage(role, content)`, `AssistantSource(id, kind, label, locator, excerpt, status)`, and `AssistantResponse(answer, recommendations, metrics, sources, provider)` models. Test a fake client that returns a document-search tool call, then a final answer with source ID `S1`; assert the graph returns only validated sources and tool-derived metrics.

```python
result = graph.invoke({"question": "Which skills are listed?", "history": []})
assert result["response"].sources[0].id == "S1"
assert result["response"].answer.startswith("Python")
```

- [ ] **Step 2: Write failing safety and abstention tests**

Test malformed tool JSON, unknown tool names, more than four tool-call rounds, fabricated source IDs, and no evidence after all permitted tool calls. Invalid upstream tool responses must raise typed errors; invalid/fabricated citations and a final response without evidence must produce an explicit insufficient-evidence response without unverified metrics. An empty initial semantic search must still let the model call the SQL/workbook tools before the graph decides that evidence is insufficient.

- [ ] **Step 3: Run graph tests and confirm they fail**

Run: `python -m unittest tests.test_assistant_graph -v`
Expected: FAIL because the graph and response types do not exist.

- [ ] **Step 4: Implement the bounded LangGraph**

Build `build_assistant_graph(client, corpus, tools)` with typed state fields `question`, `history`, `evidence`, `tool_rounds`, `tool_messages`, and `response`. Always run semantic retrieval before the first model call. Route only declared JSON-schema tools through `AssistantTools.execute`; validate tool arguments and response shapes; stop after four tool-call rounds with a typed explicit error if the model continues requesting tools. Require final JSON with `answer`, `recommendations`, and `source_ids`. Verify every source ID exists in this turn's evidence; take numeric metrics only from deterministic tool results. Allow exact SQL/workbook tools to run even when initial semantic retrieval is empty; after tool execution, if no evidence remains or citation validation fails, return the fixed insufficient-evidence response.

- [ ] **Step 5: Run graph, tool, and corpus tests**

Run: `python -m unittest tests.test_assistant_graph tests.test_assistant_tools tests.test_assistant_corpus -v`
Expected: routing, tool bounds, source validation, and evidence-abstention tests PASS.

- [ ] **Step 6: Commit the LangGraph assistant**

```powershell
git add src/assistant/graph.py src/assistant/schemas.py tests/test_assistant_graph.py
git commit -m "feat: add grounded LangGraph assistant" -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

## Task 7: Wire assistant service and FastAPI endpoints

**Files:**
- Create: `src/assistant/service.py`
- Modify: `src/runtime.py`
- Modify: `src/api/app.py`
- Create: `tests/test_assistant_api.py`

- [ ] **Step 1: Write failing API and status tests**

Using the existing `build_pipeline(Settings(...))` and `TestClient` pattern, inject a fake LM Studio transport through a new optional `assistant_client` argument on `build_pipeline`; set `assistant_index_path` to the test temp directory. Assert `POST /assistant/chat` validates the question/history, truncates history to the latest 12 messages, returns citations/metrics, and maps an unavailable model to HTTP 503. Assert `GET /assistant/status` reports missing/unreachable models without crashing app startup. Assert the existing `/excel-ai/ask` and `/excel-ai/upload` routes still behave as before.

- [ ] **Step 2: Run API tests and confirm they fail**

Run: `python -m unittest tests.test_assistant_api -v`
Expected: FAIL because assistant service wiring and routes do not exist.

- [ ] **Step 3: Implement service and runtime wiring**

Add `AssistantService.ask(question, history)`, `AssistantService.status()`, and `AssistantService.close()`. Construct `LMStudioClient`, `LocalVectorIndex(settings.assistant_index_path)`, `AssistantCorpus`, `AssistantTools`, and the compiled graph in `build_pipeline`; expose the service on `PipelineContext`. Add optional `assistant_client=None` injection for tests while production constructs the configured client. `PipelineContext.close()` closes the assistant HTTP client and disposes the SQLAlchemy engine. Missing model IDs must not prevent unrelated existing API routes from starting; status reports `ready: false`, while chat raises an explicit configuration error.

- [ ] **Step 4: Implement the two assistant routes**

Add `POST /assistant/chat` and `GET /assistant/status` in `create_app`. Use the typed assistant request/response schemas. Map missing LM Studio configuration/connectivity to 503 and malformed upstream responses/tool calls to 502. Preserve existing `/excel-ai/*` and document route behavior; the UI can reuse the existing `/excel-ai/files` and `/excel-ai/upload` routes.

- [ ] **Step 5: Run API and legacy integration tests**

Run: `python -m unittest tests.test_assistant_api tests.test_api tests.test_excel_ai -v`
Expected: new chat/status contracts PASS and existing API/Excel tests remain green.

- [ ] **Step 6: Commit API integration**

```powershell
git add src/assistant/service.py src/runtime.py src/api/app.py tests/test_assistant_api.py
git commit -m "feat: expose assistant chat API" -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

## Task 8: Add frontend API helpers and browser-local history

**Files:**
- Modify: `frontend/src/api.js`
- Create: `frontend/src/chatHistory.js`
- Modify: `frontend/src/api.test.js`

- [ ] **Step 1: Write failing API and history tests**

Mock `fetch` to assert assistant chat posts JSON to `/api/assistant/chat`, status reads `/api/assistant/status`, workbook listing calls `/api/excel-ai/files`, and upload sends multipart data to `/api/excel-ai/upload`. Test `readChatHistory`, `writeChatHistory`, and `clearChatHistory` with an injected Storage-like object; malformed JSON and storage exceptions must be surfaced rather than silently erased.

- [ ] **Step 2: Run frontend tests and confirm they fail**

Run from `frontend`: `npm test`
Expected: FAIL because the assistant API helpers and history functions are not defined.

- [ ] **Step 3: Implement the API and history helpers**

Add `askAssistant(question, history)`, `getAssistantStatus()`, `listAssistantWorkbooks()`, and `uploadAssistantWorkbook(file)` using the existing `request()` helper. Add browser history functions using the key `ocr-assistant-chat-v1`; accept only arrays of `{role: "user" | "assistant", content: string}`, preserve full local history, and export a helper to select the latest 12 messages for API requests.

- [ ] **Step 4: Run frontend unit tests**

Run from `frontend`: `npm test`
Expected: all original API tests plus new assistant API/history cases PASS.

- [ ] **Step 5: Commit the frontend API layer**

```powershell
git add frontend/src/api.js frontend/src/chatHistory.js frontend/src/api.test.js
git commit -m "feat: add assistant frontend API helpers" -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

## Task 9: Add the inline React assistant panel

**Files:**
- Create: `frontend/src/AssistantPanel.jsx`
- Create: `frontend/src/AssistantPanel.css`
- Modify: `frontend/src/App.jsx`
- Modify: `frontend/src/App.css`

- [ ] **Step 1: Add the panel with loading and error states**

Create `AssistantPanel` with a labeled question form, submit button, polite live message region, and visible request errors. Submit the current question with only the latest 12 prior messages using `askAssistant`; append the returned assistant answer only on success.

- [ ] **Step 2: Add workbook controls and evidence rendering**

Load the existing workbook list on mount. Add `.xlsx,.xlsm,.csv` upload through `uploadAssistantWorkbook`, refresh the list after success, and show the stored filename. Render source cards using plain text for citation ID, label, locator, excerpt, and review status; label recommendations separately and never inject model text as HTML.

- [ ] **Step 3: Add browser-local persistence and reset**

Load the transcript from `localStorage` after mount, persist after each successful state change, and display any storage failure. Add a clear-chat button that removes the local transcript and resets the conversation. Do not send the full transcript: call `askAssistant` with `latestHistory(messages, 12)`.

- [ ] **Step 4: Mount the panel and style it**

Render `<AssistantPanel />` in `App.jsx` between the upload controls and recent-document history. Add responsive chat message, composer, citation-card, workbook upload, and error styles in `AssistantPanel.css`; keep shared `App.css` changes minimal.

- [ ] **Step 5: Run frontend verification**

Run from `frontend`: `npm test`, `npm run lint`, and `npm run build`.
Expected: tests pass, Oxlint reports no new issues, and Vite produces the production bundle.

- [ ] **Step 6: Commit the inline assistant UI**

```powershell
git add frontend/src/AssistantPanel.jsx frontend/src/AssistantPanel.css frontend/src/App.jsx frontend/src/App.css
git commit -m "feat: add inline grounded assistant UI" -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

## Task 10: Document operation and run regression checks

**Files:**
- Modify: `README.md`
- Verify: `.env.example`, `src/assistant/`, `tests/`, and `frontend/src/`

- [ ] **Step 1: Document LM Studio setup and boundaries**

Add setup steps to start the LM Studio local server, load a tool-capable chat model and embedding model, set the three `LM_STUDIO_*` variables, and verify `/assistant/status`. Explain indexed sources, full-row workbook calculations, citation locators, insufficient-evidence behavior, browser-local chat history, and that stored data remains shared across users.

- [ ] **Step 2: Run all backend tests**

Run from the repository root: `python -m unittest discover -s tests -v`
Expected: the full existing and new backend suite passes. Do not require a running LM Studio instance; client/graph/API tests use deterministic fakes.

- [ ] **Step 3: Run all frontend checks**

Run from `frontend`: `npm test`, `npm run lint`, and `npm run build`.
Expected: all tests pass, lint succeeds, and the production bundle builds.

- [ ] **Step 4: Review the final diff and commit docs**

Run `git diff --check` and inspect `git status --short`. Confirm no generated index/database, upload, or `.env` file is tracked. Commit the README update:

```powershell
git add README.md
git commit -m "docs: explain local cross-source assistant" -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

## Completion Criteria

- LM Studio chat and embeddings are local-only, and unavailable/misconfigured models yield explicit status/errors.
- Answers retrieve from stored document text, all workbook rows, and allowlisted SQL records/aggregates.
- SQL tools cannot accept arbitrary SQL or write business records.
- Every returned citation resolves to evidence from the current turn; unsupported questions receive an explicit abstention.
- Resume/bill recommendations and numerical comparisons distinguish source-backed facts from recommendations/calculations.
- The React workspace provides inline chat, workbook upload, visible citations/errors, and browser-local transcript persistence/clear.
- Existing document digitization, Excel Q&A, and unrelated tests continue to pass.
