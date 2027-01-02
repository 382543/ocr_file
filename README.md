# Agentic Document Digitization Pipeline

An end-to-end Python pipeline that classifies documents, runs OCR + Vision LM extraction, validates extracted data with an agentic self-correction loop, routes low-confidence items for human review, and performs idempotent database upserts via SQLAlchemy.

## Architecture

The compiled LangGraph `StateGraph` orchestrates each document run from
preprocessing through OCR, classification, extraction and validation (including
bounded retries), then persistence and export. It coordinates the existing
implementations rather than replacing them: configured OCR engines and LLM
providers perform recognition and extraction, the existing validator applies
schema and cross-field rules, and the existing SQLAlchemy repository and
exporters handle persistence and output. No database schema change or
LangGraph checkpoint/chat-history persistence is introduced.

```text
Document (Image / PDF / Office / Text / Web / E-book)
   |
   v
LangGraph StateGraph
   |
   v
[Preprocess] -> EXIF orientation, denoising, upscaling, PDF page rendering,
                embedded-text extraction, SHA-256 hash
   |
   v
[OCR] -> Existing OCR engines / configured Vision LM fallback
   |
   v
[Classify] -> YAML workflow; unmatched documents use general_document
   |          when configured, otherwise route to review
   v
[Extract + Validate] -> Existing LLM provider + schema/cross-field validator
   |                         ^
   | validation errors and   | bounded retries with error feedback
   | retries remaining ------+
   | valid or retries exhausted
   v
[Persist + Export] -> Existing SQLAlchemy repository (SQLite, MySQL or PostgreSQL)
                      and Excel, per-document JSON, and per-category CSV exporters
```

## Quickstart

1. **Copy environment template**:
   ```bash
   cp .env.example .env
   ```
   Configure your Vision LM provider (`GEMINI_API_KEY`, `OPENAI_API_KEY`, or local `OLLAMA_BASE_URL` / `OLLAMA_MODEL`), and optionally install a dedicated OCR engine (`rapidocr-onnxruntime`, `paddleocr`, or `pytesseract` + Tesseract binary). Without any external API keys, the pipeline falls back to `HeuristicFallbackLLM` for offline dry runs.

2. **List available workflows**:
   ```bash
   python -m src.cli workflows list
   ```

3. **Create a new workflow dynamically**:
   ```bash
   python -m src.cli workflows create --name purchase_order --description "Buyer purchase orders"
   ```

4. **Digitize a file or folder**:
   ```bash
   python -m src.cli digitize ./path/to/document.png
   ```

5. **Inspect database records**:
   ```bash
   python -m src.cli db list --type invoice
   ```

6. **Export / sync all records to Excel (`.xlsx`)**:
   ```bash
   python -m src.cli export
   ```

7. **Store & Ask Questions About Any Excel File (Second AI: Excel Feedback AI)**:
   ```powershell
   # Store any custom .xlsx or .csv file (optional; digitized_documents.xlsx is loaded automatically)
   python -m src.cli store-excel path\to\your.xlsx

   # Ask any question (career path, bill feedback, spending breakdown, summaries)
   python -m src.cli ask "Give career path feedback based on the resume in my Excel file"
   python -m src.cli ask "Analyze my rent bills and give spending feedback"

   # Start an interactive chat session in the terminal
   python -m src.cli chat
   ```

8. **Start the FastAPI server + Web Chat UI**:
   ```bash
   python -m src.cli serve
   ```
   - Web UI for uploading documents/Excel files & chatting with Excel AI: `http://127.0.0.1:8000/excel-ai`
   - Interactive API docs: `http://127.0.0.1:8000/docs`

## Document formats and Windows setup

| Upload formats | How the pipeline reads them |
| --- | --- |
| PNG, JPG/JPEG, WEBP, BMP, TIF/TIFF, PDF | Embedded PDF text and OCR on page images |
| DOCX, XLSX, XLSM, CSV, TSV, TXT, MD, JSON, LOG | Direct text or cell extraction |
| HTML/HTM, XML, EPUB | Direct text extraction from markup or book chapters |
| DOC, PPT, PPTX, ODT, RTF | LibreOffice converts to PDF for text extraction and OCR |
| XLS, ODS | LibreOffice converts to XLSX for cell extraction |
| MOBI | Calibre converts to EPUB when available. A built-in reader handles common unprotected books. |

Install LibreOffice only for the Office formats that require conversion.
Each conversion uses its own temporary LibreOffice profile.
Without Calibre, the built-in MOBI reader accepts up to 16 MiB of uncompressed
or PalmDOC-compressed text in classic MOBI books through version 6, encoded as
UTF-8 or Windows-1252. For other variants, install Calibre or upload an
unprotected EPUB. The backend checks `PATH` and the standard
Windows installation folders under Program Files for both applications.
For a custom location, add the executable's folder to the backend user's
`PATH`. Open a new PowerShell window to check which commands are on `PATH`.

```powershell
Get-Command soffice
Get-Command ebook-convert
```

Conversion runs locally. The pipeline removes temporary input and output files
after each conversion, including on failure. Extraction still uses the configured
LLM provider. A cloud provider can receive document text or page images.

To use RapidOCR on Windows, run both commands from the project root so the
server uses the same Python 3.12 installation as the OCR engine.

```powershell
py -3.12 -m pip install -e ".[rapidocr]"
py -3.12 -m src.cli serve
```

If OCR finds no readable text and the model cannot inspect page images, the
document goes to `needs_review`. After fixing OCR and restarting the server,
upload the same file again to update its history entry.

## Database Setup

SQLite is the default. To use MySQL, first create the database, copy
`.env.example` to the ignored local `.env`, then set `DATABASE_URL` to a
`mysql+pymysql://user:password@host:3306/database_name` URL. Keep the actual
credentials only in `.env` or the process environment; do not commit them.
Percent-encode special characters in URL credentials. On startup the application
creates its tables in the selected database. PostgreSQL URLs using
`postgresql+psycopg://` remain supported.

## React Frontend

The React JavaScript frontend provides document upload, stored-document history
and details, and Excel export through the existing FastAPI APIs. Successful
uploads are persisted by the backend automatically. Click a file name or its
SQL table/record reference in the history to view the saved extraction, status,
and database reference; this reads the saved result and does not reprocess the
file. Documents marked `needs_review` do not overwrite domain records until
approved. Select **Delete** beside **View** in **Recent documents** and confirm
the filename to remove one document, its linked SQL rows and its entries in
the generated Excel, CSV and JSON exports. The original file, backups and
previous downloads remain on disk. Close any open export files before deleting.
The frontend does not execute SQL or write to the database directly.
The embedded `/excel-ai` page remains available separately; its Q&A currently
reads workbook data rather than querying SQLAlchemy records.

### Cross-source assistant (LM Studio)

The document workspace also includes a grounded assistant that can retrieve
stored OCR text and extracted fields, query allowlisted structured records with
read-only ORM queries, and search or calculate over uploaded Excel/CSV files.
Workbook calculations and grouped comparisons traverse every non-empty row,
not the capped sample used by the existing Excel Q&A. Responses show source
locators (document ID and text offsets, workbook/sheet/original row, or SQL
table and record/filter details); the OCR database does not retain page spans,
so page numbers are not claimed. If the current turn has no valid cited
evidence, the assistant abstains rather than presenting an unsupported answer.
Extracted fields from `needs_review` documents remain labeled as unapproved.

Run LM Studio's local OpenAI-compatible server and load a tool-capable chat
model plus an embedding model. Set the following values in the ignored `.env`
file (use the exact model IDs shown by LM Studio):

```dotenv
LM_STUDIO_BASE_URL=http://127.0.0.1:1234/v1
LM_STUDIO_CHAT_MODEL=your-tool-capable-chat-model-id
LM_STUDIO_EMBEDDING_MODEL=your-embedding-model-id
```

Restart FastAPI and check `http://127.0.0.1:8000/assistant/status`; both models
must be loaded for chat. The assistant does not fall back to a cloud model or a
heuristic when LM Studio is unavailable. The local vector cache is
`data/assistant_index.sqlite3`, is rebuildable, and refreshes changed/deleted
document and workbook sources when questions are asked. Existing OCR/digitization
provider settings are independent of this assistant; if those providers are
cloud-based, their existing extraction workflow may send document data to that
provider.

Assistant conversation history is stored in the browser's `localStorage`; only
the latest 12 messages are sent with each question. The backend does not persist
chat history, and the current application has a shared-data model: authenticated
user-specific document isolation is not provided. Uploaded and digitized records
remain in the application's existing shared storage.

Start the backend from the project root in one Windows terminal using the
Python installation with RapidOCR.

```powershell
py -3.12 -m src.cli serve
```

In a second PowerShell terminal, from the project root:

```powershell
Set-Location frontend
npm install
npm run dev
```

Open the local URL printed by Vite (normally `http://localhost:5173`). The Vite
development server proxies API requests to FastAPI on port 8000. To check the
frontend, run `npm test` and `npm run build` from `frontend/`.

## API Endpoints

- `GET /health` — Active LLM, Vision support, workflow count, DB status
- `GET /workflows` / `POST /workflows` — List or register YAML workflows
- `POST /workflows/generate` — Generate a new workflow via `WorkflowBuilderAgent`
- `POST /documents/digitize` — Upload and digitize a single document
- `POST /documents/batch` — Upload and digitize multiple documents
- `GET /documents` / `GET /documents/{id}` — Inspect stored documents and audit trails
- `POST /documents/{id}/approve` — Human-in-the-loop approval and DB upsert for `needs_review` items
- `GET /records/{doc_type}` — Query structured records from domain tables
- `GET /export/excel` / `POST /export/sync` — Download or rebuild the Excel workbook (`digitized_documents.xlsx`)
- `GET /excel-ai` — Web UI to upload documents/Excel files and chat with the Excel Feedback AI
- `GET /excel-ai/files` / `POST /excel-ai/upload` — List or store Excel/CSV files for Q&A
- `POST /excel-ai/ask` — Ask any question (career path, bill feedback, insights) against a stored workbook
- `GET /assistant/status` — Check LM Studio model configuration and availability
- `POST /assistant/chat` — Ask a grounded question across stored documents, SQL records, and workbooks

## Running Tests

```bash
python -m unittest discover -s tests -v
```
"# ocr_file" 
