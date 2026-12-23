# Complete Document Pipeline Design

## Goal

Bring the document-digitization pipeline in line with the supplied workflow
diagram by completing scanned-document preprocessing, explicit duplicate review,
and MySQL support while preserving the existing SQLite default and PostgreSQL
compatibility.

## Current behavior

- Uploads are processed through preprocessing, OCR, classification, extraction,
  validation/retries, persistence, and export.
- Images are EXIF-normalized, converted to RGB, and upscaled when small.
- PDFs expose embedded text and embedded images, but pages are not rendered as
  images for OCR.
- Validation checks required fields, types, confidence, and workflow business
  rules. Persistence uses file hashes and workflow/domain keys for idempotent
  upserts, but a conflicting business key can overwrite an existing domain
  record without a review decision.
- SQLAlchemy persistence currently targets SQLite by default and supports
  PostgreSQL-compatible URLs.

## Chosen approach

Keep the current pipeline and SQLAlchemy repository as the center of the
implementation. Extend preprocessing and repository behavior at their existing
boundaries rather than replacing the orchestration or API.

### Preprocessing and OCR

- Render every PDF page to a PNG using a bundled PDF renderer so scanned pages
  are available to local OCR engines and vision-capable LLMs.
- Continue extracting embedded PDF text and preserve it alongside rendered page
  images; searchable PDFs should retain the existing digital-text path.
- Apply conservative, color-preserving OpenCV denoising to normalized image
  pages. Retain EXIF orientation correction, RGB conversion, and the existing
  small-image upscaling behavior.
- Preserve the current set of upload formats and OCR-engine selection behavior.
  Rendering or preprocessing errors must be reported rather than silently
  yielding a successful empty result.

### Validation and duplicate review

- After schema and workflow business-rule validation succeeds, compare the
  extracted workflow natural key against existing records before any domain
  upsert.
- A reprocessed file with the same SHA-256 hash remains idempotent.
- A different file matching an existing workflow natural key is persisted with
  `needs_review` status and a duplicate validation issue. It must not update the
  existing domain record automatically.
- Explicit human approval may proceed through the existing approval endpoint
  and upsert the reviewed values. Existing validation failures and retry
  behavior remain unchanged.
- Handle uniqueness conflicts safely so concurrent submissions cannot silently
  overwrite a record or lose the reviewable document.

### Database support and credentials

- Keep SQLite as the default and preserve existing PostgreSQL compatibility.
- Add MySQL support through the existing SQLAlchemy models and repository, with
  an appropriate MySQL driver and documented `mysql+pymysql` URL.
- Keep database selection in `DATABASE_URL`; add only a placeholder example to
  `.env.example`.
- Do not add MongoDB support in this scope.
- Never put credentials in source, committed documentation, logs, or chat. Users
  configure credentials in their ignored local `.env` or process environment.
  Missing credentials, connection failures, and database write errors must
  remain visible; do not silently fall back to another database.

### Saved-record viewing

- Each successfully validated upload is written automatically through the
  configured database backend; the user does not need to click a SQL command to
  save it.
- The document history provides an action on each saved document/table entry.
  Selecting it fetches that document's persisted details and displays the
  extracted fields, status, and database table/record reference.
- This action reads the existing saved result; it does not rerun OCR or
  extraction. The browser does not execute user-supplied SQL. Database access
  remains behind the existing API and parameterized SQLAlchemy operations.
- `needs_review` documents remain inspectable in the document store, but their
  domain-table record is not inserted or replaced until explicit approval.

## Compatibility and scope

- Preserve the `DigitizationOrchestrator.process_file` API, FastAPI response
  shapes (adding no required fields), workflow schemas, document statuses, audit
  behavior, and export paths.
- Preserve current SQLite and PostgreSQL behavior.
- Make only the focused frontend change needed to view saved document/database
  record details. Do not change Excel AI, classification semantics, or introduce
  MongoDB.
- Add only the dependencies required for PDF rendering and MySQL connections.

## Verification

- Add focused tests for image preprocessing and multi-page scanned-PDF rendering.
- Add duplicate tests covering same-hash idempotency, different-file natural-key
  conflicts, no automatic overwrite, and explicit approval.
- Test that selecting a history entry requests its stored document details and
  displays extraction/status/database-record reference without invoking upload
  or digitization.
- Exercise the existing repository contract on SQLite and verify MySQL URL and
  engine construction. Run live MySQL/PostgreSQL integration checks only when a
  local test database URL is available; never require credentials in the test
  suite.
- Run backend unit tests and compilation, plus frontend tests, lint, and build.
- Review the final diff to ensure no `.env`, database file, exports, or generated
  artifacts are committed.
