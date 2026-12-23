# Broad Document Format Support

## Goal

Allow uploads in the document formats the user listed, extract readable text or spreadsheet data, then continue through the existing OCR, classification, extraction, validation, and database-persistence pipeline.

This work expands file-format support only. It does not add a dedicated extraction schema for every subject area (such as medical records, contracts, or tax forms). Files without a matching workflow continue through the existing general-document behavior.

## Supported formats

Keep all currently supported formats:

- Images: PNG, JPG/JPEG, WEBP, BMP, TIF/TIFF
- PDF
- Word: DOCX
- Spreadsheets: XLSX, XLSM, CSV, TSV
- Text and data: TXT, Markdown, JSON, LOG

Add:

- Legacy/alternate office: DOC, PPT, PPTX, XLS, ODT, ODS
- Rich text and web: RTF, HTML/HTM, XML
- E-books: EPUB, MOBI

The backend allowlist remains authoritative. The upload control will list the same formats, and unsupported or corrupted files will produce a clear error rather than being accepted and silently stored without extracted content.

## Processing design

1. Validate the extension and read the upload as bytes.
2. Extract directly where practical:
   - HTML/HTM and XML become normalized text. HTML script/style content is excluded, and XML parsing uses a parser that blocks external entities.
   - EbookLib reads EPUB content in declared spine order.
3. Use local converters for formats that need document rendering:
   - LibreOffice converts DOC, PPT/PPTX, ODT, and RTF to PDF for the existing PDF text/OCR path.
   - LibreOffice converts XLS and ODS to XLSX, then the existing spreadsheet extractor reads cells.
   - MOBI is converted with Calibre's `ebook-convert`, then processed as EPUB or text.
4. Feed normalized text, spreadsheet content, or rendered page images to the existing pipeline. Successful uploads retain the current persistence and history behavior.

Converter calls use argument arrays (not shell strings), per-upload temporary directories, bounded timeouts, and cleanup. Macros and embedded scripts are never executed. If LibreOffice or Calibre is unavailable, the upload reports which converter is required.

## Dependencies and runtime

- LibreOffice and Calibre are local system applications required for their respective formats; they are not Python packages.
- EbookLib is used for EPUB spine and chapter reading order; `defusedxml` is used for safe XML parsing.
- Documentation will describe the required Windows setup and how to verify each converter is on `PATH`.
- The existing configured LLM provider remains in use. Conversion happens locally, but document content can still be sent to a cloud model when the current configuration selects one. This proposal does not add a new external service or change retention.

## Errors and privacy

- Missing converters, malformed archives, password-protected/DRM-protected files, conversion timeouts, and unsupported types return actionable errors and do not create a success-shaped extraction.
- Temporary converted files are removed after processing, including on failure.
- No macros, scripts, or external XML entities are run or resolved.
- Existing database duplicate-review behavior remains unchanged.

## Acceptance criteria

- The frontend and backend accept the same added extensions.
- A representative valid sample of every added format produces extracted text or spreadsheet data, or a clear converter-not-installed error.
- Legacy Office and ODS/XLS conversion is tested against LibreOffice when installed; MOBI conversion is tested against Calibre when installed.
- EPUB chapter ordering and HTML/XML safety behavior have focused tests.
- Existing PDF, image, DOCX, XLSX, CSV, OCR, upload persistence, and history behavior continues to pass.
- No document-specific workflow schemas are added as part of this format-support work.

## Out of scope

- Adding domain-specific schemas for every document subject in the user's list.
- Reading database files such as SQLite `.db` files as databases; CSV, JSON, and spreadsheet files remain supported as documents.
- Accepting arbitrary executable, archive, or unknown binary files.
- Changing the configured AI provider or making cloud processing local-only.
