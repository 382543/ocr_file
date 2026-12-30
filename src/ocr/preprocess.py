"""Document ingestion, hashing, and image/PDF preprocessing."""

from __future__ import annotations

import hashlib
import io
import xml.etree.ElementTree as ET
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import openpyxl
import pypdfium2 as pdfium
from PIL import Image, ImageOps
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from src.ocr.converters import ConverterUnavailableError, convert_document_bytes

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_PLAIN_TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".tsv", ".json", ".log"}
TEXT_EXTENSIONS = _PLAIN_TEXT_EXTENSIONS | {".html", ".htm", ".xml", ".epub"}
OFFICE_EXTENSIONS = {".docx", ".xlsx", ".xlsm"}
_CONVERSIONS: dict[str, tuple[Literal["libreoffice", "calibre"], str]] = {
    ".doc": ("libreoffice", ".pdf"),
    ".ppt": ("libreoffice", ".pdf"),
    ".pptx": ("libreoffice", ".pdf"),
    ".odt": ("libreoffice", ".pdf"),
    ".rtf": ("libreoffice", ".pdf"),
    ".xls": ("libreoffice", ".xlsx"),
    ".ods": ("libreoffice", ".xlsx"),
    ".mobi": ("calibre", ".epub"),
}
CONVERTED_EXTENSIONS = set(_CONVERSIONS)
SUPPORTED_EXTENSIONS = (
    IMAGE_EXTENSIONS | TEXT_EXTENSIONS | OFFICE_EXTENSIONS | CONVERTED_EXTENSIONS | {".pdf"}
)


class InvalidDocumentError(ValueError):
    """An uploaded document cannot be decoded or is unsupported."""


@dataclass
class PreparedDocument:
    """Normalized in-memory representation of an input document."""

    file_name: str
    file_hash: str
    extension: str
    raw_bytes: bytes
    page_images_png: list[bytes] = field(default_factory=list)
    embedded_pdf_text: str = ""
    embedded_pdf_pages: list[str] = field(default_factory=list)
    plain_text: str = ""
    page_count: int = 1


def _enhance_image_bytes(raw_bytes: bytes) -> bytes:
    """Normalize EXIF orientation, upscale tiny scans, and convert to clean RGB PNG."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        elif img.mode == "L":
            img = img.convert("RGB")

        arr = np.array(img)
        arr = cv2.fastNlMeansDenoisingColored(arr, None, 6, 6, 7, 21)
        h, w = arr.shape[:2]
        # Upscale low-resolution images to improve OCR readability
        if max(h, w) < 1000:
            scale = min(2.0, 1200.0 / max(h, w))
            arr = cv2.resize(
                arr,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_CUBIC,
            )

        out_img = Image.fromarray(arr)
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        return buf.getvalue()


def _extract_pdf_content(raw_bytes: bytes) -> tuple[list[str], list[bytes], int]:
    """Extract embedded text and render all PDF pages for OCR."""
    reader = PdfReader(io.BytesIO(raw_bytes))
    if reader.is_encrypted:
        raise InvalidDocumentError("Cannot read an encrypted PDF. Upload an unlocked copy.")
    if not reader.pages:
        raise InvalidDocumentError("PDF contains no pages. Upload a PDF with at least one page.")
    texts = [(page.extract_text() or "").strip() for page in reader.pages]
    images: list[bytes] = []
    document = pdfium.PdfDocument(raw_bytes)
    try:
        for page in document:
            rendered = page.render(scale=200 / 72).to_pil()
            image_buffer = io.BytesIO()
            rendered.save(image_buffer, format="PNG")
            images.append(_enhance_image_bytes(image_buffer.getvalue()))
    finally:
        document.close()
    return texts, images, len(reader.pages)


def _extract_docx_text(raw_bytes: bytes) -> str:
    """Extract paragraph text from a .docx archive using stdlib zipfile + XML."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for para in root.iter():
        if para.tag.endswith("}p"):
            texts = [node.text for node in para.iter() if node.tag.endswith("}t") and node.text]
            line = "".join(texts).strip()
            if line:
                paragraphs.append(line)
    return "\n".join(paragraphs)


def _extract_xlsx_text(raw_bytes: bytes) -> str:
    """Extract tabular text from an Excel workbook using openpyxl."""
    wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
    lines: list[str] = []
    try:
        for sheet in wb.worksheets:
            lines.append(f"[Sheet: {sheet.title}]")
            for row in sheet.iter_rows(values_only=True):
                cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
                if cells:
                    lines.append(" | ".join(cells))
    finally:
        wb.close()
    return "\n".join(lines)


def _extract_text(raw_bytes: bytes, ext: str) -> str:
    if ext in _PLAIN_TEXT_EXTENSIONS:
        return raw_bytes.decode("utf-8", errors="replace").strip()

    try:
        from src.ocr.text_extractors import extract_epub_text, extract_html_text, extract_xml_text
    except ImportError as exc:
        raise ValueError(
            f"Cannot read {ext} content. Install EbookLib and defusedxml in the app environment."
        ) from exc

    readers = {
        ".html": extract_html_text,
        ".htm": extract_html_text,
        ".xml": extract_xml_text,
        ".epub": extract_epub_text,
    }
    return readers[ext](raw_bytes)


def prepare_document(
    file_path: str | Path | None = None,
    *,
    file_bytes: bytes | None = None,
    file_name: str | None = None,
) -> PreparedDocument:
    """Load and preprocess an image, PDF, or text document."""
    if file_path is not None:
        path = Path(file_path)
        raw_bytes = path.read_bytes()
        resolved_name = file_name or path.name
        ext = path.suffix.lower()
    elif file_bytes is not None and file_name is not None:
        raw_bytes = file_bytes
        resolved_name = file_name
        ext = Path(file_name).suffix.lower()
    else:
        raise ValueError("Provide either file_path or both file_bytes and file_name.")

    document = PreparedDocument(
        file_name=resolved_name,
        file_hash=hashlib.sha256(raw_bytes).hexdigest(),
        extension=ext,
        raw_bytes=raw_bytes,
    )

    content, content_ext = raw_bytes, ext
    if ext in _CONVERSIONS:
        converter, content_ext = _CONVERSIONS[ext]
        try:
            content = convert_document_bytes(
                raw_bytes, source_suffix=ext, output_suffix=content_ext, converter=converter
            )
        except ConverterUnavailableError:
            if ext != ".mobi":
                raise
            from src.ocr.mobi import read_mobi_html

            try:
                content, content_ext = read_mobi_html(raw_bytes), ".html"
            except ValueError as exc:
                raise InvalidDocumentError(str(exc)) from exc

    if content_ext in TEXT_EXTENSIONS:
        try:
            document.plain_text = _extract_text(content, content_ext)
        except ValueError as exc:
            raise InvalidDocumentError(str(exc)) from exc
        return document

    invalid_content = f"Invalid {ext[1:].upper()} content. Upload a valid, unprotected copy."
    if content_ext in OFFICE_EXTENSIONS:
        reader = _extract_docx_text if content_ext == ".docx" else _extract_xlsx_text
        try:
            document.plain_text = reader(content)
        except (
            zipfile.BadZipFile, zlib.error, OSError, LookupError, ValueError,
            SyntaxError,  # Both ElementTree.ParseError and lxml XMLSyntaxError.
            TypeError,  # openpyxl rejects missing manifest attributes.
            RuntimeError,  # zipfile requires a password for encrypted entries.
        ) as exc:
            raise InvalidDocumentError(invalid_content) from exc
        return document

    try:
        if content_ext in IMAGE_EXTENSIONS:
            document.page_images_png = [_enhance_image_bytes(content)]
        elif content_ext == ".pdf":
            pages, images, count = _extract_pdf_content(content)
            document.embedded_pdf_pages = pages
            document.embedded_pdf_text = "\n\n".join(text for text in pages if text).strip()
            document.page_images_png = images
            document.page_count = count
        else:
            raise InvalidDocumentError(
                f"Unsupported document extension '{ext}' for file '{resolved_name}'."
            )
    except InvalidDocumentError:
        raise
    except (
        zlib.error, OSError, LookupError, ValueError, SyntaxError,
        PyPdfError, pdfium.PdfiumError, Image.DecompressionBombError, cv2.error,
    ) as exc:
        raise InvalidDocumentError(invalid_content) from exc

    return document
