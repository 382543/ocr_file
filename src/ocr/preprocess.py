"""Document ingestion, hashing, and image/PDF preprocessing."""

from __future__ import annotations

import hashlib
import io
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import openpyxl
import pypdfium2 as pdfium
from PIL import Image, ImageOps
from pypdf import PdfReader

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".tsv", ".json", ".log"}
OFFICE_EXTENSIONS = {".docx", ".xlsx", ".xlsm"}
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | TEXT_EXTENSIONS | OFFICE_EXTENSIONS | {".pdf"}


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
    return texts, images, max(1, len(reader.pages))


def _extract_docx_text(raw_bytes: bytes) -> str:
    """Extract paragraph text from a .docx archive using stdlib zipfile + XML."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        if "word/document.xml" not in zf.namelist():
            return ""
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

    file_hash = hashlib.sha256(raw_bytes).hexdigest()

    if ext in IMAGE_EXTENSIONS:
        png_bytes = _enhance_image_bytes(raw_bytes)
        return PreparedDocument(
            file_name=resolved_name,
            file_hash=file_hash,
            extension=ext,
            raw_bytes=raw_bytes,
            page_images_png=[png_bytes],
            page_count=1,
        )

    if ext == ".pdf":
        embedded_pages, images, page_count = _extract_pdf_content(raw_bytes)
        return PreparedDocument(
            file_name=resolved_name,
            file_hash=file_hash,
            extension=ext,
            raw_bytes=raw_bytes,
            page_images_png=images,
            embedded_pdf_text="\n\n".join(text for text in embedded_pages if text).strip(),
            embedded_pdf_pages=embedded_pages,
            page_count=page_count,
        )

    if ext == ".docx":
        return PreparedDocument(
            file_name=resolved_name,
            file_hash=file_hash,
            extension=ext,
            raw_bytes=raw_bytes,
            plain_text=_extract_docx_text(raw_bytes),
            page_count=1,
        )

    if ext in {".xlsx", ".xlsm"}:
        return PreparedDocument(
            file_name=resolved_name,
            file_hash=file_hash,
            extension=ext,
            raw_bytes=raw_bytes,
            plain_text=_extract_xlsx_text(raw_bytes),
            page_count=1,
        )

    if ext in TEXT_EXTENSIONS:
        decoded = raw_bytes.decode("utf-8", errors="replace").strip()
        return PreparedDocument(
            file_name=resolved_name,
            file_hash=file_hash,
            extension=ext,
            raw_bytes=raw_bytes,
            plain_text=decoded,
            page_count=1,
        )

    raise ValueError(f"Unsupported document extension '{ext}' for file '{resolved_name}'.")
