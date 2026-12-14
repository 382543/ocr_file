"""Concrete OCR engine implementations and auto-selecting composite engine."""

from __future__ import annotations

import io
import shutil
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from src.models import BoundingBox, OCRResult, OCRTextBlock
from src.ocr.base import BaseOCREngine
from src.ocr.preprocess import PreparedDocument

if TYPE_CHECKING:
    from src.config import Settings
    from src.llm.base import BaseVisionLLM


class PDFTextOCREngine(BaseOCREngine):
    """Reads embedded digital text from PDF or plain-text files."""

    name = "pdftext"

    def is_available(self) -> bool:
        return True

    def extract(self, doc: PreparedDocument) -> OCRResult:
        text = doc.plain_text or doc.embedded_pdf_text
        blocks = [
            OCRTextBlock(text=line.strip(), confidence=1.0, page=1)
            for line in text.splitlines()
            if line.strip()
        ]
        return OCRResult(
            engine=self.name,
            full_text=text,
            blocks=blocks,
            page_count=doc.page_count,
            average_confidence=1.0 if text else 0.0,
        )


class TesseractOCREngine(BaseOCREngine):
    """Wrapper around pytesseract + local Tesseract binary."""

    name = "tesseract"

    def __init__(self, lang: str = "eng") -> None:
        self.lang = "eng" if lang == "en" else lang

    def is_available(self) -> bool:
        try:
            import pytesseract  # noqa: F401
        except ImportError:
            return False
        return shutil.which("tesseract") is not None

    def extract(self, doc: PreparedDocument) -> OCRResult:
        import pytesseract

        all_blocks: list[OCRTextBlock] = []
        page_texts: list[str] = []
        confidences: list[float] = []

        for page_idx, png_bytes in enumerate(doc.page_images_png, start=1):
            with Image.open(io.BytesIO(png_bytes)) as img:
                data = pytesseract.image_to_data(
                    img, lang=self.lang, output_type=pytesseract.Output.DICT
                )
                lines: list[str] = []
                for i, word in enumerate(data.get("text", [])):
                    word = (word or "").strip()
                    if not word:
                        continue
                    raw_conf = float(data["conf"][i])
                    conf = max(0.0, min(1.0, raw_conf / 100.0)) if raw_conf >= 0 else 0.5
                    confidences.append(conf)
                    x = float(data["left"][i])
                    y = float(data["top"][i])
                    w = float(data["width"][i])
                    h = float(data["height"][i])
                    all_blocks.append(
                        OCRTextBlock(
                            text=word,
                            confidence=conf,
                            page=page_idx,
                            bbox=BoundingBox(x1=x, y1=y, x2=x + w, y2=y + h),
                        )
                    )
                    lines.append(word)
                raw_text = pytesseract.image_to_string(img, lang=self.lang).strip()
                page_texts.append(raw_text or " ".join(lines))

        full_text = "\n\n".join(t for t in page_texts if t).strip()
        avg_conf = sum(confidences) / len(confidences) if confidences else (0.8 if full_text else 0.0)
        return OCRResult(
            engine=self.name,
            full_text=full_text,
            blocks=all_blocks,
            page_count=doc.page_count,
            average_confidence=round(avg_conf, 4),
        )


class RapidOCREngine(BaseOCREngine):
    """Wrapper around rapidocr-onnxruntime (lightweight PaddleOCR ONNX port)."""

    name = "rapidocr"

    def __init__(self) -> None:
        self._engine = None

    def is_available(self) -> bool:
        try:
            import rapidocr_onnxruntime  # noqa: F401
            return True
        except ImportError:
            return False

    def _get_engine(self):
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def extract(self, doc: PreparedDocument) -> OCRResult:
        engine = self._get_engine()
        blocks: list[OCRTextBlock] = []
        page_texts: list[str] = []
        confidences: list[float] = []

        for page_idx, png_bytes in enumerate(doc.page_images_png, start=1):
            with Image.open(io.BytesIO(png_bytes)) as img:
                arr = np.array(img)
            result, _ = engine(arr)
            lines: list[str] = []
            if result:
                for item in result:
                    box, text, conf = item[0], str(item[1]).strip(), float(item[2])
                    if not text:
                        continue
                    xs = [p[0] for p in box]
                    ys = [p[1] for p in box]
                    blocks.append(
                        OCRTextBlock(
                            text=text,
                            confidence=max(0.0, min(1.0, conf)),
                            page=page_idx,
                            bbox=BoundingBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys)),
                        )
                    )
                    lines.append(text)
                    confidences.append(conf)
            page_texts.append("\n".join(lines))

        full_text = "\n\n".join(t for t in page_texts if t).strip()
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return OCRResult(
            engine=self.name,
            full_text=full_text,
            blocks=blocks,
            page_count=doc.page_count,
            average_confidence=round(avg_conf, 4),
        )


class PaddleOCREngine(BaseOCREngine):
    """Wrapper around PaddleOCR."""

    name = "paddle"

    def __init__(self, lang: str = "en") -> None:
        self.lang = lang
        self._ocr = None

    def is_available(self) -> bool:
        try:
            import paddleocr  # noqa: F401
            return True
        except ImportError:
            return False

    def _get_ocr(self):
        if self._ocr is None:
            from paddleocr import PaddleOCR

            self._ocr = PaddleOCR(use_angle_cls=True, lang=self.lang, show_log=False)
        return self._ocr

    def extract(self, doc: PreparedDocument) -> OCRResult:
        ocr = self._get_ocr()
        blocks: list[OCRTextBlock] = []
        page_texts: list[str] = []
        confidences: list[float] = []

        for page_idx, png_bytes in enumerate(doc.page_images_png, start=1):
            with Image.open(io.BytesIO(png_bytes)) as img:
                arr = np.array(img)
            res = ocr.ocr(arr, cls=True)
            lines: list[str] = []
            for page_res in res or []:
                for item in page_res or []:
                    box = item[0]
                    text, conf = str(item[1][0]).strip(), float(item[1][1])
                    if not text:
                        continue
                    xs = [p[0] for p in box]
                    ys = [p[1] for p in box]
                    blocks.append(
                        OCRTextBlock(
                            text=text,
                            confidence=max(0.0, min(1.0, conf)),
                            page=page_idx,
                            bbox=BoundingBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys)),
                        )
                    )
                    lines.append(text)
                    confidences.append(conf)
            page_texts.append("\n".join(lines))

        full_text = "\n\n".join(t for t in page_texts if t).strip()
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return OCRResult(
            engine=self.name,
            full_text=full_text,
            blocks=blocks,
            page_count=doc.page_count,
            average_confidence=round(avg_conf, 4),
        )


class VisionLMOCREngine(BaseOCREngine):
    """Uses the configured Vision LM to transcribe document images when local OCR is absent."""

    name = "vision_lm_ocr"

    def __init__(self, llm: BaseVisionLLM) -> None:
        self.llm = llm

    def is_available(self) -> bool:
        return self.llm.supports_vision()

    def extract(self, doc: PreparedDocument) -> OCRResult:
        if not doc.page_images_png:
            return OCRResult(
                engine=self.name,
                full_text="",
                page_count=doc.page_count,
                average_confidence=0.0,
                warnings=["No image pages available for Vision LM OCR."],
            )
        text = self.llm.transcribe_images(doc.page_images_png)
        blocks = [
            OCRTextBlock(text=line.strip(), confidence=0.88, page=1)
            for line in text.splitlines()
            if line.strip()
        ]
        return OCRResult(
            engine=f"{self.name}:{self.llm.name}",
            full_text=text,
            blocks=blocks,
            page_count=doc.page_count,
            average_confidence=0.88 if text else 0.0,
        )


class CompositeOCREngine(BaseOCREngine):
    """Orchestrates digital PDF text extraction, dedicated OCR engines, and VLM OCR fallback."""

    name = "composite"

    def __init__(self, engines: list[BaseOCREngine]) -> None:
        self.engines = engines
        self._pdf_engine = PDFTextOCREngine()

    def is_available(self) -> bool:
        return True

    def extract(self, doc: PreparedDocument) -> OCRResult:
        # 1. Digital text (plain text or digital PDF) gets priority if substantial
        if doc.plain_text or len(doc.embedded_pdf_text) >= 40:
            return self._pdf_engine.extract(doc)

        # 2. Try dedicated OCR engines in preference order
        warnings: list[str] = []
        for engine in self.engines:
            if not engine.is_available():
                warnings.append(f"OCR engine '{engine.name}' not available in current environment.")
                continue
            try:
                res = engine.extract(doc)
                if res.full_text.strip():
                    res.warnings.extend(warnings)
                    return res
                warnings.append(f"OCR engine '{engine.name}' returned empty text.")
            except Exception as exc:
                warnings.append(f"OCR engine '{engine.name}' failed: {exc}")

        # 3. Return empty OCRResult with diagnostic warnings (VLM extractor can still read images directly)
        return OCRResult(
            engine="none",
            full_text="",
            blocks=[],
            page_count=doc.page_count,
            average_confidence=0.0,
            warnings=warnings,
        )


def build_ocr_engine(settings: Settings, llm: BaseVisionLLM | None = None) -> CompositeOCREngine:
    """Create a CompositeOCREngine based on runtime configuration."""
    paddle = PaddleOCREngine(lang=settings.ocr_languages)
    rapid = RapidOCREngine()
    tesseract = TesseractOCREngine(lang=settings.ocr_languages)
    vlm_ocr = VisionLMOCREngine(llm) if llm is not None else None

    if settings.ocr_engine == "pdftext":
        chain: list[BaseOCREngine] = [PDFTextOCREngine()]
    elif settings.ocr_engine == "paddle":
        chain = [paddle]
    elif settings.ocr_engine == "rapidocr":
        chain = [rapid]
    elif settings.ocr_engine == "tesseract":
        chain = [tesseract]
    else:
        chain = [paddle, rapid, tesseract]

    if vlm_ocr is not None:
        chain.append(vlm_ocr)

    return CompositeOCREngine(chain)
