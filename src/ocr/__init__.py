"""OCR preprocessing and engine adapters."""

from src.ocr.base import BaseOCREngine
from src.ocr.engines import (
    CompositeOCREngine,
    PDFTextOCREngine,
    PaddleOCREngine,
    RapidOCREngine,
    TesseractOCREngine,
    VisionLMOCREngine,
    build_ocr_engine,
)
from src.ocr.preprocess import PreparedDocument, prepare_document

__all__ = [
    "BaseOCREngine",
    "CompositeOCREngine",
    "PDFTextOCREngine",
    "PaddleOCREngine",
    "PreparedDocument",
    "RapidOCREngine",
    "TesseractOCREngine",
    "VisionLMOCREngine",
    "build_ocr_engine",
    "prepare_document",
]
