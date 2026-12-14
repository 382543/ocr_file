"""Abstract interface for OCR engines."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import OCRResult
from src.ocr.preprocess import PreparedDocument


class BaseOCREngine(ABC):
    """Base contract for all OCR backends."""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the OCR backend dependencies are installed and ready."""

    @abstractmethod
    def extract(self, doc: PreparedDocument) -> OCRResult:
        """Run OCR over the prepared document images/pages."""
