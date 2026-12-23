from __future__ import annotations

import unittest

from src.models import OCRResult
from src.ocr.base import BaseOCREngine
from src.ocr.engines import CompositeOCREngine
from src.ocr.preprocess import PreparedDocument


class RecordingOCREngine(BaseOCREngine):
    name = "recording"

    def __init__(self) -> None:
        self.received_images: list[bytes] = []

    def is_available(self) -> bool:
        return True

    def extract(self, doc: PreparedDocument) -> OCRResult:
        self.received_images = list(doc.page_images_png)
        return OCRResult(
            engine=self.name,
            full_text="OCR text from scanned page",
            page_count=doc.page_count,
            average_confidence=0.9,
        )


class CompositeOCREngineTests(unittest.TestCase):
    def test_mixed_pdf_ocr_processes_pages_without_embedded_text(self) -> None:
        digital_text = "Selectable text from the first PDF page with enough content."
        first_image = b"first rendered page"
        scanned_image = b"second rendered page"
        document = PreparedDocument(
            file_name="mixed.pdf",
            file_hash="a" * 64,
            extension=".pdf",
            raw_bytes=b"pdf",
            page_images_png=[first_image, scanned_image],
            embedded_pdf_text=digital_text,
            embedded_pdf_pages=[digital_text, ""],
            page_count=2,
        )
        ocr = RecordingOCREngine()

        result = CompositeOCREngine([ocr]).extract(document)

        self.assertEqual(ocr.received_images, [scanned_image])
        self.assertIn(digital_text, result.full_text)
        self.assertIn("OCR text from scanned page", result.full_text)
        self.assertEqual(result.page_count, 2)


if __name__ == "__main__":
    unittest.main()
