from __future__ import annotations

import io
import unittest

import numpy as np
from PIL import Image
from pypdf import PdfWriter

from src.ocr.preprocess import _enhance_image_bytes, prepare_document


def _png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


class PreprocessingTests(unittest.TestCase):
    def test_denoising_reduces_noise_on_a_uniform_scan(self) -> None:
        rng = np.random.default_rng(42)
        clean = np.full((1024, 1024, 3), 210, dtype=np.uint8)
        noise = rng.normal(0, 20, clean.shape)
        noisy = np.clip(clean.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        enhanced_bytes = _enhance_image_bytes(_png_bytes(Image.fromarray(noisy)))
        with Image.open(io.BytesIO(enhanced_bytes)) as enhanced_image:
            enhanced = np.array(enhanced_image)
        before_mse = np.mean((noisy.astype(np.float32) - 210) ** 2)
        after_mse = np.mean((enhanced.astype(np.float32) - 210) ** 2)

        self.assertLess(after_mse, before_mse)

    def test_pdf_renders_every_page_even_without_embedded_images(self) -> None:
        writer = PdfWriter()
        writer.add_blank_page(width=240, height=320)
        writer.add_blank_page(width=240, height=320)
        pdf = io.BytesIO()
        writer.write(pdf)

        prepared = prepare_document(file_bytes=pdf.getvalue(), file_name="scan.pdf")

        self.assertEqual(prepared.page_count, 2)
        self.assertEqual(len(prepared.page_images_png), 2)
        self.assertEqual(prepared.embedded_pdf_pages, ["", ""])
        for page in prepared.page_images_png:
            with Image.open(io.BytesIO(page)) as rendered:
                self.assertEqual(rendered.format, "PNG")


if __name__ == "__main__":
    unittest.main()
