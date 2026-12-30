from __future__ import annotations

import hashlib
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import openpyxl
from ebooklib import epub
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src.ocr import preprocess
from src.ocr.converters import DocumentConversionError, convert_document_bytes, find_converter


def _pdf_bytes() -> bytes:
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for text in ("First", "Second"):
        page = writer.add_blank_page(width=72, height=40)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 10 Tf 5 20 Td ({text}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def _xlsx_bytes() -> bytes:
    workbook = openpyxl.Workbook()
    workbook.active.title = "Sales"
    workbook.active.append(["Total", 42])
    output = io.BytesIO()
    workbook.save(output)
    workbook.close()
    return output.getvalue()


def _epub_bytes() -> bytes:
    book = epub.EpubBook()
    book.set_identifier("preprocess-test")
    chapter = epub.EpubHtml(title="Chapter", file_name="chapter.xhtml")
    chapter.content = b"<html><body><p>Opening lines</p></body></html>"
    book.add_item(chapter)
    book.add_item(epub.EpubNcx())
    book.spine = [chapter]
    output = io.BytesIO()
    epub.write_epub(output, book)
    return output.getvalue()


class PreprocessFormatTests(unittest.TestCase):
    def _prepare(self, name: str, raw: bytes) -> preprocess.PreparedDocument:
        doc = preprocess.prepare_document(file_bytes=raw, file_name=name)
        self.assertEqual(doc.file_name, name)
        self.assertEqual(doc.extension, Path(name).suffix.lower())
        self.assertEqual(doc.raw_bytes, raw)
        self.assertEqual(doc.file_hash, hashlib.sha256(raw).hexdigest())
        return doc

    def test_supported_extensions_include_direct_and_converted_formats(self):
        direct = {".html", ".htm", ".xml", ".epub"}
        converted = {".doc", ".ppt", ".pptx", ".odt", ".rtf", ".xls", ".ods", ".mobi"}
        self.assertTrue(direct <= preprocess.TEXT_EXTENSIONS)
        self.assertEqual(converted, preprocess.CONVERTED_EXTENSIONS)
        self.assertTrue((direct | converted) <= preprocess.SUPPORTED_EXTENSIONS)

    def test_direct_readers_extract_plain_text(self):
        for name, raw, expected in (
            ("page.HTML", b"<p>One</p><script>hidden</script>", "One"),
            ("page.htm", b"<p>Two &amp; three</p>", "Two & three"),
            ("data.xml", b"<root>Four <b>five</b></root>", "Four five"),
            ("book.epub", _epub_bytes(), "Opening lines"),
        ):
            with self.subTest(name=name):
                doc = self._prepare(name, raw)
                self.assertEqual(doc.plain_text, expected)
                self.assertEqual(doc.page_count, 1)
                self.assertEqual(doc.page_images_png, [])

    @patch("src.ocr.preprocess.convert_document_bytes")
    def test_office_conversions_retain_pdf_text_and_images(self, convert):
        convert.return_value = _pdf_bytes()
        raw = b"source document"
        for ext in (".doc", ".ppt", ".pptx", ".odt", ".rtf"):
            with self.subTest(ext=ext):
                convert.reset_mock()
                doc = self._prepare("Office file" + ext.upper(), raw)
                convert.assert_called_once_with(
                    raw, source_suffix=ext, output_suffix=".pdf", converter="libreoffice"
                )
                self.assertEqual(doc.embedded_pdf_pages, ["First", "Second"])
                self.assertEqual(doc.embedded_pdf_text, "First\n\nSecond")
                self.assertEqual(doc.page_count, 2)
                self.assertEqual(len(doc.page_images_png), 2)
                for page in doc.page_images_png:
                    with Image.open(io.BytesIO(page)) as image:
                        self.assertEqual(image.format, "PNG")
                        image.verify()

    @patch("src.ocr.preprocess.convert_document_bytes")
    def test_spreadsheet_conversions_extract_cells(self, convert):
        convert.return_value = _xlsx_bytes()
        raw = b"source sheet"
        for ext in (".xls", ".ods"):
            with self.subTest(ext=ext):
                convert.reset_mock()
                doc = self._prepare("Sales" + ext, raw)
                convert.assert_called_once_with(
                    raw, source_suffix=ext, output_suffix=".xlsx", converter="libreoffice"
                )
                self.assertEqual(doc.plain_text, "[Sheet: Sales]\nTotal | 42")

    @patch("src.ocr.preprocess.convert_document_bytes")
    def test_mobi_converts_to_epub_for_chapter_text(self, convert):
        convert.return_value = _epub_bytes()
        raw = b"source book"
        doc = self._prepare("Book.MOBI", raw)
        convert.assert_called_once_with(
            raw, source_suffix=".mobi", output_suffix=".epub", converter="calibre"
        )
        self.assertEqual(doc.plain_text, "Opening lines")

    @patch("src.ocr.preprocess.convert_document_bytes")
    def test_conversion_errors_reach_caller(self, convert):
        convert.side_effect = DocumentConversionError("LibreOffice is required")
        with self.assertRaisesRegex(DocumentConversionError, "LibreOffice"):
            self._prepare("sample.doc", b"source")

    def test_reader_errors_reach_caller(self):
        for ext in ("html", "xml", "epub"):
            with self.subTest(ext=ext), self.assertRaisesRegex(ValueError, ext.upper()):
                self._prepare("empty." + ext, b"")

    @unittest.skipUnless(find_converter("soffice"), "LibreOffice is unavailable")
    def test_libreoffice_round_trips(self):
        slide = b"""<?xml version="1.0" encoding="UTF-8"?>
        <office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
            xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
            xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0"
            xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
            xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0"
            xmlns:svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0"
            office:version="1.2" office:mimetype="application/vnd.oasis.opendocument.presentation">
          <office:automatic-styles>
            <style:page-layout style:name="layout">
              <style:page-layout-properties fo:page-width="20cm" fo:page-height="12cm"
                  style:print-orientation="landscape"/>
            </style:page-layout>
          </office:automatic-styles>
          <office:master-styles>
            <style:master-page style:name="master" style:page-layout-name="layout"/>
          </office:master-styles>
          <office:body><office:presentation>
            <draw:page draw:name="Slide1" draw:master-page-name="master">
              <draw:frame svg:x="1cm" svg:y="1cm" svg:width="15cm" svg:height="3cm">
                <draw:text-box><text:p>Slide123</text:p></draw:text-box>
              </draw:frame>
            </draw:page>
          </office:presentation></office:body>
        </office:document>"""
        for source, content, targets, marker in (
            (".txt", b"Report123", (".doc", ".odt", ".rtf"), "Report123"),
            (".fodp", slide, (".ppt", ".pptx"), "Slide123"),
            (".xlsx", _xlsx_bytes(), (".xls", ".ods"), "Total | 42"),
        ):
            for ext in targets:
                with self.subTest(ext=ext):
                    raw = convert_document_bytes(
                        content, source_suffix=source, output_suffix=ext, converter="libreoffice"
                    )
                    doc = self._prepare("sample" + ext, raw)
                    text = doc.plain_text if source == ".xlsx" else doc.embedded_pdf_text
                    self.assertIn(marker, text)

    @unittest.skipUnless(find_converter("ebook-convert"), "Calibre is unavailable")
    def test_calibre_mobi_round_trip(self):
        raw = convert_document_bytes(
            _epub_bytes(), source_suffix=".epub", output_suffix=".mobi", converter="calibre"
        )
        doc = self._prepare("sample.mobi", raw)
        self.assertIn("Opening lines", doc.plain_text)


if __name__ == "__main__":
    unittest.main()
