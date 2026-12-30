import io
import unittest

from ebooklib import epub

from src.ocr.text_extractors import (
    extract_epub_text,
    extract_html_text,
    extract_xml_text,
)


def _epub_with_chapter(content: bytes, *, include_ncx: bool = True) -> bytes:
    book = epub.EpubBook()
    book.set_identifier("chapter-test")
    chapter = epub.EpubHtml(title="Chapter", file_name="chapter.xhtml")
    chapter.content = content
    book.add_item(chapter)
    if include_ncx:
        book.add_item(epub.EpubNcx())
    book.spine = [chapter]
    epub_bytes = io.BytesIO()
    epub.write_epub(epub_bytes, book)
    return epub_bytes.getvalue()


class TextExtractorTests(unittest.TestCase):
    def test_extracts_visible_html_and_skips_nested_script_and_style(self):
        raw_html = b"""
            <html><body>
                <p>Visible <b>text</b></p>
                <script>hidden<script>also hidden</script></script>
                <style>.hidden { color: red; }</style>
                <p>More visible</p>
            </body></html>
        """

        self.assertEqual(
            extract_html_text(raw_html),
            "Visible text More visible",
        )

    def test_rejects_malformed_html(self):
        with self.assertRaisesRegex(ValueError, "HTML"):
            extract_html_text(b"<html><body><![broken]></body></html>")

    def test_extracts_xml_text_in_document_order(self):
        raw_xml = b"<root><first>First</first><second>Second</second></root>"

        self.assertEqual(extract_xml_text(raw_xml), "First Second")

    def test_keeps_nested_xml_text_before_parent_tail(self):
        raw_xml = b"<root>Start <p>one <b>two</b> three</p> end</root>"

        self.assertEqual(extract_xml_text(raw_xml), "Start one two three end")

    def test_rejects_xml_with_external_entity(self):
        raw_xml = (
            b'<!DOCTYPE root [<!ENTITY external SYSTEM "file:///secret.txt">]>'
            b"<root>&external;</root>"
        )

        with self.assertRaisesRegex(ValueError, "XML"):
            extract_xml_text(raw_xml)

    def test_rejects_malformed_xml(self):
        with self.assertRaisesRegex(ValueError, "XML"):
            extract_xml_text(b"<root><child></root>")

    def test_rejects_unknown_xml_encoding(self):
        with self.assertRaisesRegex(ValueError, "XML"):
            extract_xml_text(b'<?xml version="1.0" encoding="bogus"?><root>Text</root>')

    def test_extracts_epub_chapters_in_declared_spine_order(self):
        book = epub.EpubBook()
        book.set_identifier("text-extractor-test")
        book.set_title("Text extractor test")
        book.set_language("en")

        inserted_first = epub.EpubHtml(title="Inserted first", file_name="first.xhtml")
        inserted_first.content = b"<html><body><p>Inserted first</p></body></html>"
        inserted_second = epub.EpubHtml(title="Inserted second", file_name="second.xhtml")
        inserted_second.content = b"<html><body><p>Inserted second</p></body></html>"
        book.add_item(epub.EpubNcx())
        book.add_item(inserted_first)
        book.add_item(inserted_second)
        book.spine = [inserted_second, inserted_first]

        epub_bytes = io.BytesIO()
        epub.write_epub(epub_bytes, book)

        self.assertEqual(
            extract_epub_text(epub_bytes.getvalue()),
            "Inserted second Inserted first",
        )

    def test_skips_scripts_and_styles_in_epub_chapters(self):
        raw_epub = _epub_with_chapter(
            b"<html><body><p>Before</p><script>hidden()</script>"
            b"<style>body { color: red }</style><p>After</p></body></html>"
        )
        self.assertEqual(extract_epub_text(raw_epub), "Before After")

    def test_rejects_epub_without_readable_text(self):
        raw_epub = _epub_with_chapter(
            b"<html><body><script>hidden()</script><style>p {}</style></body></html>"
        )
        with self.assertRaisesRegex(ValueError, "EPUB"):
            extract_epub_text(raw_epub)

    def test_rejects_malformed_epub(self):
        with self.assertRaisesRegex(ValueError, "EPUB"):
            extract_epub_text(b"not an EPUB archive")

    def test_reports_epub_reader_errors_clearly(self):
        raw_epub = _epub_with_chapter(
            b"<html><body><p>Chapter</p></body></html>", include_ncx=False
        )
        with self.assertRaisesRegex(ValueError, "NCX"):
            extract_epub_text(raw_epub)

    def test_rejects_empty_html(self):
        with self.assertRaisesRegex(ValueError, "HTML"):
            extract_html_text(b"<html><body><script>hidden</script></body></html>")

    def test_rejects_empty_xml(self):
        with self.assertRaisesRegex(ValueError, "XML"):
            extract_xml_text(b"<root>  <child />  </root>")


if __name__ == "__main__":
    unittest.main()
