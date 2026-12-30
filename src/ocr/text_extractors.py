"""Extract readable text directly from HTML, XML, and EPUB uploads."""

from html.parser import HTMLParser
from io import BytesIO

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
from ebooklib import ITEM_DOCUMENT, epub


class _VisibleHTMLTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._ignored_tags: list[str] = []
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._ignored_tags.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if self._ignored_tags and tag == self._ignored_tags[-1]:
            self._ignored_tags.pop()

    def handle_data(self, data: str) -> None:
        if not self._ignored_tags:
            text = data.strip()
            if text:
                self._text.append(text)

    def get_text(self) -> str:
        return " ".join(self._text)


def _parse_html_text(raw_bytes: bytes) -> str:
    try:
        html = raw_bytes.decode("utf-8-sig")
        parser = _VisibleHTMLTextParser()
        parser.feed(html)
        parser.close()
    except (ValueError, AssertionError) as exc:
        # HTMLParser raises AssertionError for malformed marked sections.
        raise ValueError(f"Invalid HTML content: {exc}") from exc
    return parser.get_text()


def extract_html_text(raw_bytes: bytes) -> str:
    text = _parse_html_text(raw_bytes)
    if not text:
        raise ValueError("HTML content contains no visible text")
    return text


def extract_xml_text(raw_bytes: bytes) -> str:
    try:
        root = ElementTree.fromstring(raw_bytes)
    except (DefusedXmlException, ElementTree.ParseError, LookupError, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid XML content: {exc}") from exc

    text = " ".join(part.strip() for part in root.itertext() if part.strip())
    if not text:
        raise ValueError("XML content contains no text")
    return text


def extract_epub_text(raw_bytes: bytes) -> str:
    if not raw_bytes:
        raise ValueError("EPUB content is empty")

    try:
        with BytesIO(raw_bytes) as stream:
            book = epub.read_epub(stream)
    except Exception as exc:
        if isinstance(exc, epub.EpubException) and "ncx" in exc.msg.lower():
            raise ValueError("Invalid EPUB content: missing NCX table of contents") from exc
        raise ValueError(f"Invalid EPUB content: {exc}") from exc

    chapters = []
    for item_id, _linear in book.spine:
        item = book.get_item_with_id(item_id)
        if item is None:
            raise ValueError(f"EPUB spine item {item_id!r} is missing")
        if item.get_type() == ITEM_DOCUMENT:
            chapter_text = _parse_html_text(item.get_content())
            if chapter_text:
                chapters.append(chapter_text)

    text = " ".join(chapters)
    if not text:
        raise ValueError("EPUB content contains no chapter text")
    return text
