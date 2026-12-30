from __future__ import annotations

import struct
import unittest
from unittest.mock import patch

from src.ocr.preprocess import InvalidDocumentError, prepare_document


def _book(
    *blocks: bytes,
    compression: int = 1,
    length: int | None = None,
    encoding: int = 65001,
    encryption: int = 0,
    flags: int = 0,
) -> bytes:
    """Create a Palm database with a MOBI header, text blocks and a non-text record."""
    header = bytearray(244)
    if length is None:
        length = sum(map(len, blocks))
    struct.pack_into(">H2xIHHH", header, 0, compression, length, len(blocks), 4096, encryption)
    struct.pack_into(">4sIIIII", header, 16, b"MOBI", 228, 2, encoding, 42, 6)
    struct.pack_into(">I", header, 240, flags)
    records = [header, *blocks, b"ignore image data"]
    directory = bytearray(78 + 8 * len(records) + 2)
    struct.pack_into(">8s8xH", directory, 60, b"BOOKMOBI", len(records))
    offset = len(directory)
    for index, record in enumerate(records):
        struct.pack_into(">II", directory, 78 + 8 * index, offset, index)
        offset += len(record)
    return bytes(directory) + b"".join(records)


@patch("src.ocr.converters.find_converter", return_value=None)
class LocalMobiTests(unittest.TestCase):
    def test_reads_split_utf8_and_discards_record_metadata(self, _find):
        raw = _book(b"<p>caf\xc3\xa9\x01idx\x84", b"\xa9</p>\x00idx\x84", flags=3, length=12)
        doc = prepare_document(file_name="Book.MOBI", file_bytes=raw)
        self.assertEqual(doc.plain_text, "café")
        self.assertEqual(doc.raw_bytes, raw)
        self.assertEqual(doc.extension, ".mobi")

    def test_reads_palmdoc_literals_spaces_and_overlapping_copies(self, _find):
        raw = _book(b"<p>abc\x80\x1b\xf8\x01\xe9</p>", compression=2, length=19, encoding=1252)
        doc = prepare_document(file_name="book.mobi", file_bytes=raw)
        self.assertEqual(doc.plain_text, "abcabcabc xé")

    def test_protected_unsupported_and_malformed_content(self, _find):
        for raw, message in (
            (_book(b"secret", encryption=2), "unprotected"),
            (_book(b"huff", compression=17480), "Calibre"),
            (b"unrelated", "MOBI"),
            (_book(b"\x80\x08", compression=2), "MOBI"),
            (_book(b"\x07ab", compression=2), "MOBI"),
            (_book(b"bad\xff", flags=2), "MOBI"),
            (_book(b"text", length=30), "MOBI"),
            (_book(b"x" * 4097), "MOBI"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(InvalidDocumentError, message):
                prepare_document(file_name="bad.mobi", file_bytes=raw)
