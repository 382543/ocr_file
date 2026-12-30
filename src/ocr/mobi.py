"""Read the unprotected text records of classic MOBI books without Calibre.

Format references: https://wiki.mobileread.com/wiki/MOBI and
https://wiki.mobileread.com/wiki/PalmDOC
"""

from struct import unpack_from

_BLOCK_SIZE = 4096
_MAX_TEXT = 16 * 1024 * 1024
_INVALID = "Invalid MOBI content. Upload a valid, unprotected book."
_UNSUPPORTED = "This MOBI variant requires Calibre. Install Calibre or upload an EPUB."


def _strip_trailers(block: bytes, flags: int) -> bytes:
    end = len(block)
    # Each index entry ends with its own backward-readable variable-length size.
    for _ in range((flags >> 1).bit_count()):
        size = 0
        for i in range(min(4, end)):
            byte = block[end - 1 - i]
            size |= (byte & 0x7F) << (7 * i)
            if byte & 0x80:
                if not i + 1 <= size <= end:
                    raise ValueError(_INVALID)
                end -= size
                break
        else:
            raise ValueError(_INVALID)
    if flags & 1 and end:
        # A split UTF-8 character is repeated at the start of the next record.
        end -= 1 + (block[end - 1] & 3)
    if end <= 0:
        raise ValueError(_INVALID)
    return block[:end]


def _palmdoc(block: bytes) -> bytes:
    result = bytearray()
    i = 0
    while i < len(block):
        code = block[i]
        i += 1
        if 1 <= code <= 8:
            if i + code > len(block):
                raise ValueError(_INVALID)
            result.extend(block[i:i + code])
            i += code
        elif code < 128:
            result.append(code)
        elif code >= 192:
            result.extend((32, code ^ 128))
        else:
            if i >= len(block):
                raise ValueError(_INVALID)
            pair = ((code & 63) << 8) | block[i]
            i += 1
            distance = pair >> 3
            if not 1 <= distance <= len(result):
                raise ValueError(_INVALID)
            for _ in range(3 + (pair & 7)):
                result.append(result[-distance])
        if len(result) > _BLOCK_SIZE:
            raise ValueError(_INVALID)
    return bytes(result)


def read_mobi_html(raw: bytes) -> bytes:
    """Return UTF-8 markup from the text section only, without unpacking resources."""
    if len(raw) < 78 or raw[60:68] != b"BOOKMOBI":
        raise ValueError(_INVALID)
    count = unpack_from(">H", raw, 76)[0]
    table_end = 78 + 8 * count
    if count < 2 or table_end > len(raw):
        raise ValueError(_INVALID)
    offsets = [unpack_from(">I", raw, pos)[0] for pos in range(78, table_end, 8)]
    offsets.append(len(raw))
    if offsets[0] < table_end or any(a >= b for a, b in zip(offsets, offsets[1:])):
        raise ValueError(_INVALID)
    header = memoryview(raw)[offsets[0]:offsets[1]]
    if len(header) < 40 or header[16:20] != b"MOBI":
        raise ValueError(_INVALID)
    compression, length, blocks, encryption = unpack_from(">H2xIH2xH", header)
    if encryption:
        raise ValueError("Protected MOBI content. Upload an unprotected copy.")
    size, encoding, version = unpack_from(">I4xI4xI", header, 20)
    if not 24 <= size <= len(header) - 16 or not 1 <= blocks < count:
        raise ValueError(_INVALID)
    if not 0 < length <= blocks * _BLOCK_SIZE:
        raise ValueError(_INVALID)
    codec = {65001: "utf-8", 1252: "cp1252"}.get(encoding)
    if not codec or version > 6 or compression not in (1, 2) or length > _MAX_TEXT:
        raise ValueError(_UNSUPPORTED)

    flags = unpack_from(">I", header, 240)[0] if size >= 228 and version >= 5 else 0
    text = bytearray()
    for index in range(1, blocks + 1):
        block = _strip_trailers(raw[offsets[index]:offsets[index + 1]], flags)
        if compression == 2:
            block = _palmdoc(block)
        if len(block) > _BLOCK_SIZE or len(text) + len(block) > length:
            raise ValueError(_INVALID)
        text.extend(block)
    if len(text) != length:
        raise ValueError(_INVALID)
    try:
        return text.decode(codec).encode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(_INVALID) from exc
