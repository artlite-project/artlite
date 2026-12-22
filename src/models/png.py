"""PNG files of RGB images (the image pipelines': Stable Diffusion 1.5's, MOSS-Image's), written without an imaging
library: 8-bit truecolor, every row unfiltered, one zlib-compressed IDAT chunk. Text chunks before it (``text``:
keyword to text, such as ``infotext``'s "parameters") are uncompressed: ``tEXt`` where Latin-1 holds the text, else
``iTXt`` (UTF-8), as Pillow writes them."""

import struct
import zlib
from collections.abc import Mapping

import numpy as np

SIGNATURE = b"\x89PNG\r\n\x1a\n"


def chunk(tag: bytes, data: bytes) -> bytes:
    """A PNG chunk: length, tag, data, CRC-32 of tag and data."""
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))


def text_chunk(keyword: str, text: str) -> bytes:
    """A text chunk of ``keyword`` (1 to 79 Latin-1 characters)."""
    key = keyword.encode("latin-1")
    try:
        return chunk(b"tEXt", key + b"\0" + text.encode("latin-1"))
    except UnicodeEncodeError:  # (iTXt: uncompressed, an empty language tag and translated keyword)
        return chunk(b"iTXt", key + b"\0\0\0\0\0" + text.encode("utf-8"))


def encode_png(rgb: np.ndarray, *, text: Mapping[str, str] | None = None) -> bytes:
    """The PNG file of an image (H, W, 3) uint8, with a text chunk for each entry of ``text``."""
    h, w, c = rgb.shape
    if c != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"an (H, W, 3) uint8 image expected, not {rgb.shape} {rgb.dtype}")
    rows = np.concatenate([np.zeros((h, 1), np.uint8), np.ascontiguousarray(rgb).reshape(h, w * 3)], axis=1)
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)  # 8 bits per sample, truecolor, deflate, no filter, no interlace
    texts = b"".join(text_chunk(k, v) for k, v in (text or {}).items())
    return (SIGNATURE + chunk(b"IHDR", header) + texts + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
            + chunk(b"IEND", b""))


def write_png(path: str, rgb: np.ndarray, *, text: Mapping[str, str] | None = None) -> None:
    """Write an image (H, W, 3) uint8 to a PNG file (``encode_png``)."""
    data = encode_png(rgb, text=text)
    with open(path, "wb") as f:
        f.write(data)
