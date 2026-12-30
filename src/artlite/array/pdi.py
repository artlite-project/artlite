"""The CDO of an array's configuration and the PDI container around it: what the firmware configures a partition from.

**CDO** (version 2): five header words (4, "CDO", version, length, checksum), then commands ``length << 16 | id``
(length 255: a second word holds it). NOPs before a block write bring its data's position in the CDO and its address to
the same offset in 16 bytes, which the firmware's DMA copies it by. A block write of one word is a plain write.

**PDI**: a fixed header of 336 bytes (boot header, image header table, one image header, one partition header, each
with its checksum) and one partition, the CDO, padded to 16 bytes. Only the partition's length and checksum differ
between designs.
"""

from __future__ import annotations

import struct

import numpy as np

from .ops import Block, Mask, Op, Write

_NOP, _MASK_WRITE, _WRITE, _DMA_WRITE = 0x111, 0x102, 0x103, 0x105
_IDENT, _VERSION = 0x004F4443, 0x00000200
_HEADER = 5  # (words)
_IDCODE = 0x14CA8093  # (NPU2)
_IMAGE_ID = 0x1C000000
_DATA = 0x150  # (the partition's offset)


def _checksum(words: list[int]) -> int:
    return ~sum(words) & 0xFFFFFFFF


def _header(words: int) -> list[int]:
    """The header of a CDO of ``words`` words after it."""
    head = [4, _IDENT, _VERSION, words]
    return [*head, _checksum(head)]


def _nop(words: int) -> list[int]:
    """A NOP taking ``words`` words."""
    return [(words - 1) << 16 | _NOP, *([0] * (words - 1))]


def cdo(ops: list[Op]) -> bytes:
    """The CDO of a configuration (``Write``, ``Block`` and ``Mask`` operations)."""
    words = _nop(1)  # (a CDO has at least a command)
    chunks: list[list[int] | np.ndarray] = [words]
    pos = _HEADER + 1  # the next word's position
    for op in ops:
        if isinstance(op, Write):
            words += (2 << 16 | _WRITE, op.address, op.value)
            pos += 3
        elif isinstance(op, Mask):
            words += (3 << 16 | _MASK_WRITE, op.address, op.mask, op.value)
            pos += 4
        elif isinstance(op, Block):
            data, count = np.asarray(op.words, np.uint32), len(op.words) + 2
            if count <= 3:
                words += [w for i, value in enumerate(data.tolist()) for w in (2 << 16 | _WRITE, op.address + 4 * i, value)]
                pos += 3 * len(data)
                continue
            head = [count << 16 | _DMA_WRITE] if count < 255 else [255 << 16 | _DMA_WRITE, count]
            head += [0, op.address]
            pad = ((op.address >> 2) - pos - len(head)) % 4
            words += [*(_nop(pad) if pad else ()), *head]
            words = []
            chunks += [data, words]
            pos += pad + len(head) + len(data)
        else:
            raise NotImplementedError(f"CDO: {op}")
    body = b"".join(np.asarray(chunk, "<u4").tobytes() for chunk in chunks)
    return struct.pack("<5I", *_header(len(body) // 4)) + body


def decode_cdo(data: bytes) -> list[Op]:
    """The operations of a CDO (NOPs dropped; a block write's words as a uint32 array)."""
    w = np.frombuffer(data, "<u4")
    v = w.tolist()
    if v[:3] != [4, _IDENT, _VERSION] or v[4] != _checksum(v[:4]) or len(v) != 5 + v[3]:
        raise ValueError("not a CDO of version 2")
    out: list[Op] = []
    p = 5
    while p < len(v):
        command, n = v[p] & 0xFFFF, v[p] >> 16
        p += 1
        if n == 255:
            n = v[p]
            p += 1
        if command == _WRITE and n == 2:
            out.append(Write(v[p], v[p + 1]))
        elif command == _MASK_WRITE and n == 3:
            out.append(Mask(v[p], v[p + 2], v[p + 1]))
        elif command == _DMA_WRITE and n > 2 and v[p] == 0:
            out.append(Block(v[p + 1], w[p + 2:p + n].astype(np.uint32)))
        elif command != _NOP:
            raise NotImplementedError(f"CDO: command {command:#x} of {n} words at word {p - 1}")
        p += n
    return out


def pdi(data: bytes, *, name: str = "aie_image", image_id: int = _IMAGE_ID, idcode: int = _IDCODE) -> bytes:
    """The PDI that holds the CDO ``data``."""
    if len(data) % 4 or len(name) > 15:
        raise ValueError("a CDO is whole words, an image's name at most 15 characters")
    length = len(data) // 4
    data += bytes(-len(data) % 16)
    words = len(data) // 4  # (with the padding)

    def sealed(head: list[int], size: int) -> list[int]:
        """A header of ``size`` words: ``head``, zeros, the checksum."""
        out = head + [0] * (size - 1 - len(head))
        return [*out, _checksum(out)]

    boot = [0x000000DD, 0x11223344, 0x55667788, 0x99AABBCC]
    # The image header table: version, one image (its header at word 0x24), one partition (its header at word 0x34),
    # idcode, "PPDI", the header sizes , the meta header's words, extended id code 1.
    table = [0x00040000, 1, 0x24, 1, 0x34, 0, idcode, 0, 0, 0, 0x50504449, 0x00201020, 0x30, 0, 0, 0, 0, 1]
    # The image header: its first partition header, one partition, the name, the image id.
    text = struct.unpack("<4I", name.encode().ljust(16, b"\0"))
    image = [0x34, 1, 0, 0, *text, image_id, 0, 0, 0, 0, 0, 0xFFFFFFFF]
    # The partition header: its lengths (padded, the CDO's own, total), no next one, no execution address, no load
    # address, the data's offset (in words), attributes (a CDO), one section.
    part = [words, length, words, 0, 0, 0, 0xFFFFFFFF, 0xFFFFFFFF, _DATA // 4, 0x02000006, 1]
    head = boot + sealed(table, 32) + sealed(image, 16) + sealed(part, 32)
    return struct.pack(f"<{len(head)}I", *head) + data


def empty(number: int = 1) -> bytes:
    """The PDI that configures nothing: loading it only resets the array. A fused program alternates between two of
    them, under two ids (``number``), which are the same bytes."""
    return pdi(cdo([]))


def pdi_cdo(data: bytes) -> bytes:
    """The CDO of a PDI of ``pdi``'s form (without the padding)."""
    offset, words = struct.unpack_from("<I", data, 0xF0)[0] * 4, struct.unpack_from("<I", data, 0xD0)[0]
    length = struct.unpack_from("<I", data, offset + 12)[0] + 5
    if offset != _DATA or length > words or len(data) != offset + 4 * words:
        raise NotImplementedError("a PDI of another form")
    return data[offset:offset + 4 * length]
