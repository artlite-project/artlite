"""The configuration a compiled design leaves in the shims and memory tiles: the register and memory writes of the CDO (the
configuration's commands) in its PDI."""

import struct

import numpy as np

from ..txn import address_row

_WRITE, _MASK_WRITE, _BLOCK_WRITE, _MASK_WRITE64, _WRITE64 = 3, 2, 5, 7, 8
_ROWS = 2  # (the rows below the cores')


class CdoError(RuntimeError):
    pass


def values(pdi: bytes) -> dict[int, int]:
    """Address -> the value the configuration ``pdi`` (``main.pdi``) leaves there, in the shims and memory tiles. A
    command is a word (its id in the low byte, its length in words in bits 16-23, 255: in the next word), then its
    words: an address (one word, or two: high, low), a mask before a masked write's value, a block's data."""
    at = pdi.find(b"CDO\0") - 4  # (the header, 5 words: its length, "CDO", the version, the words after it, a checksum)
    if at < 0:
        raise CdoError("no CDO in the PDI")
    n = struct.unpack_from("<I", pdi, at + 12)[0]
    words = np.frombuffer(pdi, np.uint32, count=n, offset=at + 20)
    w = memoryview(words)
    out: dict[int, int] = {}
    i = 0
    while i < n:
        command, size = w[i] & 0xFF, w[i] >> 16 & 0xFF
        i += 1
        if size == 0xFF:
            size, i = w[i], i + 1
        if command in (_WRITE, _MASK_WRITE):
            address, data = w[i], w[i + 1:i + size]
        elif command in (_BLOCK_WRITE, _MASK_WRITE64, _WRITE64):
            address, data = w[i] << 32 | w[i + 1], w[i + 2:i + size]
        else:  # (no-ops)
            i += size
            continue
        i += size
        if address_row(address) >= _ROWS:
            continue
        if command in (_MASK_WRITE, _MASK_WRITE64):
            mask, value = data
            out[address] = out.get(address, 0) & ~mask | value & mask
        else:
            out.update(zip(range(address, address + 4 * len(data), 4), data))
    return out
