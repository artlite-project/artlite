"""The operations of the NPU's control programs and their transaction encoding.

A configuration (``config``), a runtime sequence (``sequence``) and a library's main program are lists of ``Op``. Addresses are
absolute: column << 25 | row << 20 | register.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

HEADER = (0x06040100, 0x00000108)  # (version 0.1, 4 rows of cores of 6, NPU2; 8 columns, 1 row of memory tiles)


class Write(NamedTuple):
    """A register write."""

    address: int
    value: int


class Block(NamedTuple):
    """Writes of consecutive registers or memory words."""

    address: int
    words: np.ndarray  # (uint32)


class Mask(NamedTuple):
    """The bits ``mask`` of a register set to ``value``'s."""

    address: int
    value: int
    mask: int


class Poll(NamedTuple):
    """A wait until register & ``mask`` == ``value``."""

    address: int
    value: int
    mask: int


class Sync(NamedTuple):
    """A wait for a task-complete token of a DMA channel (``direction``: 1 from memory to stream)."""

    column: int
    row: int
    direction: int
    channel: int


class Patch(NamedTuple):
    """The address words of a shim BD at ``address``: the host argument's address + ``offset`` (bytes)."""

    address: int
    argument: int
    offset: int


class Update(NamedTuple):
    """A register, or a BD's address words, += the scratchpad parameter ``index``, by ``func``: UPDATE_INCR a word + ``factor``,
    UPDATE_MUL an address, the parameter times ``factor``."""

    address: int
    index: int
    func: int
    factor: int


class LoadPdi(NamedTuple):
    id: int


class Scratchpad(NamedTuple):
    """The parameters' scratchpad, of ``nbytes``."""

    nbytes: int


type Op = Write | Block | Mask | Poll | Sync | Patch | Update | LoadPdi | Scratchpad
UPDATE_MUL, UPDATE_INCR = 0, 1


def address(col: int, row: int, register: int) -> int:
    return col << 25 | row << 20 | register


def encode(op: Op) -> list[int]:
    """The words of an operation, a block write's without its data."""
    match op:
        case Write(at, value):
            return [0, 0, at, 0, value, 0x18]
        case Block(at, words):
            return [1, 0, at, 16 + 4 * len(words)]
        case Mask(at, value, mask):
            return [3, 0, at, 0, value, mask, 0x1C]
        case Poll(at, value, mask):
            return [4, 0, at, 0, value, mask, 0x1C]
        case Sync(col, row, direction, channel):
            return [0x80, 0x10, col << 16 | row << 8 | direction, channel << 24 | 1 << 16 | 1 << 8]  # (one column and row)
        case Patch(at, argument, offset):
            return [0x81, 0x30, 0, 0, 0, 0, at, 0, argument, 0, offset & 0xFFFFFFFF, offset >> 32]
        case Update(at, index, func, factor):
            return [12 | index << 8 | func << 16, factor, at]
        case LoadPdi(number):
            return [8 | number << 16, 0, 0, 0]
        case Scratchpad(nbytes):
            return [10, nbytes, 0, 0]


def transaction(ops: list[Op]) -> np.ndarray:
    """The transaction of ``ops`` (uint32 words, its header first)."""
    parts = []
    for op in ops:
        parts.append(np.array(encode(op), np.uint32))
        if isinstance(op, Block):
            parts.append(np.asarray(op.words, np.uint32))
    body = np.concatenate(parts) if parts else np.empty(0, np.uint32)
    return np.concatenate([np.array([*HEADER, len(ops), 16 + 4 * len(body)], np.uint32), body])


def decode(words: np.ndarray) -> list[Op]:
    """The operations of a transaction (its header first)."""
    w = np.asarray(words, np.uint32)
    out: list[Op] = []
    v, p = w.tolist(), 4
    while p < len(v):
        op = v[p] & 0xFF
        if op == 0:
            out.append(Write(v[p + 2], v[p + 4]))
            p += 6
        elif op == 1:
            n = v[p + 3] // 4
            out.append(Block(v[p + 2], w[p + 4:p + n]))
            p += n
        elif op in (3, 4):
            out.append((Mask if op == 3 else Poll)(v[p + 2], v[p + 4], v[p + 5]))
            p += 7
        elif op == 0x80:
            a, b = v[p + 2], v[p + 3]
            if b >> 8 & 0xFFFF != 0x101:
                raise NotImplementedError(f"a sync of several tiles at word {p}")
            out.append(Sync(a >> 16 & 255, a >> 8 & 255, a & 255, b >> 24))
            p += v[p + 1] // 4
        elif op == 0x81:
            out.append(Patch(v[p + 6], v[p + 8], v[p + 10] | v[p + 11] << 32))
            p += v[p + 1] // 4
        elif op == 12:
            out.append(Update(v[p + 2], v[p] >> 8 & 255, v[p] >> 16 & 255, v[p + 1]))
            p += 3
        elif op == 8:
            out.append(LoadPdi(v[p] >> 16))
            p += 4
        elif op == 10:
            out.append(Scratchpad(v[p + 1]))
            p += 4
        else:
            raise ValueError(f"operation {op:#x} at word {p}")
    return out
