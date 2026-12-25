"""The words of a dispatch's ops, built once per builder state and op and replayed at other addresses and BDs.

A model's program is the same few ops on every block, at the block's own weights: 268 ops of a 1024² MOSS-Image step, of
which 34 differ in more than addresses and the BDs' numbers, and at another prompt's length 6 to 12 (the attention of
another S; the GEMMs' tokens are the same rounded number). What an op adds to a transaction depends on the op, its
addresses and ``seq.DitSeq``'s state before it (the queues, the BDs' contents and last uses, the outputs' mode).
``DitSeq.state`` names a pool's BDs by their last use, so that a block finds the state the block before it found. An op
is issued once from a state with symbolic addresses (``SYMBOL``: base k at (k + 1) 2^40); its words are kept with their
places of addresses (base and offset) and BD numbers (the state's names), and with the state after it (``Piece``). In the
same state again they are copied with the addresses and BDs of the place: the words that issuing the op writes, bit for
bit, at a thirtieth of its time.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np

from .. import txn
from ..operators.design import COLS
from .seq import BD_NAMES

SYMBOL = 40  # (base k's symbolic address: k + 1 << SYMBOL; offsets below 2^SYMBOL, addresses below 2^48)
_PUSHES = {txn.tile_address(0, 1, txn.mem_queue(d, ch)) for d in (txn.S2MM, txn.MM2S) for ch in range(6)}
_SHIM_PUSHES = {txn.tile_address(0, 0, reg) for regs in txn.QUEUE.values() for reg in regs}


def symbols(n: int) -> range:
    """The symbolic addresses of n bases."""
    if n >= 1 << 48 - SYMBOL:
        raise ValueError(f"{n} addresses of an op: at most {(1 << 48 - SYMBOL) - 1}")
    return range(1 << SYMBOL, n + 1 << SYMBOL, 1 << SYMBOL)


@dataclass(frozen=True)
class Piece:
    """An op's words from one state to the next."""

    words: np.ndarray  # (its address words and BD numbers zero)
    starts: np.ndarray  # (its operations' first words)
    addr_at: np.ndarray  # (its shim BDs' address low words, the high ones next to them: base and offset)
    base: np.ndarray
    offset: np.ndarray
    bd_at: np.ndarray  # (its words with a BD's number: the number's unit in the word, the BD's name before the op)
    unit: np.ndarray
    name: np.ndarray
    flows: list[tuple[tuple, int]]  # (``DitSeq.flows``' and ``locks``' changes)
    locks: list[tuple[tuple[int, int], int]]
    after: int  # (the state's number after it, the names then: their names before)
    names: np.ndarray


def bd_words(words: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The words of operations that hold a memtile or shim BD's number: their index, the number's unit in the word, the
    BD (``seq.BD_NAMES`` a column, its shim BDs behind its memtile ones)."""
    op, addr = words[starts], words[starts + 2].astype(np.int64)
    col, tile = addr >> 25, addr & (1 << 25) - 1
    out: list[tuple[np.ndarray, int, np.ndarray]] = []
    # (BD writes: the register's address, and the next BD's number where the BD chains)
    for base, size, count, first, link, use, shift in (
            (txn.tile_address(0, 1, txn.MEM_BD0), 32, txn.MEM_BDS, 0, 5, 1 << 19, 20),
            (txn.tile_address(0, 0, txn.SHIM_BD0), txn.BD_BYTES, txn.SHIM_BDS, txn.MEM_BDS, 11, txn.BD_USE_NEXT, 27)):
        at = np.flatnonzero((op == txn.OP_BLOCKWRITE) & (tile >= base) & (tile < base + size * count))
        names = col[at] * BD_NAMES + first
        out.append((starts[at] + 2, size, names + (tile[at] - base) // size))
        w = words[starts[at] + link].astype(np.int64)
        on = np.flatnonzero(w & use)
        mask = 0x3F if first == 0 else 0xF
        out.append((starts[at][on] + link, 1 << shift, names[on] + (w[on] >> shift & mask)))
    for regs, first, mask in ((_PUSHES, 0, 0x3F), (_SHIM_PUSHES, txn.MEM_BDS, 0xF)):
        at = np.flatnonzero((op == txn.OP_WRITE) & np.isin(tile, list(regs)))
        out.append((starts[at] + 4, 1, col[at] * BD_NAMES + first + (words[starts[at] + 4] & mask)))
    return (np.concatenate([a for a, _, _ in out]), np.concatenate([np.full(len(a), u, np.int64) for a, u, _ in out]),
            np.concatenate([n for _, _, n in out]))


_LOCAL = np.tile(np.r_[np.arange(txn.MEM_BDS), np.arange(txn.SHIM_BDS)], COLS)  # (a BD's number in its tile)


class Pieces:
    """The pieces of a device's dispatches (``device.Dispatch``)."""

    LIMIT = 128 << 20  # (words' bytes above which a device starts anew: ``device.DitDevice.seq``)

    def __init__(self) -> None:
        self._numbers: dict[Hashable, int] = {}
        self._states: list[tuple[tuple, str | None, int]] = []
        self._pieces: dict[tuple[int, Hashable], Piece] = {}
        self.nbytes = 0  # (its pieces' words)

    def number(self, state: tuple[tuple, str | None, int]) -> int:
        """The state's number (``state``: its inverse)."""
        n = self._numbers.setdefault(state, len(self._states))
        if n == len(self._states):
            self._states.append(state)
        return n

    def state(self, number: int) -> tuple[tuple, str | None, int]:
        return self._states[number]

    def get(self, state: int, op: Hashable) -> Piece | None:
        return self._pieces.get((state, op))

    def keep(self, state: int, op: Hashable, taken: tuple[np.ndarray, np.ndarray], *, flows: list, locks: list,
             before: np.ndarray, after: int, names: np.ndarray) -> Piece:
        """The piece of an op issued at the symbolic addresses from ``state``: the operations ``taken`` from the
        transaction (``txn.Txn.take``), the BDs by name before it and after it (``DitSeq.state``)."""
        words, starts = taken
        addr_at, address = txn.shim_addresses(words, starts)
        base = (address >> SYMBOL) - 1
        assert len(base) == 0 or base.min() >= 0, "an address that is none of the op's"
        name_of = np.empty(len(before), np.int64)
        name_of[before] = np.arange(len(before))
        at, unit, bd = bd_words(words, starts)
        words[at] -= (unit * _LOCAL[bd]).astype(np.uint32)
        words[addr_at] = words[addr_at + 1] = 0
        p = Piece(words=words, starts=starts, addr_at=addr_at, base=base, offset=address & (1 << SYMBOL) - 1, bd_at=at,
                  unit=unit, name=name_of[bd], flows=flows, locks=locks, after=after, names=name_of[names])
        self._pieces[state, op] = p
        self.nbytes += words.nbytes
        return p


def replay(t: txn.Txn, p: Piece, *, bases: Sequence[int], bds: np.ndarray) -> np.ndarray:
    """The piece's operations at the op's addresses ``bases``, on the BDs ``bds`` (by name) of the state it starts from,
    onto the transaction; returns the BDs by name after it."""
    words = p.words.copy()
    words[p.bd_at] += (p.unit * _LOCAL[bds[p.name]]).astype(np.uint32)
    address = np.asarray(bases, np.int64)[p.base] + p.offset
    if ((address & 3 != 0) | (address >> 48 != 0)).any():
        raise txn.HardwareLimitError(f"shim BD addresses {address[address & 3 != 0][:3]}: words below 2^48")
    words[p.addr_at], words[p.addr_at + 1] = address & 0xFFFFFFFF, address >> 32
    t.put(words, p.starts)
    return bds[p.names]
