"""Configurations without the writes of values their registers already hold (``trim``), for the program assembler.

The registers tracked (``_ranges``): every tile's stream switch port configurations and slave slots, the shim's stream
mux and demux, and its DMA BDs. The configurations' control packets write none of them (``ctrlpkt``), and the hardware
changes none of them but a shim BD's Iteration_Current, which advances where its Iteration_Wrap is set (that word is then
unknown). The array reset leaves every port and slot 0. ``known`` holds what a configuration leaves in them from its own
writes alone; the RunOps after it make the registers their design writes unknown (``Assembler``), and every register
where a TileControl master port is enabled while they run (``controls``): control packets then write registers, unseen
by the transaction (the MoE prefill's work lists, ``moe.ctl``, write their shim BDs and queues; a trim that assumed the
loader's BDs held hung the next configuration's packet stream).

``trim`` drops a write of the value its register holds, turns a maskwrite of a known register into the write of the
value it leaves or drops it, and cuts a blockwrite to its words from the first to the last that changes. In a
configuration the firmware takes ~0.06 us an operation, a write or a short blockwrite alike (a word more costs next to
nothing), and ~0.13 us a maskwrite. A quiet configuration (``Quiet``) writes each loaded tile's whole master range for
the loader's route, the quiescing packets' shim BDs (the same words each time) and the design's port ranges, most of
which the previous configuration left as they are: Qwen4's 256-token chunk writes ~2.0 M port words, of which ~0.68 M
change a value; Qwen3.5 9B's 256-token chunk goes from 176.2 to 174.0 ms.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from ... import txn
from ...npu_regs import SHIM_MUX, tile_map

TILE_REGS = 512  # (tracked registers a tile: an index's low bits)
N_REGS = 8 * 8 * TILE_REGS  # (an index: (column x 8 + row) x TILE_REGS + the register's place in its tile's ranges)
UNKNOWN = -1
_BD_END = txn.SHIM_BD0 + 16 * txn.BD_BYTES
_ITERATION_WORD = 6  # (a shim BD's word with Iteration_Current 31:26 and Iteration_Wrap 25:20)


@functools.cache
def _ranges(kind: int) -> tuple[tuple[int, int, bool], ...]:
    """A tile kind's tracked register ranges (row kind 0 shim, 1 memory tile, 2 core): (first, end, whether the array
    reset zeroes it)."""
    t = tile_map(kind)
    (m0, m1), (s0, s1) = t.ports
    out = [(m0, m1, True), (s0, s1, True), (t.slot0, t.slot0 + 4 * (s1 - s0), True)]  # (4 slots a slave port)
    if kind == 0:
        out += [(SHIM_MUX, SHIM_MUX + 8, False), (txn.SHIM_BD0, _BD_END, False)]
    return tuple(out)


@functools.cache
def _table(kind: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A tile kind's registers (by word: offset / 4) -> place in its tracked ranges (-1: not tracked); per place,
    whether the array reset zeroes it and whether it is a shim BD's iteration word."""
    ranges = _ranges(kind)
    table = np.full(max(e for _, e, _ in ranges) // 4, -1, np.int64)
    zero, iteration = [], []
    for a, e, z in ranges:
        table[a // 4:e // 4] = np.arange(len(zero), len(zero) + (e - a) // 4)
        zero += [z] * ((e - a) // 4)
        iteration += [kind == 0 and a == txn.SHIM_BD0 and (r - a) // 4 % (txn.BD_BYTES // 4) == _ITERATION_WORD
                      for r in range(a, e, 4)]
    assert len(zero) <= TILE_REGS
    return table, np.array(zero, bool), np.array(iteration, bool)


def index(regs: np.ndarray) -> np.ndarray:
    """The tracked index of each register address (-1: not tracked)."""
    regs = np.asarray(regs, np.int64)
    col, row, off = regs >> 25 & 0x7F, regs >> 20 & 0x1F, regs & 0xFFFFF
    out = np.full(regs.shape, -1, np.int64)
    for kind in (0, 1, 2):
        sel = np.minimum(row, 2) == kind
        if sel.any():
            table = _table(kind)[0]
            w = off[sel] >> 2
            local = np.where(w < len(table), table[np.minimum(w, len(table) - 1)], -1)
            out[sel] = np.where(local >= 0, (col[sel] * 8 + row[sel]) * TILE_REGS + local, -1)
    return out


@functools.cache
def _flags() -> tuple[np.ndarray, np.ndarray]:
    """Per index: whether the array reset zeroes it, whether it is a shim BD's iteration word."""
    zero, iteration = np.zeros(N_REGS, bool), np.zeros(N_REGS, bool)
    for t in range(N_REGS // TILE_REGS):
        _, z, it = _table(min(t % 8, 2))
        zero[t * TILE_REGS:t * TILE_REGS + len(z)] = z
        iteration[t * TILE_REGS:t * TILE_REGS + len(it)] = it
    return zero, iteration


@functools.cache
def reset() -> np.ndarray:
    """What the tracked registers hold after the array reset (``trim``'s ``known``; read-only)."""
    out = np.where(_flags()[0], 0, UNKNOWN)
    out.setflags(write=False)
    return out


@functools.cache
def unknown() -> np.ndarray:
    """Nothing known (read-only)."""
    out = np.full(N_REGS, UNKNOWN, np.int64)
    out.setflags(write=False)
    return out


@functools.cache
def _controls() -> np.ndarray:
    """The tracked index of each tile's TileControl master port."""
    tiles = np.arange(N_REGS // TILE_REGS)
    regs = [txn.tile_address(int(t) // 8, int(t) % 8, tile_map(min(int(t) % 8, 2)).tile_ctrl_master) for t in tiles]
    return index(np.array(regs, np.int64))


@functools.cache
def _is_control() -> np.ndarray:
    """Per tracked index, and False at the end for -1 (not tracked): whether it is a TileControl master port."""
    out = np.zeros(N_REGS + 1, bool)
    c = _controls()
    out[c[c >= 0]] = True
    return out


def _targets(words: np.ndarray, codes: tuple[int, ...],
             ops: list[tuple[int, int]] | None) -> tuple[np.ndarray, np.ndarray]:
    """Per word that the operations of ``codes`` in a transaction body (no header; ``ops``: its ``txn.op_offsets``, if
    known) write: its tracked index (-1: not tracked) and the place of its value in ``words`` (a maskwrite's value; an
    update writes none of the body's)."""
    w = np.asarray(words, np.uint32)
    at = np.array([p for p, op in (txn.op_offsets(w) if ops is None else ops) if op in codes], np.int64)
    if not at.size:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    n = np.where(w[at] & 0xFF == txn.OP_BLOCKWRITE, (w[at + 3].astype(np.int64) >> 2) - 4, 1)
    k = np.repeat(np.arange(at.size), n)
    j = np.arange(k.size) - (np.cumsum(n) - n)[k]
    return index(w[at + 2].astype(np.int64)[k] + 4 * j), at[k] + 4 + j


def controls(words: np.ndarray, values: np.ndarray | None = None, ops: list[tuple[int, int]] | None = None) -> bool:
    """Whether a TileControl master port is enabled: by a write of a transaction body (no header; ``ops``: its
    ``txn.op_offsets``, if known), or in ``values`` (per tracked index, what a configuration leaves: ``left``)."""
    if values is not None and (np.maximum(values[_controls()], 0) >> 31 & 1).any():
        return True
    idx, pos = _targets(words, (txn.OP_WRITE, txn.OP_BLOCKWRITE, txn.OP_MASKWRITE), ops)
    return bool((np.asarray(words, np.int64)[pos[_is_control()[idx]]] >> 31 & 1).any())


def writes(words: np.ndarray, ops: list[tuple[int, int]] | None = None) -> np.ndarray:
    """The tracked indices a transaction body (no header; ``ops``: its ``txn.op_offsets``, if known) writes or
    updates."""
    idx, _ = _targets(words, (txn.OP_WRITE, txn.OP_BLOCKWRITE, txn.OP_MASKWRITE, txn.OP_UPDATE), ops)
    return np.unique(idx[idx >= 0])


@dataclass(eq=False)
class Parsed:
    """A configuration's operations for ``trim``, in order (``steps``: a span of untracked operations (first word, end,
    operation count) or a tracked operation's number); per tracked operation its first register, opcode and words
    (from, to); per word of them (a write32's or blockwrite's words, a maskwrite's value) its operation, index (-1:
    not tracked), value, place in the configuration, the previous write of its register (-1: none) and whether it is
    its register's last."""

    steps: list[tuple[int, int, int] | int]
    regs: list[int]
    kinds: list[int]
    spans: list[tuple[int, int]]
    op: np.ndarray
    idx: np.ndarray
    val: np.ndarray
    pos: np.ndarray
    prev: np.ndarray
    last: np.ndarray


def parse(cfg: np.ndarray) -> Parsed:
    """A configuration (words 0 .. 3: its PDI load) for ``trim``."""
    ops = txn.op_offsets(cfg[4:])
    at = np.array([p for p, _ in ops], np.int64) + 4
    code = np.array([op for _, op in ops], np.int64)
    end = np.append(at[1:], len(cfg))
    write = np.isin(code, (txn.OP_WRITE, txn.OP_BLOCKWRITE, txn.OP_MASKWRITE))
    n = np.where(code == txn.OP_BLOCKWRITE, end - at - 4, 1) * write
    first = np.cumsum(n) - n  # (each operation's first word among all writes' words)
    k = np.repeat(np.arange(len(ops)), n)
    pos = at[k] + 4 + np.arange(len(k)) - first[k]
    idx = index(cfg[at[k] + 2].astype(np.int64) + 4 * (pos - at[k] - 4))
    tracked = np.zeros(len(ops), bool)
    np.logical_or.at(tracked, k, idx >= 0)
    steps: list[tuple[int, int, int] | int] = []
    regs, kinds, spans = [], [], []
    words = 0
    for i, (p, e, t) in enumerate(zip(at.tolist(), end.tolist(), tracked.tolist())):
        if t:
            steps.append(len(kinds))
            regs.append(int(cfg[p + 2]))
            kinds.append(int(code[i]))
            spans.append((words, words + int(n[i])))
            words += int(n[i])
        elif steps and isinstance(steps[-1], tuple) and steps[-1][1] == p:
            steps[-1] = (steps[-1][0], e, steps[-1][2] + 1)
        else:
            steps.append((p, e, 1))
    sel = tracked[k]
    idx, pos = idx[sel], pos[sel]
    op_of = np.repeat(np.arange(len(kinds)), [b - a for a, b in spans]) if spans else np.zeros(0, np.int64)
    order = np.argsort(idx, kind="stable")
    same = np.zeros(len(idx), bool)
    same[1:] = idx[order[1:]] == idx[order[:-1]]
    same[1:] &= idx[order[1:]] >= 0
    prev = np.full(len(idx), -1, np.int64)
    prev[order[same]] = order[np.flatnonzero(same) - 1]
    last = idx >= 0
    last[order[np.flatnonzero(same) - 1]] = False
    return Parsed(steps, regs, kinds, spans, op_of, idx, cfg[pos].astype(np.int64), pos, prev, last)


def _apply(cfg: np.ndarray, pr: Parsed, known: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per tracked word of ``pr``, the value it writes (a maskwrite's: the value it leaves, ``UNKNOWN`` on an unknown
    one) and what its register held before it; what the tracked registers hold after the configuration."""
    idx, prev = pr.idx, pr.prev
    tracked = idx >= 0
    val = pr.val.copy()
    after = np.where(_flags()[1][np.maximum(idx, 0)] & tracked & (val >> 20 & 0x3F != 0), UNKNOWN, val)
    held = np.where(prev >= 0, after[np.maximum(prev, 0)], known[np.maximum(idx, 0)])
    for k in (k for k, op in enumerate(pr.kinds) if op == txn.OP_MASKWRITE):  # (in order: on what it held)
        j = pr.spans[k][0]
        v, m = int(cfg[pr.pos[j]]), int(cfg[pr.pos[j] + 1])
        old = int(held[j])
        val[j] = after[j] = UNKNOWN if old < 0 else (old & ~m) | (v & m)
        held[prev == j] = after[j]
    out = known.copy()
    out[idx[pr.last]] = after[pr.last]
    return val, held, out


def left(cfg: np.ndarray, parsed: Parsed, known: np.ndarray) -> np.ndarray:
    """What the tracked registers hold after a configuration (``parsed``: ``parse`` of it) on ``known`` (per tracked
    index, ``UNKNOWN``: not known)."""
    return _apply(cfg, parsed, known)[2]


def trim(cfg: np.ndarray, parsed: Parsed, known: np.ndarray) -> tuple[np.ndarray, int]:
    """A configuration (words 0 .. 3: its PDI load; ``parsed``: ``parse`` of it) without the writes of values
    ``known`` (per tracked index, ``UNKNOWN``: not known) says the registers hold: its words and operation count."""
    pr = parsed
    val, held, _ = _apply(cfg, pr, known)
    keep = (pr.idx < 0) | (held < 0) | (held != val)
    # (per operation, the words from its first kept one to its last)
    kept = np.flatnonzero(keep)
    brk = np.ones(len(kept), bool)
    brk[1:] = pr.op[kept[1:]] != pr.op[kept[:-1]]
    first = np.flatnonzero(brk)
    runs: dict[int, list[tuple[int, int]]] = {}
    for a, b in zip(kept[first].tolist(), kept[np.append(first[1:] - 1, len(kept) - 1)].tolist()):
        runs.setdefault(int(pr.op[a]), []).append((a, b))
    parts, n_ops = [cfg[:4]], 1
    for s in pr.steps:
        if isinstance(s, tuple):
            parts.append(cfg[s[0]:s[1]])
            n_ops += s[2]
            continue
        f0 = pr.spans[s][0]
        for a, b in runs.get(s, ()):
            reg = pr.regs[s] + 4 * (a - f0)
            if pr.kinds[s] == txn.OP_MASKWRITE and val[a] < 0:  # (on an unknown value: as it is)
                parts.append(cfg[pr.pos[a] - 4:pr.pos[a] + 3])
            elif a == b:
                parts.append(np.array([txn.OP_WRITE, 0, reg, 0, int(val[a]), 24], np.uint32))
            else:
                parts += [np.array([txn.OP_BLOCKWRITE, 0, reg, 4 * (5 + b - a)], np.uint32),
                          cfg[pr.pos[a]:pr.pos[b] + 1]]
            n_ops += 1
    return np.concatenate(parts), n_ops


def without(known: np.ndarray, idx: Iterable[int] | np.ndarray) -> np.ndarray:
    """``known`` with these indices unknown."""
    out = known.copy()
    out[np.asarray(idx, np.int64)] = UNKNOWN
    return out
