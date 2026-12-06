"""Host side of the decode overlay's GEMV phases (``decode.design``): the K groups of a phase, their
metadata and weight reads.

A phase is one region of the image (``image.Region``) against the inputs of S <= ``slots`` (the design's) slots. Its K
chunks run in groups of at most ``protocol.max_k_of(slots)`` elements (the x panels of a group live in the helper core's
memory): each group is a separate input (a metadata object and the slots' x interleaved: ``protocol.input_fill``)
followed by its tiles, a row tile's chunks of the group in a row.
"""

import dataclasses
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ..formats import FORMATS
from . import gemv
from .image import Block, Region
from .protocol import (
    B_F32,
    B_FMT2,
    B_G2,
    B_G4,
    B_G8,
    B_NA,
    B_NB,
    B_PAIR,
    B_PT,
    B_QM,
    B_QT,
    B_SPLIT,
    F_EMITR,
    F_LOADR,
    F_MAIN,
    F_MSG,
    F_NORM,
    F_POST,
    F_PZERO,
    F_RESID,
    M_B,
    M_FLAGS,
    M_G,
    M_K,
    M_NB,
    M_NRT,
    M_NS,
    M_NT,
    M_NX,
    M_SLOT,
    M_WIN,
    META,
    NBLK,
    POST_K,
    W_HEAD,
    W_IN,
    W_OUT,
    W_RES,
    XB,
    XPAY,
    max_k_of,
    n_inputs,
)


@dataclass
class Group:
    """A K group of a phase: chunks k0 .. k0 + g, the metadata of its input (K elements: the last group of a
    ``Region.half`` region's, half a chunk short)."""

    k0: int  # first K chunk
    g: int  # chunks
    meta: np.ndarray  # (META,) int32
    kc: int  # columns of a chunk
    K: int  # input elements


def valid_rows(region: Region) -> list[int]:
    """Valid rows per column of each block (the same in every column; a split gate / up block's: its outputs; a ``cat``
    block's: its tile rows)."""
    return [int((b.rows[0] >= 0).sum()) // (2 if b.fmt2 else b.G if b.cat else 1) for b in region.blocks]


def format_word(b: Block) -> int:
    """A block's format word without its B_* flags but B_SPLIT: the format's id, a split block's second format and its
    parts' tiles per group (``protocol.B_SPLIT``)."""
    if not b.fmt2:
        return FORMATS[b.fmt].fid
    assert b.na < 16 and b.nb < 16, (b.na, b.nb)
    return FORMATS[b.fmt].fid | B_SPLIT | FORMATS[b.fmt2].fid << B_FMT2 | b.na << B_NA | b.nb << B_NB


def group_chunks(region: Region, slots: int = gemv.SLOTS) -> list[tuple[int, int]]:
    """(first chunk, chunks) of the K groups: the region's own groups of chunks (``kc_group``) when they fit, else each
    of them split evenly into groups of at most MAX_G = MAX_K / kc (27B o: 6 -> 3 + 3; a design of 16 slots,
    ``max_k_of``: 5 -> 2 + 2 + 1, a drafter's fc over its 5 taps of 5 chunks each so, as the model's inputs are), or
    groups of MAX_G of a chunk-major region (27B down: 17 -> 5, 5, 5, 2)."""
    n, g = region.n_kc, region.kc_group
    max_g = max_k_of(slots) // region.kc
    if g <= max_g and (g == n or g > 1):
        return [(k, g) for k in range(0, n, g)]
    if g > 1:
        return [(k0 + k, s) for k0 in range(0, n, g) for k, s in _even(g, max_g)]
    return [(k, min(max_g, n - k)) for k in range(0, n, max_g)]


def _even(n: int, max_g: int) -> list[tuple[int, int]]:
    """n chunks split evenly into groups of at most max_g: (first chunk, chunks) each."""
    parts = -(-n // max_g)
    out, k = [], 0
    for i in range(parts):
        s = n // parts + (i < n % parts)
        out.append((k, s))
        k += s
    return out


def row_range(region: Region, t0: int, m: int) -> Region:
    """Row tiles t0 .. t0 + m of a region of one block whose row tiles' chunks are consecutive, as a region (a design
    of 16 slots runs an LM head of several K groups in such ranges: their row windows fit the memtile)."""
    b, = region.blocks
    assert region.kc_group == region.n_kc and not (region.half or region.qt) and b.G == 1 and not b.fmt2, region.name
    rows = b.rows[:, t0 * b.R:(t0 + m) * b.R]
    return dataclasses.replace(region, blocks=[dataclasses.replace(b, rows=rows)],
                               offset=region.offset + t0 * region.n_kc * region.tile_bytes, rt0={}, t0={})


def group_K(region: Region, k0: int, g: int) -> int:
    """The input elements of the K group of chunks k0 .. k0 + g (a ``Region.half`` region's last: half a chunk short)."""
    return min(g * region.kc, region.K_in - k0 * region.kc)


def groups(region: Region, flags: int, S: int, *, f32_ab: bool = False,
           block_flags: dict[str, int] | None = None, slots: int = gemv.SLOTS) -> list[Group]:
    """The K groups of a phase on ``region``: F_NORM, F_POST, F_PZERO on the first, F_EMITR on the last (an F_POST
    header: input objects of POST_K). The "ab" block (alpha, beta, of BFP16 planes in a PARO checkpoint's: B_PAIR; or
    "alpha" of planes and "beta") goes out as fp32 with F_MSG (the GDN core's) or ``f32_ab``; ``block_flags``: a block's B_* bits by its name; a block
    of row groups (``Block.G``, not ``cat``) gets B_G2 / B_G4 / B_G8; ``slots``: the design's (its input objects of ``protocol.n_inputs``). A
    ``Region.qt`` region's row tiles are its groups (B_QT: the block's last group's row tiles at B_QM)."""
    assert len(region.blocks) <= NBLK and 1 <= S <= slots
    if slots == 16 and (region.half or region.qt):
        raise ValueError(f"{region.name}: a design of 16 slots runs whole chunks of plain row tiles (no half chunk, no "
                         f"qt tails)")
    blk, rt = [], 0
    for b, nv in zip(region.blocks, valid_rows(region)):
        rt += region.groups(b) if region.qt else b.tiles
        qt = B_QT | (b.tiles - region.qg * (region.groups(b) - 1) - 1) << B_QM if region.qt else 0
        f32 = B_F32 if (flags & F_MSG or f32_ab) and b.name in ("ab", "beta") else 0
        f32 |= B_PAIR if b.name == "alpha" or (b.name == "ab" and b.pairs) else 0  # (planes of F32 rows: their sums)
        assert b.G in (1, 2, 4, 8), b.G
        g = (0 if b.cat else {1: 0, 2: B_G2, 4: B_G4, 8: B_G8}[b.G]) | (B_PT if b.pt else 0)
        blk += [rt, format_word(b) | f32 | g | qt | (block_flags or {}).get(b.name, 0), nv]
    parts = group_chunks(region, slots)
    out = []
    for i, (k0, g) in enumerate(parts):
        m = np.zeros(META, np.int32)
        last = i + 1 == len(parts)
        # (a design of 16 slots: F_NORM on every group, the norm weights of each one's k range, 1 / rms and the scaling
        # at the last one; the row windows between the groups: ``M_WIN``)
        first = (F_POST | F_PZERO) if slots == 16 else (F_NORM | F_POST | F_PZERO)
        f = F_MAIN | flags & ~(first | F_EMITR) | (flags & first if i == 0 else 0) | (flags & F_EMITR if last else 0)
        K = group_K(region, k0, g)
        ok = XPAY // (2 * slots)  # (an input object's k: a qt region's last one part of it)
        nx = K // POST_K if flags & F_POST else n_inputs(-(-K // ok) * ok if region.qt else K, slots)
        m[M_FLAGS], m[M_NS], m[M_NX], m[M_K] = f, S, nx, K
        nt = region.n_t if region.half or region.qt else region.n_rt * g  # (a half or qt region: one group, its tiles)
        m[M_NT], m[M_G], m[M_NRT], m[M_NB] = nt, g, region.n_grp, len(region.blocks)
        if slots == 16 and flags & F_RESID:  # (the residual's windows: ``M_WIN``)
            m[M_WIN] = W_IN | W_OUT | (0 if i else W_HEAD) | (W_RES if last else 0)
        elif slots == 16:
            m[M_WIN] = (W_IN if i else 0) | (0 if last else W_OUT)
        m[M_B:M_B + len(blk)] = blk
        out.append(Group(k0, g, m, region.kc, K))
    return out


class AFill(NamedTuple):
    """One A fill of a group's tiles (``Sequence.fill``): the byte offset in the image, the bytes, the BD dims (None:
    contiguous), the repeat count and the iteration (None: none)."""

    offset: int
    nbytes: int
    dims: tuple | None
    repeat: int
    iteration: tuple | None


def a_reads(region: Region, c: int, group: Group) -> list[AFill]:
    """The A fill of column c's tiles of a group, the tiles in the order the cores run them (row tile major, the group's
    chunks in a row)."""
    base = region.offset + c * region.col_stride
    S, g_img, n_rt = region.tile_bytes, region.kc_group, region.n_rt
    tw = S // 4  # words of a tile, read in n0-word pieces (a BD's inner dimension is < 1024 words)
    n0 = next(k for k in range(1023, 0, -1) if tw % k == 0)
    if region.half or region.qt:  # (one group: the column's tiles)
        return [AFill(base, region.col_bytes, None, 1, None)]
    if group.g == g_img:  # a block of whole row tiles' chunk groups: contiguous
        return [AFill(base + group.k0 * n_rt * S, n_rt * group.g * S, None, 1, None)]
    if g_img > 1:  # part of each row tile's chunk group G: per row tile g tiles, g_img tiles apart
        G, k = divmod(group.k0, g_img)
        assert k + group.g <= g_img, (group.k0, group.g, g_img)
        return [AFill(base + (G * n_rt * g_img + k) * S, n_rt * group.g * S, (n0, group.g * tw // n0, n0, g_img * tw), 1,
                      None)]
    # chunk-major (g_img = 1): per row tile (repeat, iteration) its g chunks, n_rt tiles apart; a fill per 64 row tiles (a
    # shim BD's iteration count)
    return [AFill(base + (group.k0 * n_rt + j) * S, group.g * S, (n0, tw // n0, n0, n_rt * tw), m, (tw, m))
            for j in range(0, n_rt, 64) for m in [min(64, n_rt - j)]]


def loadr_meta(slot: int) -> np.ndarray:
    """Metadata of an F_LOADR object (the payload: slot ``slot``'s residual slice, fp32)."""
    m = np.zeros(META, np.int32)
    m[M_FLAGS], m[M_SLOT] = F_LOADR | F_MAIN, slot
    return m


def loadr16(res: np.ndarray) -> np.ndarray:
    """(16 slots) A column's F_LOADR objects (n, XB) bytes: its residual slice [slot 16][H / 8] fp32 in payloads of XPAY
    bytes, which the main core writes into the memtile's residual (``design.DecodeOverlayOperator.loadr_task``)."""
    pay = np.ascontiguousarray(res, np.float32).reshape(-1, XPAY // 4)
    out = np.zeros((len(pay), XB), np.uint8)
    out[:, :4 * META] = loadr_meta(0).view(np.uint8)
    out[:, 4 * META:] = pay.view(np.uint8)
    return out
