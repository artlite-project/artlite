"""The decode GEMV (``artlite.decode.gemv``) and its phases on the host, for the tests: the x and sum panels
the cores read (``x_panels``, ``xs_panels``), each format's arithmetic on one tile and K chunk as the kernels compute it
(``ref_tile``: fp32 math with the kernels' rounding points), a phase's rows (``ref_rows``), its normed input
(``norm_input``) and output objects (``out_objects``), and ``MmvOperator``, a harness of the kernels on two cores as the
decode places them (also ``artlite.variant_search``'s target, from the repo root:
``'tests.decode.mmv.MmvOperator(fmt="Q5_K", n_tiles=4)'``)."""

from dataclasses import dataclass

import numpy as np
import torch

from artlite.array.model import Module
from artlite.decode.gemv import (
    B_TWO,
    KB,
    PANEL,
    SLOTS,
    Chunk,
    helper_y,
    render,
    row_split,
    scr_bytes,
    tile_rows_of,
    xs_slot,
    y_floats,
)
from artlite.decode.image import Region, TileImage
from artlite.decode.phases import valid_rows
from artlite.decode.protocol import B_G4, B_G8, C_LEN, F_EMITR, F_GU, F_MSG
from artlite.formats import FORMATS, TAB, slot
from artlite.formats.common import table_copies
from artlite.gguf_model import IQ4_VALUES, MXFP4_VALUES
from artlite.iron import Buffer, Kernel, ObjectFifo, Program, Runtime, Worker
from artlite.iron.controlflow import range_
from artlite.iron.device import Tile
from artlite.iron.taplib import TensorAccessPattern
from artlite.iron.types import array
from artlite.operators import bfp16
from artlite.operators.base import ArgSpec, ArtcOperator
from artlite.operators.bfp16 import blocks
from artlite.operators.design import COLS

from ..formats.pack_ref import centered, q6h_fields, q8h_fields, slice_fields
from ..numerics import bf16_round

# ----------------------------------------------------------------------
# The x and sum panels
# ----------------------------------------------------------------------


def _bytes(e: np.ndarray, m: np.ndarray) -> np.ndarray:
    return np.concatenate([e[..., None], m.view(np.uint8)], axis=-1)


def _vals(e: np.ndarray, m: np.ndarray) -> np.ndarray:
    return m.astype(np.float64) * np.ldexp(1.0, e.astype(np.int32) - 133)[..., None]


def _hilo_blocks(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(S <= 4, K) float -> the panel rows' blocks (8, K / 8) exponents, (8, K / 8, 8) mantissas: [hi of the slots | lo
    of the slots] (zero rows for unused slots), as the kernels split them (bfp16 blocks of 8 along K)."""
    S, K = x.shape
    assert S <= SLOTS and K % KB == 0
    xs = np.zeros((SLOTS, K), np.float32)
    xs[:S] = x
    e, m = blocks(xs.reshape(SLOTS, K // KB, KB))
    hi = _vals(e, m).reshape(SLOTS, K)
    e2, m2 = blocks((xs - hi).astype(np.float32).reshape(SLOTS, K // KB, KB))
    return np.concatenate([e, e2]), np.concatenate([m, m2])


def hilo_rows(x: np.ndarray) -> np.ndarray:
    """(S <= 4, K) float -> (8, K) the panel rows' values [hi of the slots | lo of the slots] (``_hilo_blocks``)."""
    e, m = _hilo_blocks(x)
    return _vals(e, m).reshape(8, -1).astype(np.float64)


def _panel_bytes(x: np.ndarray) -> np.ndarray:
    """(S <= 4, K) float -> its K / 8 panels [a 8][9 B] (one block per row a: ``_hilo_blocks``; the blocks themselves,
    not their values encoded again: a hi mantissa of -128 would come back at a coarser exponent)."""
    e, m = _hilo_blocks(x)
    return _bytes(e, m).transpose(1, 0, 2).reshape(-1, PANEL)


def _x8_blocks(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(S <= 8, K) float -> the 8-slot panel rows' blocks (8, K / 8) exponents, (8, K / 8, 8) mantissas: the slots' x as
    single bfp16 (zero rows for unused slots: ``decode.gemv``'s designs of 8 slots)."""
    S, K = x.shape
    assert S <= 8 and K % KB == 0
    xs = np.zeros((8, K), np.float32)
    xs[:S] = x
    return blocks(xs.reshape(8, K // KB, KB))


def x_rows(x: np.ndarray, slots: int = SLOTS) -> np.ndarray:
    """(S, K) float -> (8, K) the x panels' row values: [hi of the slots | their lo] (4 slots), the slots' x (8)."""
    if slots == 4:
        return hilo_rows(x)
    e, m = _x8_blocks(x)
    return _vals(e, m).reshape(8, -1)


def _sums(x: np.ndarray, sub: int, slots: int = SLOTS) -> np.ndarray:
    """The slots' sums over sub-blocks of ``sub`` k of the x panels' values (4 slots: hi + lo, the decode sums the panels
    on the MMUL), fp32 (slots, K / sub)."""
    X = x_rows(x, slots)
    if slots == 4:
        X = X[:SLOTS] + X[SLOTS:]
    return X.reshape(slots, x.shape[1] // sub, sub).sum(-1).astype(np.float32)


def _sum_hilo(t: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """(8, n) fp32 sums -> the blocks (exponents, mantissas) of their hi and lo panels (8 slots: two panels per sum
    panel, rows = slots)."""
    e, m = blocks(t.reshape(8, -1, 8))
    hi = _vals(e, m).reshape(8, -1)
    return (e, m), blocks((t - hi).astype(np.float32).reshape(8, -1, 8))


def xs_rows(x: np.ndarray, sub: int = 32, slots: int = SLOTS) -> np.ndarray:
    """The sum panels' row values (8, K / sub) of x (S, K): ``_sums`` as hi + lo rows (4 slots), or each slot's row the
    sum of its hi and lo panels' values (8)."""
    if slots == 4:
        return hilo_rows(_sums(x, sub))
    (e, m), (e2, m2) = _sum_hilo(_sums(x, sub, 8))
    return (_vals(e, m) + _vals(e2, m2)).reshape(8, -1)


def xs_lo(x: np.ndarray, sub: int = 32) -> np.ndarray:
    """The part of 8 slots' ``xs_rows`` that is in their lo panels: (8, K / sub)."""
    return _vals(*_sum_hilo(_sums(x, sub, 8))[1]).reshape(8, -1)


def x_panels(x: np.ndarray, slots: int = SLOTS) -> np.ndarray:
    """The x panels (K / 8, 72) uint8 of S <= ``slots`` slots' x (S, K)."""
    if slots == 4:
        return _panel_bytes(x)
    e, m = _x8_blocks(x)
    return _bytes(e, m).transpose(1, 0, 2).reshape(-1, PANEL)


def _sum_panels(t: np.ndarray, slots: int) -> np.ndarray:
    """(slots, 8 n) fp32 sums -> their n sum panels' bytes (n, 72 [4 slots] or 144 [8: hi panel, lo panel])."""
    if slots == 4:
        return _panel_bytes(t)
    (e, m), (e2, m2) = _sum_hilo(t)
    return np.concatenate([_bytes(e, m).transpose(1, 0, 2).reshape(-1, PANEL),
                           _bytes(e2, m2).transpose(1, 0, 2).reshape(-1, PANEL)], 1)


def xs_panels(x: np.ndarray, nsb: int = 4, slots: int = SLOTS) -> np.ndarray:
    """The sum panels per chunk of x (S, K): (K / (256 nsb), ``Chunk(nsb, slots).xs``) uint8 (the chunk's slots)."""
    K, ch = x.shape[1], Chunk(nsb, slots)
    n = K // ch.k
    pb = PANEL * (1 if slots == 4 else 2)  # (a sum panel's bytes: [hi | lo] rows, or a hi and a lo panel)
    p32 = _sum_panels(_sums(x, 32, slots), slots).reshape(n, nsb // 2, 2 * pb)
    p16 = _sum_panels(_sums(x, 16, slots), slots).reshape(n, nsb, 2 * pb)
    out = np.zeros((n, nsb // 2 + nsb, xs_slot(slots)), np.uint8)
    out[:, :nsb // 2, :2 * pb] = p32
    out[:, nsb // 2:, :2 * pb] = p16
    return out.reshape(n, ch.xs)


# ----------------------------------------------------------------------
# Each format's arithmetic on a tile
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class MmvX:
    """x of S <= ``slots`` token slots over one K chunk as the decode GEMV's MMUL sees it: ``X`` (8, K) the x panels'
    rows (``x_rows``) and ``xs32``, ``xs16`` (8, K / 32), (8, K / 16) the sum panels' rows (``xs_rows``; 8 slots:
    ``xs32_lo`` the lo panels' part of ``xs32``), float64."""

    X: np.ndarray
    xs32: np.ndarray
    xs16: np.ndarray
    slots: int = SLOTS
    xs32_lo: np.ndarray | None = None

    def csum(self, C: np.ndarray) -> np.ndarray:
        """(8 rows a, ...) MMUL sums -> a sub-block's c (slots, ...): the slots' sums of their hi and lo rows, rounded to
        bf16 (4 slots), or the rows rounded (8)."""
        return _csum(C) if self.slots == 4 else _bf64(C)

    def fold(self, o: np.ndarray) -> np.ndarray:
        """(8 rows a, ...) -> (slots, ...): the hi and lo rows added (4 slots)."""
        return o[:SLOTS] + o[SLOTS:] if self.slots == 4 else o


def _bf64(x: np.ndarray) -> np.ndarray:
    """x rounded to bf16 (as float64)."""
    return torch.from_numpy(np.asarray(x, np.float32)).bfloat16().double().numpy()


def _hilo(x: np.ndarray) -> np.ndarray:
    """fp32 x as the sum of its bf16 hi and lo parts."""
    x = np.asarray(x, np.float32)
    h = _bf64(x)
    return h + _bf64(x - h)


def _csum(C: np.ndarray) -> np.ndarray:
    """(8 rows a, ...) MMUL sums -> the slots' sums of their hi and lo rows, rounded to bf16 (a sub-block's c)."""
    return _bf64(C[:SLOTS] + C[SLOTS:])


def _q4(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    # (centered by the 32-k sum panels' rows: sum q X_a - 8 XS_a)
    q = f["q"].astype(np.float64)
    R, K = q.shape
    C = np.einsum("ask,rsk->asr", x.X.reshape(8, K // 32, 32), q.reshape(R, K // 32, 32)) - 8 * x.xs32[..., None]
    y = (x.csum(C) * _bf64(f["d"]).reshape(R, K // 32).T[None]).sum(1)
    return y if fmt == "Q4_0" else y + _offsets(f, x, 8)


def _offsets(f: dict[str, np.ndarray], x: MmvX, z: int) -> np.ndarray:
    """The affine formats' offsets (``mmv/off``): XS against the tile's m' = bf16(m + z d) as bfp16 hi + lo blocks of a
    super-block's 8 groups, the sums in fp32 (8 slots: without the lo panels' products with m's lo)."""
    R = f["d"].shape[0]
    M = _bf64(centered(f["d"], f["m"], z)).astype(np.float32).reshape(R, -1)
    Mh = bfp16.values(M)
    Ml = bfp16.values((M - Mh).astype(np.float32)).astype(np.float64)
    o = x.xs32 @ (Mh + Ml).T
    return x.fold(o if x.xs32_lo is None else o - x.xs32_lo @ Ml.T)


def _q8h(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    # (Q8_0's high plane, ``formats.q8h``: Q4_0's arithmetic on the codes c = (q >> 4) + 8 with d' = 16 d, centered at 7.5
    # by the 32-k sum panels' rows: sum c X_a - 7.5 XS_a)
    f = q8h_fields(f)
    q = f["q"].astype(np.float64)
    R, K = q.shape
    C = np.einsum("ask,rsk->asr", x.X.reshape(8, K // 32, 32), q.reshape(R, K // 32, 32)) - 7.5 * x.xs32[..., None]
    return (x.csum(C) * _bf64(f["d"]).reshape(R, K // 32).T[None]).sum(1)


def _p4(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    # (P4_128, ``formats.awq``: Q4_K's codes centered at 8 (P5_128: Q5_K's at 16), per sub-block c s (s of its
    # 128-group, bf16, exact: no lo part); the offsets XS V, V = s (8 - z) (16 - z) exact in fp32 as bfp16 hi + lo
    # blocks of a super-block's 8 sub-blocks)
    z0 = 16 if fmt == "P5_128" else 8
    q = f["q"].astype(np.float64)
    R, K = q.shape
    C = np.einsum("ask,rsk->asr", x.X.reshape(8, K // 32, 32), q.reshape(R, K // 32, 32)) - z0 * x.xs32[..., None]
    s = _bf64(f["s"]).reshape(R, -1)
    y = (x.csum(C) * np.repeat(s, 4, 1).T[None]).sum(1)
    V = np.repeat(s * (z0 - f["z"].astype(np.float64).reshape(R, -1)), 4, 1).astype(np.float32)
    Vh = bfp16.values(V)
    Vhl = Vh.astype(np.float64) + bfp16.values((V - Vh).astype(np.float32))
    return y + x.fold(x.xs32 @ Vhl.T)


def _q8(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    q = f["q"].astype(np.float64)
    R, K = q.shape
    C = np.einsum("ask,rsk->asr", x.X.reshape(8, K // 32, 32), q.reshape(R, K // 32, 32))
    return (x.csum(C) * _bf64(f["d"]).reshape(R, K // 32).T[None]).sum(1)


def _scale_min(f: dict[str, np.ndarray], x: MmvX, z: int) -> np.ndarray:
    """The scale / min formats (Q4_K: z 8, Q5_K: z 16): the codes centered by the sum panels' rows (sum q X_a - z XS_a),
    per sub-block c (d sc) with d sc as hi + lo, the offsets hilo(XS sc) z d + hilo(XS mn) (-dmin) (the integer sums
    on the MMUL)."""
    q = f["q"].astype(np.float64)  # (R, K)
    R, K = q.shape
    nsb = K // 256
    C = np.einsum("ask,rsk->asr", x.X.reshape(8, K // 32, 32), q.reshape(R, K // 32, 32)) - z * x.xs32[..., None]
    sc = f["sc"].astype(np.float64).reshape(R, K // 32)
    d = _bf64(f["d"]).reshape(R, nsb)
    dm = _bf64(f["dmin"]).reshape(R, nsb)
    TD = _hilo(np.repeat(d, 8, 1) * sc)  # (R, sub-block)
    y = (x.csum(C) * TD.T[None]).sum(1)
    XS = x.xs32.reshape(8, nsb, 8)
    Ms = np.einsum("asi,rsi->asr", XS, sc.reshape(R, nsb, 8))
    Mm = np.einsum("asi,rsi->asr", XS, f["mn"].astype(np.float64).reshape(R, nsb, 8))
    o = (_hilo(Ms) * (z * d).T[None] - _hilo(Mm) * dm.T[None]).sum(1)
    return y + x.fold(o)


def _q4k(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    return _scale_min(f, x, 8)


def _q5k(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    return _scale_min(f, x, 16)


def _q6k(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    # (the codes centered in the panels: sum (q - 32) X_a; per sub-block c (d sc) with d sc as hi + lo, 8 slots: per
    # super-block fp32(sum c sc) d)
    q = f["q"].astype(np.float64) - 32
    R, K = q.shape
    C = np.einsum("ask,rsk->asr", x.X.reshape(8, K // 16, 16), q.reshape(R, K // 16, 16))
    sc, d = f["sc"].astype(np.float64).reshape(R, K // 16), _bf64(f["d"]).reshape(R, K // 256)
    if x.slots == 4:
        return (x.csum(C) * _hilo(np.repeat(d, 16, 1) * sc).T[None]).sum(1)
    cs = (x.csum(C) * sc.T[None]).reshape(x.slots, K // 256, 16, R).sum(2)
    return (np.asarray(cs, np.float32).astype(np.float64) * d.T[None]).sum(1)


def _q2k(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    # (per super-block: hilo(sum c sc + 2 XS16 sc) d - hilo(XS16 mn) dmin, the codes centered against the panels' rows:
    # c = bf16(sum (q - 2) X_a); sums in fp32; 8 slots: per half super-block hilo(...) d, the offsets with the first)
    q = f["q"].astype(np.float64)
    R, K = q.shape
    nsb = K // 256
    C = np.einsum("ask,rsk->asr", x.X.reshape(8, K // 16, 16), q.reshape(R, K // 16, 16) - 2)
    sc, mn = f["sc"].astype(np.float64).reshape(R, nsb, 16), f["mn"].astype(np.float64).reshape(R, nsb, 16)
    d, dm = _bf64(f["d"]).reshape(R, nsb), _bf64(f["dmin"]).reshape(R, nsb)
    XS = x.xs16.reshape(8, nsb, 16)
    Ms, Mm = np.einsum("abj,rbj->abr", XS, sc), np.einsum("abj,rbj->abr", XS, mn)  # (8, nsb, R)
    cs = np.einsum("sbjr,rbj->sbjr", x.csum(C).reshape(x.slots, nsb, 16, R), sc)
    o = x.fold(_hilo(Mm) * dm.T[None]).sum(1)
    if x.slots == 4:
        Y = cs.sum(2) + 2 * x.fold(Ms)
        return (_hilo(Y) * d.T[None]).sum(1) - o
    Y0, Y1 = cs[:, :, :8].sum(2) + 2 * x.fold(Ms), cs[:, :, 8:].sum(2)
    return ((_hilo(Y0) + _hilo(Y1)) * d.T[None]).sum(1) - o


def _q6h(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    # (Q6_K's high plane, ``formats.q6h``: w = d' sc (c - 1.5) of the Q6_K fields' d' = 16 d and c = q >> 4. Per
    # super-block hilo(sum c sc + XS16 sc / 2) d', the codes centered at 2 against the panels' rows: Q2_K's arithmetic
    # without its minima; 8 slots: per half super-block, the offsets with the first)
    f = q6h_fields(f)
    q = f["q"].astype(np.float64)
    R, K = q.shape
    nsb = K // 256
    C = np.einsum("ask,rsk->asr", x.X.reshape(8, K // 16, 16), q.reshape(R, K // 16, 16) - 2)
    sc = f["sc"].astype(np.float64).reshape(R, nsb, 16)
    d = _bf64(f["d"]).reshape(R, nsb)
    Ms = np.einsum("abj,rbj->abr", x.xs16.reshape(8, nsb, 16), sc)  # (8, nsb, R)
    cs = np.einsum("sbjr,rbj->sbjr", x.csum(C).reshape(x.slots, nsb, 16, R), sc)
    if x.slots == 4:
        return (_hilo(cs.sum(2) + x.fold(Ms) / 2) * d.T[None]).sum(1)
    Y0, Y1 = cs[:, :, :8].sum(2) + Ms / 2, cs[:, :, 8:].sum(2)
    return ((_hilo(Y0) + _hilo(Y1)) * d.T[None]).sum(1)


def _q20(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    # (w = d (q - 1), d per 64 k: c = bf16(sum (q - 1) X_a) per 16-k sub-block, the codes centered against the panels'
    # rows (Q2_K's sums at zero point 1); per super-block hilo(sum c d), sums in fp32; 8 slots: per half super-block)
    q = f["q"].astype(np.float64) - 1
    R, K = q.shape
    nsb = K // 256
    C = np.einsum("ask,rsk->asr", x.X.reshape(8, K // 16, 16), q.reshape(R, K // 16, 16))
    d = np.repeat(_bf64(f["d"]).reshape(R, K // 64), 4, 1).reshape(R, nsb, 16)
    cs = np.einsum("sbjr,rbj->sbjr", x.csum(C).reshape(x.slots, nsb, 16, R), d)
    if x.slots == 4:
        return _hilo(cs.sum(2)).sum(1)
    return (_hilo(cs[:, :, :8].sum(2)) + _hilo(cs[:, :, 8:].sum(2))).sum(1)


def _q3k(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    # (w = d sc (q - 4): per super-block hilo(sum c sc) d, c = bf16(sum (q - 4) X_a): the codes centered against the
    # panels' rows; sums in fp32)
    q = f["q"].astype(np.float64) - 4
    R, K = q.shape
    C = np.einsum("ask,rsk->asr", x.X.reshape(8, K // 16, 16), q.reshape(R, K // 16, 16))
    nsb = K // 256
    Y = np.einsum("sbjr,rbj->sbr", x.csum(C).reshape(x.slots, nsb, 16, R), f["sc"].astype(np.float64).reshape(R, nsb, 16))
    return (_hilo(Y) * _bf64(f["d"]).reshape(R, nsb).T[None]).sum(1)


def _iq3(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    # (w = d (2 ls + 1) / 4 q: per super-block hilo(sum c (2 ls + 1) / 4) d, c = bf16(sum q X_a) per 32-k group; sums in
    # fp32)
    q = f["q"].astype(np.float64)
    R, K = q.shape
    C = np.einsum("ask,rsk->asr", x.X.reshape(8, K // 32, 32), q.reshape(R, K // 32, 32))
    nsb = K // 256
    S = (2 * f["ls"].astype(np.float64) + 1) / 4
    Y = np.einsum("sbir,rbi->sbr", x.csum(C).reshape(x.slots, nsb, 8, R), S.reshape(R, nsb, 8))
    return (_hilo(Y) * _bf64(f["d"]).reshape(R, nsb).T[None]).sum(1)


def _iq3s(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    # (w = d (1 + 2 sc) q: per super-block hilo(sum c (1 + 2 sc)) d, c = bf16(sum q X_a) per 32-k group; sums in fp32)
    q = f["q"].astype(np.float64)
    R, K = q.shape
    C = np.einsum("ask,rsk->asr", x.X.reshape(8, K // 32, 32), q.reshape(R, K // 32, 32))
    nsb = K // 256
    Y = np.einsum("sbir,rbi->sbr", x.csum(C).reshape(x.slots, nsb, 8, R),
                  1 + 2 * f["sc"].astype(np.float64).reshape(R, nsb, 8))
    return (_hilo(Y) * _bf64(f["d"]).reshape(R, nsb).T[None]).sum(1)


def _iq2(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    # (w = D S q, S = (2 ls + 1) / 4 (IQ2_XXS) or 2 sc + 1 per 16-k half, D = bf16(d) / 2 or / 8: per half super-block (4
    # 32-k groups) hilo(sum c S) D, c = bf16(sum q X_a) per 16-k half; sums in fp32)
    q = f["q"].astype(np.float64)
    R, K = q.shape
    C = np.einsum("ask,rsk->asr", x.X.reshape(8, K // 16, 16), q.reshape(R, K // 16, 16))
    nsb = K // 256
    if fmt == "IQ2_XXS":
        S, D = np.repeat((2 * f["ls"].astype(np.float64) + 1) / 4, 2, 1), _bf64(f["d"]) / 2
    else:
        S, D = 2 * f["sc"].astype(np.float64) + 1, _bf64(f["d"]) / 8
    Y = np.einsum("sbjr,rbj->sbr", x.csum(C).reshape(x.slots, 2 * nsb, 8, R), S.reshape(R, 2 * nsb, 8))
    return (_hilo(Y) * np.repeat(D.reshape(R, nsb), 2, 1).T[None]).sum(1)


def _iq1(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    # (w = d (2 s + 1) (8 g + delta) / 8: per half super-block (4 32-k groups) hilo(yu + sum c S) bf16(d), S = 2 s + 1 per
    # 16-k half, c = bf16(sum W X_a) per 16-k half; IQ1_S: W = g, the deltas through the 32-k sum panels' rows (yu = XS
    # delta S / 8 per super-block, with its first half); IQ1_M: W = (8 g + delta) / 8; sums in fp32)
    q = f["q"].astype(np.float64)
    R, K = q.shape
    nsb = K // 256
    if fmt == "IQ1_S":
        dl = 1 - 2 * f["dneg"].astype(np.float64)  # (R, K / 32)
        W = (q - np.repeat(dl, 32, 1)) / 8
        S = np.repeat(2 * f["sc"].astype(np.float64) + 1, 2, 1)
        Wd = (dl * (2 * f["sc"].astype(np.float64) + 1) / 8).reshape(R, nsb, 8)
        yu = x.fold(np.einsum("asi,rsi->asr", x.xs32.reshape(8, nsb, 8), Wd)).astype(np.float32)  # (slots, nsb, R)
    else:
        W, S = q / 8, 2 * f["sc"].astype(np.float64) + 1
        yu = np.zeros((x.slots, nsb, R), np.float32)
    C = np.einsum("ask,rsk->asr", x.X.reshape(8, K // 16, 16), W.reshape(R, K // 16, 16))
    Y = np.einsum("sbjr,rbj->sbr", x.csum(C).reshape(x.slots, 2 * nsb, 8, R), S.reshape(R, 2 * nsb, 8))
    Y[:, 0::2] += yu
    return (_hilo(Y) * np.repeat(_bf64(f["d"]).reshape(R, nsb), 2, 1).T[None]).sum(1)


def _iq4(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    # (w = d v[q]: per 32-k group c = bf16(sum v X_a); IQ4_NL: y += sum c d (bf16 d, the products exact); IQ4_XS: per
    # super-block hilo(sum c (ls - 32)) d; sums in fp32)
    v = IQ4_VALUES[f["q"]].astype(np.float64)
    R, K = v.shape
    c = x.csum(np.einsum("ask,rsk->asr", x.X.reshape(8, K // 32, 32), v.reshape(R, K // 32, 32)))  # (slots, K / 32, R)
    if fmt == "IQ4_NL":
        return (c * _bf64(f["d"]).reshape(R, K // 32).T[None]).sum(1)
    nsb = K // 256
    Y = np.einsum("sbir,rbi->sbr", c.reshape(x.slots, nsb, 8, R), f["ls"].astype(np.float64).reshape(R, nsb, 8) - 32)
    return (_hilo(Y) * _bf64(f["d"]).reshape(R, nsb).T[None]).sum(1)


def _nvfp4(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    # (w = d v[q], d per 16-k group (exact in bf16: ``formats.nvfp4``): per 16-k group c = bf16(sum v X_a), y += sum c d
    # (the products exact); sums in fp32)
    v = MXFP4_VALUES[f["q"]].astype(np.float64)
    R, K = v.shape
    c = x.csum(np.einsum("ask,rsk->asr", x.X.reshape(8, K // 16, 16), v.reshape(R, K // 16, 16)))  # (slots, K / 16, R)
    return (c * f["d"].astype(np.float64).reshape(R, K // 16).T[None]).sum(1)


def _mxfp4(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    # (w = d v[q], d = 2^(e - 128) per 32-k group: c = bf16(sum v X_a), y += sum c d (the products exact); e = 1: 0)
    v = MXFP4_VALUES[f["q"]].astype(np.float64)
    R, K = v.shape
    c = x.csum(np.einsum("ask,rsk->asr", x.X.reshape(8, K // 32, 32), v.reshape(R, K // 32, 32)))  # (slots, K / 32, R)
    d = np.where(f["e"] < 2, 0.0, f["d"].astype(np.float64))
    return (c * d.reshape(R, K // 32).T[None]).sum(1)


def _q50(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    # (w = d (q - 16), d bf16 per 32-k group: c = bf16(sum q X_a - 16 XS_i), y += sum c d; sums in fp32)
    q = f["q"].astype(np.float64)
    R, K = q.shape
    C = np.einsum("ask,rsk->asr", x.X.reshape(8, K // 32, 32), q.reshape(R, K // 32, 32)) - 16 * x.xs32[..., None]
    y = (x.csum(C) * _bf64(f["d"]).reshape(R, K // 32).T[None]).sum(1)
    return y if fmt == "Q5_0" else y + _offsets(f, x, 16)


def _bfp16(fmt: str, f: dict[str, np.ndarray], x: MmvX) -> np.ndarray:
    w = f["w"]  # (a BF16 tensor's bit patterns or an F16 tensor's values)
    w = w.astype(np.float32) if w.dtype == np.float16 else \
        torch.from_numpy(np.ascontiguousarray(w).view(np.int16)).view(torch.bfloat16).float().numpy()
    C = x.X @ bfp16.values(w).astype(np.float64).T  # (8, R): fp32 sums of exact products
    return x.fold(C)


_REFS = {"Q4_0": _q4, "Q4_1": _q4, "Q4_1_64": _q4, "Q8_0": _q8, "Q4_K": _q4k, "Q5_K": _q5k, "Q6_K": _q6k, "Q2_K": _q2k, "Q2_0": _q20, "Q3_K": _q3k,
         "IQ1_S": _iq1, "IQ1_M": _iq1, "IQ2_XXS": _iq2, "IQ2_XS": _iq2, "IQ2_S": _iq2, "IQ3_XXS": _iq3, "IQ3_S": _iq3s, "IQ4_NL": _iq4, "IQ4_XS": _iq4,
         "NVFP4": _nvfp4, "MXFP4": _mxfp4, "Q5_0": _q50, "Q5_1": _q50, "BFP16": _bfp16, "Q6_KH": _q6h, "Q8_0H": _q8h, "P4_128": _p4, "P5_128": _p4}


# (the formats with kernels of 8 slots)
GEMV8_FORMATS = ("Q4_0", "Q4_1", "Q4_1_64", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "Q2_K", "Q2_0", "Q3_K", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS",
                 "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS", "NVFP4", "MXFP4", "Q5_0", "Q5_1", "BFP16", "Q6_KH", "Q8_0H",
                 "P4_128", "P5_128")


def ref_tile(fmt: str, f: dict[str, np.ndarray], x: np.ndarray, slots: int = SLOTS) -> np.ndarray:
    """The kernels' arithmetic on one tile and K chunk (the fields ``f`` of its R rows): (slots, R) float64 against
    x (S, 256 nsb), for designs of ``slots`` slots."""
    assert slots == 4 or fmt in GEMV8_FORMATS, (fmt, slots)
    return _REFS[fmt](fmt, f, MmvX(x_rows(x, slots), xs_rows(x, 32, slots), xs_rows(x, 16, slots), slots,
                                  xs_lo(x) if slots == 8 else None))


def tile_rows(y: np.ndarray, R: int, slots: int = SLOTS) -> np.ndarray:
    """A tile's output (..., 8 slots g) [g][slot][r] (g row groups) -> (..., slots, R)."""
    g = y.shape[-1] // (8 * slots)
    y = np.asarray(y).reshape(*y.shape[:-1], g, slots, 8)
    return np.swapaxes(y, -3, -2).reshape(*y.shape[:-3], slots, 8 * g)[..., :R]


# ----------------------------------------------------------------------
# A phase (``decode.phases``)
# ----------------------------------------------------------------------


def norm_input(x: np.ndarray, w: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """F_NORM of S slots' bf16 x (S, H): (x w in fp32 (S, H), 1 / rms(x) (S,))."""
    x = bf16_round(x).astype(np.float64)
    inv = 1 / np.sqrt((x ** 2).mean(-1) + eps)
    return (x * bf16_round(w)).astype(np.float32), inv


def ref_rows(image: TileImage, region: Region, c: int, x: np.ndarray, slots: int = SLOTS) -> list[np.ndarray]:
    """The rows of column c's blocks against S slots' inputs x (S, K) (fp32 values as the cores take them): per block
    (S, valid rows) float64, as the cores of a design of ``slots`` compute them (``ref_tile`` per tile and K chunk,
    summed; 16 slots: two lanes of 8, each as a design of 8)."""
    if slots == 16:
        S = x.shape[0]
        lanes = [x[:8], x[8:] if S > 8 else np.zeros((1, x.shape[1]), x.dtype)]
        parts = [ref_rows(image, region, c, v, 8) for v in lanes]
        return [np.concatenate([a, b], 0)[:S] for a, b in zip(*parts)]
    S, KC = x.shape[0], region.kc
    out = []
    for b in region.blocks:
        tensors = [image.gguf.tensor(t) for t in b.tensors]
        fields = {t.name: t.fields() for t in tensors}
        ys = []
        for fmt, R, _, names, part in b.parts(tensors[0].rows if b.fmt2 else 0):
            rows = part[c][part[c] >= 0]
            y = np.zeros((S, len(rows)))
            for t0 in range(0, len(rows), R):
                grp = rows[t0:t0 + R]
                acc = np.zeros((slots, len(grp)))
                for k in range(region.n_kc):
                    parts, lo = [], 0
                    for t in tensors:
                        if t.name not in names:
                            continue
                        sel = (grp >= lo) & (grp < lo + t.rows)
                        parts.append((sel, slice_fields(fields[t.name], grp[sel] - lo, k0=k * KC, cols=t.cols, kc=KC)))
                        lo += t.rows
                    fc = {key: np.zeros((len(grp), *v.shape[1:]), v.dtype) for key, v in parts[0][1].items()}
                    for sel, f in parts:
                        for key, v in fc.items():
                            v[sel] = f[key]
                    acc += ref_tile(fmt, fc, x[:, k * KC:(k + 1) * KC], slots)
                y[:, t0:t0 + len(grp)] = acc[:S]
            ys.append(y)
        out.append(np.concatenate(ys, 1))
    return out


def ref_gate_up(image: TileImage, region: Region, c: int, x: np.ndarray, slots: int = SLOTS) -> tuple[np.ndarray, np.ndarray]:
    """(gate, up) rows of column c of a gate / up region against x (``ref_rows``), each (S, ffn / 8) in output order:
    whatever order the image stores them in."""
    b, = region.blocks
    rows = b.rows[c][b.rows[c] >= 0]
    y = ref_rows(image, region, c, x, slots)[0][:, np.argsort(rows)]  # (rows of the stack [gate; up])
    n = y.shape[1] // 2
    return y[:, :n], y[:, n:]


def _out_elements(region: Region, flags: int, *, f32_ab: bool = False) -> int:
    """Output values (bf16 slots) of a phase per column and slot (C objects of C_LEN each; the last zero-padded)."""
    if flags & F_GU:
        return sum(int((b.rows[0] >= 0).sum()) for b in region.blocks) // 2
    f32 = flags & F_MSG or f32_ab
    return sum(n * (2 if f32 and b.name == "ab" else 1) for b, n in zip(region.blocks, valid_rows(region)))


def out_objects(region: Region, flags: int, hidden: int, *, f32_ab: bool = False) -> int:
    """C objects of a phase per column and slot (with F_EMITR: the residual slice)."""
    if flags & F_EMITR:
        return hidden // COLS // C_LEN
    return -(-_out_elements(region, flags, f32_ab=f32_ab) // C_LEN)


# ----------------------------------------------------------------------
# The harness
# ----------------------------------------------------------------------


class MmvOperator(ArtcOperator):
    """n_tiles tiles of one format and K chunk, each run by two cores (0, 2) / (0, 3) as the decode runs them (K-quants:
    super-blocks 0, 1 / 2, 3; row-split formats: their halves of the rows): the second core reads the first one's tile
    objects through shared memory (their address from a command FIFO), the first writes the chunk's x and sum panels
    into the second one's memory.

    Args: A (n_tiles tile_bytes uint8), X (x panels + sum panels of a chunk, uint8), OUT (n_tiles x ``y_floats`` fp32:
    [g][slot][r]; row groups: G blocks of ``yb`` floats, the first core's G / 2, then the second's)."""

    def __init__(self, *, fmt: str = "Q4_K", n_tiles: int = 4, tile_bytes: int = 9280, nsb: int = 4, win: bool = False,
                 slots: int = SLOTS, G: int = 1, compact: bool | str = False, lanes: int = 1,
                 small_stack: bool = False, wide: bool = False):
        """win: event0 / event1 around each core's half tile (the profiling skill's counters); slots: the design's token
        slots (``decode.gemv``); G: the tiles as row groups (4, B_G4, gives each super-block's rows a separate group; 8,
        B_G8, each half super-block's) of a qtails design (``render(rg_all=)``: tiles of 16 rows) or, at 8 slots or with
        tiles of more than 16 rows, of an MoE design's expert downs (``gemv.RG_FORMATS``, B_G4: a group's block of 32 rows
        in a wide frame, ``decode.design``'s ``yb``); compact: the format's compact kernels
        (``render(compact=)``; a name: that key, such as "Q5_K.qh"); lanes: a step of that many lanes of 8 slots
        (``render(lanes=)``: X holds each lane's x panels, then each lane's sum panels; OUT a tile's lanes' outputs in a
        row); small_stack: the kernels' forms for ``design.STACK8``'s stacks (``render(small_stack=)``); wide: (G > 1) a
        wide frame's MoE design (``decode.design``: a format of more than 16 rows; tiles of 16 rows or fewer too, such as
        an HC mixer's BFP16 up) instead of a qtails one."""
        self.fmt, self.n_tiles, self.tile_bytes, self.win, self.slots, self.G = fmt, n_tiles, tile_bytes, win, slots, G
        self.compact, self.lanes, self.small_stack = compact, lanes, small_stack
        assert lanes == 1 or (slots == 8 and G == 1), (lanes, slots, G)
        assert G in (1, 4, 8) and (G == 1 or not row_split(fmt, nsb)), (G, fmt)
        self.rg_all = G > 1 and slots == 4 and tile_rows_of(fmt, tile_bytes, nsb) <= 16 and not wide  # (qtails')
        assert G in (1, 4) or self.rg_all, (G, fmt, slots)
        self.chunk = Chunk(nsb, slots)
        self.rows = tile_rows_of(fmt, tile_bytes, nsb)
        self.hy = helper_y(fmt, nsb)  # (where the second core's rows go)
        # (a core's output: [g][slot][r], 4 row groups for tiles of more than 16 rows)
        self.yn = (4 * 8 * slots) if self.rows > 16 and not row_split(fmt, nsb) else y_floats(slots)
        self.yb = 4 * 8 * slots if self.rows > 16 or wide else y_floats(slots)  # (a row group's block)
        if G > 1:  # (a core's G / 2 groups, ``yb`` apart; the second core's after the first's)
            self.yn = self.hy = G // 2 * self.yb
        self.y_floats = (self.yn + self.hy) * lanes
        super().__init__()

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec("in", (self.n_tiles * self.tile_bytes,), np.uint8),
                ArgSpec("in", (self.lanes * (self.chunk.xp + self.chunk.xs),), np.uint8),
                ArgSpec("out", (self.n_tiles * self.y_floats,), np.float32)]

    def get_kernel_src(self) -> str:
        fid, ch = FORMATS[self.fmt].fid | {1: 0, 4: B_G4, 8: B_G8}[self.G], self.chunk
        if self.lanes > 1:  # (every lane: ``gemv.B_TWO``)
            fid |= B_TWO
        L = self.lanes
        n = L * (ch.xp + ch.xs)
        x1 = 0 if row_split(self.fmt, ch.nsb) else ch.xp // 2 // PANEL  # (the second core's panels)
        npan, nxs = L * ch.xp // PANEL, L * ch.xs // xs_slot(self.slots)
        rg = self.G > 1
        yn = self.yn * L
        return render("mmvh", [self.fmt], tile_bytes=self.tile_bytes, nsb=ch.nsb, slots=self.slots, rg=rg,
                      rg_all=self.rg_all, yb=self.yb, compact=((self.compact if isinstance(self.compact, str) else self.fmt),)
                      if self.compact else (),
                      lanes=(L, ch.xp, ch.xs, self.yn) if L > 1 else None, small_stack=self.small_stack) + f"""
// x: the x panels, then the sum panels
union mmvh_x {{
    struct {{
        al::panel xp[{npan}];
        mmvh_xs xs[{nxs}];
    }} p;
    int32_t w[{n // 4}];
}};
static_assert(offsetof(mmvh_x, p.xs) == {L * ch.xp} && sizeof(mmvh_x) == {n});

extern "C" {{
void mmvh_copy(const mmvh_x *__restrict x, mmvh_x *__restrict xb)
{{
    al::copy<{n // 4}, 8>(xb->w, x->w);
}}

// the first core: the command for the second (a as the second core sees it: the first core's memory is its south
// neighbour's), released before its part of the tile a runs (both parts at once)
void mmvh_cmd(uint8_t *__restrict a, int32_t *__restrict cmd)
{{
    cmd[0] = al::word(a) - 0x30000;
}}

void mmvh_tile0(uint8_t *__restrict a, const mmvh_x *__restrict x, mmvh_gs *__restrict scr, float *__restrict y)
{{
    al::zero<{yn}, 32>(y);
    {"event0();" if self.win else ""}
    mmvh_mmv<0>(a, x->p.xp, x->p.xs, y, scr, {fid});
    {"event1();" if self.win else ""}
}}

void mmvh_tile1(const int32_t *__restrict cmd, const mmvh_x *__restrict x, mmvh_gs *__restrict scr,
                float *__restrict y)
{{
    al::zero<{yn}, 32>(y);
    {"event0();" if self.win else ""}
    mmvh_mmv<1>(al::addr<uint8_t>(cmd[0]), x->p.xp + {x1}, x->p.xs, y, scr, {fid});
    {"event1();" if self.win else ""}
}}

// the tile's output: the second core's rows added (K-quants) or after the first's (row-split formats)
void mmvh_add(const float *__restrict r, const float *__restrict y, float *__restrict out)
{{
    for (int i = 0; i < {yn}; i += 32) {{
        const aie::vector<float, 32> a = aie::load_v<32>(y + i), b = aie::load_v<32>(r + i);
        if ({self.hy}) {{
            aie::store_v(out + i, a);
            aie::store_v(out + {self.hy} + i, b);
        }} else {{
            aie::store_v(out + i, aie::add(a, b));
        }}
    }}
}}
}}
"""

    def get_design(self) -> Module:
        u8, f32, i32 = np.uint8, np.float32, np.int32
        a_ty = array((self.tile_bytes,), u8)
        x_ty = array((self.lanes * (self.chunk.xp + self.chunk.xs),), u8)
        y_ty = array((self.yn * self.lanes,), f32)
        o_ty = array((self.y_floats,), f32)
        s_ty = array((scr_bytes(self.slots),), u8)
        cmd_ty = array((16,), i32)
        k_copy = Kernel("mmvh_copy", [x_ty, x_ty])
        k_cmd = Kernel("mmvh_cmd", [a_ty, cmd_ty])
        k0 = Kernel("mmvh_tile0", [a_ty, x_ty, s_ty, y_ty])
        k1 = Kernel("mmvh_tile1", [cmd_ty, x_ty, s_ty, y_ty])
        k_add = Kernel("mmvh_add", [y_ty, y_ty, o_ty])
        a_l3 = ObjectFifo(a_ty, name="mA", depth=4)
        a_fifo = a_l3.cons(depth=4).forward(tile=Tile(0, 1), depth=2, name="mA_l1")
        x_fifo = ObjectFifo(x_ty, name="mX", depth=1)
        cmd = ObjectFifo(cmd_ty, name="mcmd", depth=2)
        res = ObjectFifo(y_ty, name="mres", depth=2)
        y_fifo = ObjectFifo(o_ty, name="mY", depth=2)
        x_buf = Buffer(x_ty, name="m_x", tile=Tile(0, 3))  # (the panels in the second core's memory, as the decode)
        scr0, scr1, yb = Buffer(s_ty, name="m_scr0"), Buffer(s_ty, name="m_scr1"), Buffer(y_ty, name="m_y0")
        n = self.n_tiles

        def body0(af, xf, cf, rf, yf, xb, s, y0, kc, kcmd, kt, ka):
            x = xf.acquire(1)
            kc(x, xb)
            xf.release(1)
            for _ in range_(n):
                a = af.acquire(1)
                c = cf.acquire(1)
                kcmd(a, c)
                cf.release(1)
                kt(a, xb, s, y0)
                r = rf.acquire(1)
                y = yf.acquire(1)
                ka(r, y0, y)
                yf.release(1)
                rf.release(1)
                af.release(1)

        def body1(cf, rf, xb, s, kt):
            for _ in range_(n):
                c = cf.acquire(1)
                r = rf.acquire(1)
                kt(c, xb, s, r)
                rf.release(1)
                cf.release(1)

        grid = []  # (a format's gather table: per core its two copies, placed, used through their addresses only)
        tab = slot(self.fmt).mmv_table(self.fmt)
        if tab is not None:
            copies = table_copies(tab)
            t_ty = array((copies[0].size,), np.uint32)
            grid = [[Buffer(t_ty, tile=Tile(0, 2 + h), name=f"m_grid{h}{i}", address=TAB[h][i] - 0x70000,
                            initial_value=copies[i]) for i in range(2)] for h in range(2)]

        def core0(af, xf, cf, rf, yf, xb, s, y0, kc, kcmd, kt, ka, *tabs):
            body0(af, xf, cf, rf, yf, xb, s, y0, kc, kcmd, kt, ka)

        def core1(cf, rf, xb, s, kt, *tabs):
            body1(cf, rf, xb, s, kt)

        w0 = Worker(core0, [a_fifo.cons(), x_fifo.cons(), cmd.prod(), res.cons(), y_fifo.prod(), x_buf, scr0, yb,
                            k_copy, k_cmd, k0, k_add, *(grid[0] if grid else [])], tile=Tile(0, 2), stack_size=2048)
        w1 = Worker(core1, [cmd.cons(), res.prod(), x_buf, scr1, k1, *(grid[1] if grid else [])], tile=Tile(0, 3),
                    stack_size=2048)
        n_a = n * self.tile_bytes

        def seq(A, X, OUT, a_h, x_h, y_h):
            a_h.fill(A, TensorAccessPattern((n_a,), 0, [1, 1, 1, n_a], [0, 0, 0, 1]))
            x_h.fill(X)
            y_h.drain(OUT, wait=True)

        rt = Runtime(seq, [array((n_a,), u8), x_ty, array((n * self.y_floats,), f32),
                           a_l3.prod(tile=Tile(0, 0)), x_fifo.prod(tile=Tile(0, 0)), y_fifo.cons(tile=Tile(0, 0))])
        return Program(rt, workers=[w0, w1]).resolve_program()
