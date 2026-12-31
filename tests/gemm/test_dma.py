"""GemmQOperator's data movement on the host (``dma_model``; no NPU, no compile).

Uniquely numbered weights, activations and outputs go through the operator's own
shim taps and memtile patterns (``GemmQOperator.flow``: ``b_taps`` / ``a_tap``
/ ``c_taps``); every object a core receives, and every output element, is compared
with the layout the kernels expect (module docstring of gemm/gemm_q.py).
"""

import itertools
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from artlite.decode.image import Block, Region
from artlite.formats import FORMATS, KT
from artlite.gemm.dataflow import Dataflow
from artlite.gemm.gemm_q import GemmQOperator
from artlite.gemm.gemm_qd import GemmQdOperator
from artlite.gemm.geometry import LINE, line_window
from artlite.gguf_model import GGUFFile
from artlite.model_config import decision_gguf, minicpmv_gguf, qwen3_gguf
from artlite.operators.design import COLS
from artlite.prefill import gemm as PG
from artlite.prefill.hc.mix import HcMixOperator
from models.llama.image import LlamaImage
from models.qwen35.image import QwenImage

from .. import dma_model as dm
from ..model_files import require

# (rows per tile, tile bytes) of the tiles of 1024 columns the cases use
TILES_1K = {"Q4_K": (16, 9280), "Q4_0": (16, 9280), "Q4_1": (16, 10240), "BFP16": (8, 9216)}


def _op3b(*, M: int, K: int, passes: int, kc_group: int = 0, silu: bool = False, fmt: str = "Q4_K",
          nrows: int = 4, c_panels: int = 0, k_rep: int = 1, pairs: bool = False) -> GemmQOperator:
    """Tiles of 1024 columns (Q4_K and Q4_0: Llama's 9280-B objects, the header half a slice), a row tile's chunks
    consecutive (or in groups of kc_group); ``k_rep`` 2: an MoE router's (A of two planes, fp32 C of row pairs);
    ``pairs``: fp32 C of row pairs in passes of 16 rows (with ``c_panels``: panels)."""
    R, S = TILES_1K[fmt]
    n_kc = K // 1024
    tiles = (16 if pairs else 64) // R
    col_bytes = n_kc * passes * tiles * S
    step = 32 if silu else 16 if pairs else 64
    N = COLS * passes * step
    out_cols = [[c * passes * step + step * p for p in range(passes)] for c in range(COLS)]
    return GemmQOperator(fmt=fmt, rows=R, M=M, K=K, N=N, tile_bytes=S, col_bytes=col_bytes, passes=passes,
                         out_cols=out_cols, silu=silu, c_bfp16=silu, kc=1024, kc_group=kc_group, nrows=nrows,
                         c_panels=c_panels, k_rep=k_rep, c_pairs=k_rep > 1 or pairs, tiles=tiles if pairs else 0)


def _op_planar(fmt: str, *, R: int, S: int, kc: int, M: int, K: int, tiles: int, blocks: tuple[tuple[int, int], ...],
               region_rt: int, kc_group: int = 0, silu: bool = False, mac_rows: int = 3, m: int = 64,
               lines: bool = False, w_res: bool = False, qt: tuple = ()) -> GemmQdOperator:
    """GemmQd on planar tiles (``geometry.planar``): ``blocks`` of passes of ``tiles`` row tiles each, packed C (or the
    SiLU groups' outputs), a column's region of ``region_rt`` row tiles (a row tile's K chunks consecutive, or in
    groups of ``kc_group``); ``lines``: whole-line drains, a column's passes from a line boundary; ``w_res``: passes
    outer, their weights resident; ``qt``: a ``Region.qt`` region's blocks (``region_rt``: the column's tiles; K with a
    tail of one super-block)."""
    n_kc = -(-K // kc)
    g = kc_group or n_kc
    col_bytes = region_rt * n_kc * S
    passes = sum(n for _, n in blocks)
    w = 64 if silu else tiles * R + tiles * R % 2  # C columns per pass
    pitch = passes * w
    if lines and not silu:  # (room for the last pass's window)
        win = line_window(tuple((w * p % LINE, 0) for p in range(passes)), w)
        pitch = -(-max(pitch, w * (passes - 1) // LINE * LINE + win) // LINE) * LINE
    out_cols = [[c * pitch + w * p for p in range(passes)] for c in range(COLS)]
    return GemmQdOperator(fmt=fmt, rows=R, M=M, K=K, N=COLS * pitch, tile_bytes=S, col_bytes=col_bytes, passes=passes,
                          out_cols=out_cols, silu=silu, c_bfp16=silu, kc=kc, kc_group=g,
                          tiles=tiles, c_pack=not silu, region_rt=region_rt, blocks=blocks, mac_rows=mac_rows, m=m,
                          lines=lines, w_res=w_res, qt=qt)


def _tile(op: GemmQOperator, c: int, p: int, kc: int, t: int) -> int:
    """Index (in its column) of tile t of pass p, K chunk kc (a row tile's chunks in groups of
    ``kc_group``: (kc // g) n_rt g + j g + kc % g; a GEMM of a ``decode.image.Region`` of half a chunk short, ``_op_half``:
    the region's ``tile`` of the pass's row tile; ``qt``: groups of 4 row tiles, their full chunks and then their tail
    tile)."""
    if getattr(op, "qt", ()):
        (_, t0, n_rt), G, i = _qt_member(op, p, t)
        nf = op.n_kc - 1
        return t0 + G * (4 * nf + 1) + (i * nf + kc if kc < nf else min(4, n_rt - 4 * G) * nf)
    if getattr(op, "region", None) is not None:
        return op.region.tile(_row_tile(op, p, t), kc)
    g, j = op.kc_group, op.pass_rt[p] + t
    return (kc // g) * op.region_rt * g + j * g + kc % g


def _qt_member(op: GemmQOperator, p: int, t: int) -> tuple[tuple[int, int, int], int, int]:
    """(``qt``) The image block, group and place in it of tile t of pass p: a pass of 8 tiles holds two groups of 4 (the
    second's image block its own; a partial group's missing members read on past it)."""
    second = t // 4 if op.tiles == 8 else 0
    rt = op.pass_rt[p] + 4 * second
    block = [b for b in op.qt if b[0] <= rt][-1]
    return block, (rt - block[0]) // 4, t - 4 * second


def _row_tile(op: GemmQOperator, p: int, t: int) -> int:
    """(``_op_half``) The region's row tile of tile t of pass p: pass_rt[p] + t, or (``ptail``: blocks of (first tile,
    passes) of a pt block from row tile 0) pass 2 q + e's pairs q tiles .., their row tiles of parity e."""
    if not op.ptail:
        return op.pass_rt[p] + t
    i = p
    for _, cnt in op.blocks:
        if i < cnt:
            break
        i -= cnt
    q, e = divmod(i, 2)
    first = sum(cnt for _, cnt in op.blocks) and op.blocks[0][0]
    assert first == 0, "a test block of pairs from the region's first tile"
    return 2 * (q * op.tiles + t) + e


def _units(op: GemmQOperator, p: int, kc: int) -> list[int]:
    """The units (header units, then super-block slices) of K chunk kc that pass p reads of its tiles: every one; a
    tail chunk's header units and its row tiles' half of the super-blocks (``Region.tail_half``)."""
    hu = op.hdr_units
    if not op.tail or kc < op.n_kc - 1:
        return list(range(hu + op.nsb))
    s0 = op.tail * (op.region.tail_half(_row_tile(op, p, 0)) if getattr(op, "region", None) is not None else 0)
    return list(range(hu)) + [hu + s0 + i for i in range(op.tail)]


def _expected_b(op: GemmQOperator, c: int, half: int = 0) -> list[np.ndarray]:
    """Word indices (into W) of the L1 weight objects of one token chunk, in consumption order (dequantized tile-major
    tiles: those of the cores of ``half``, its ``tq`` tiles)."""
    words = []
    # (the W argument starts w_skip bytes before the matrix, of two weight streams the larger hdr_skip: unit sl of a
    # tile is at its start - hdr_skip + sl slices in the matrix)
    col = (c * op.col_bytes + op.w_skip - op.hdr_skip) // 4
    tw = op.tile_bytes // 4
    fmt = op.fmt

    def addr(j: int) -> int:  # (the word address of tile j: ``object_tiles`` tiles of an object back to back)
        return col + j // op.object_tiles * tw + j % op.object_tiles * op.nsb * op.slice // 4

    def units(p: int) -> list[list]:
        """Per memtile object of pass p: per tile the word address of each gathered unit row (``None``: the rows
        of a slice from its start; hg > 1: a header unit's rows of the group's chunks, ``GemmQOperator.hg``)."""
        out = []
        if op.hg == 1:
            for kc in range(op.n_kc):
                for sl in _units(op, p, kc):  # (``qt``'s tail chunk: tile t's units from its place in the group on)
                    at = [_qt_member(op, p, t)[2] * op.tail if op.qt and kc == op.n_kc - 1 else 0
                          for t in range(op.tiles)]
                    out.append([addr(_tile(op, c, p, kc, t)) + (sl + at[t]) * op.slice // 4 for t in range(op.tiles)])
            return out
        hw = op.slice // 4 // op.hg  # (a tile's header, words)
        for k0, r in op.hdr_groups:
            rows = []
            for t in range(op.tiles):
                start = []
                for u in range(op.R):  # unit row u: chunk slot q = u / 8, row u % 8 of its header
                    q, su = u // 8, u // 16
                    qa, qb = min(2 * su, r - 1), min(2 * su + 1, r - 1)
                    if q % 2 == 0 or qb == qa:
                        a = col + _tile(op, c, p, k0 + qa, t) * tw + (hw if q % 2 and qb == qa else 0)
                    else:
                        a = col + _tile(op, c, p, k0 + qb, t) * tw
                    start.append(a + (u % 8) * 32)
                rows.append(start)
            out.append(rows)
            for kc in range(k0, k0 + r):
                for sl in range(op.nsb):
                    out.append([col + _tile(op, c, p, kc, t) * tw + hw + sl * op.slice // 4 for t in range(op.tiles)])
        return out

    for p in range(op.passes):
        for base in units(p):
            if op.units:  # (super-block units: one object of the pass's tiles' units, each padded to whole lines)
                uw, pw = op.units // 4, op.unit_pitch // 4
                words.append(np.concatenate([np.r_[base[t] + np.arange(uw), np.zeros(pw - uw, np.int64)]
                                             for t in range(op.tiles)]))
                continue
            for kt in range(4):
                if op.planar and FORMATS[fmt].word_major:  # [word][row g]: word 2 P kt + i of tile row g
                    R, P = op.R, FORMATS[fmt].planes
                    rows = [(g // R, g % R) for g in range(op.n_read)] + [(None, 0)] * (op.n - op.n_read)
                    w = [0 if t is None else base[t] + (2 * P * kt + i) * R + r
                         for i in range(2 * P) for t, r in rows]
                elif op.planar:  # [plane][row g][word ii]: word 2 kt + ii of plane pl of tile row g; padding rows 0
                    R, P, pm = op.R, FORMATS[fmt].planes, FORMATS[fmt].plane_major
                    if op.us > 1:  # (sub-units: gathered rows [sub-unit][tile][row 16])
                        rows = [((g % (op.tiles * 16)) // 16, g // (op.tiles * 16) * 16 + g % 16)
                                for g in range(op.n_read)]
                    else:
                        rows = [(g // R, g % R) for g in range(op.n_read)]
                    rows += [(None, 0)] * (op.n - op.n_read)
                    at = [b if isinstance(b, list) else [b + r * P * 8 for r in range(R)] for b in base]  # (unit rows)
                    w = [0 if t is None else (base[t] + (pl * R + r) * 8 if pm else at[t][r] + pl * 8) + 2 * kt + ii
                         for pl in range(P) for t, r in rows for ii in range(2)]
                elif fmt == "BFP16":  # [16-row block][k8][8-row half][panel of 18 words]
                    w = [base[2 * b + h] + (8 * kt + q) * 18 + e
                         for b in range(op.tiles // 2) for q in range(8) for h in range(2) for e in range(18)]
                else:  # [tile][i % 2][s][row 16]: word (s, i = 2 kt + i % 2) of each row (a word-major slice: [i][s][row])
                    wm = FORMATS[fmt].word_major
                    w = [base[t] + (((2 * kt + il) * 4 + s) * 16 + r if wm else r * 32 + s * 8 + 2 * kt + il)
                         for t in range(half * op.tq, (half + 1) * op.tq)
                         for il in range(2) for s in range(4) for r in range(16)]
                words.append(np.array(w))
    return words


def _in_turns(op: GemmQOperator, strip: list[np.ndarray]) -> list[np.ndarray]:
    """One pass's A objects in the order of the weights: whole, or each weight stream's turn over them
    (``Dataflow.turns``)."""
    n = len(strip) // op.flow.turns
    return [a for t in range(op.flow.turns) for _ in op.geo.weights for a in strip[t * n:(t + 1) * n]]


def _expected_a(op: GemmQOperator, ch: int, row: int) -> list[np.ndarray]:
    """Element indices (bf16 units into A) of one pass's L1 A objects: MAC pop order
    [band][k-step][half][8 x 8 panel] (``k_rep``: per weight k-tile, each plane's)."""
    m, K, kr = op.m, op.KA, op.k_tiles // op.k_rep
    out = []
    for i in range(op.k_tiles):  # panels [token group][k8][36 units]
        kt = i % op.k_rep * kr + i // op.k_rep
        g0 = (ch * op.nrows + row) * (m // 8)
        out.append(np.array([((g0 + 2 * band + h) * (K // 8) + 8 * kt + q) * 36 + u
                             for band in range(m // 16) for q in range(8) for h in range(2) for u in range(36)]))
    return out


# (tag, format, kwargs): tile-major tiles of 1024 columns
CASES = [
    ("BFP16", "BFP16", {"M": 256, "K": 2048, "passes": 2, "silu": True}),  # (Llama BF16's and Flint's gate_up)
    ("Q4_1", "Q4_1", {"M": 256, "K": 2048, "passes": 2, "silu": True}),
    ("Q4_K", "Q4_K", {"M": 64, "K": 2048, "passes": 2, "nrows": 2}),  # (the prefill's nrows of T <= 64)
    ("Q4_K-3B", "Q4_K", {"M": 256, "K": 3072, "passes": 6}),  # a row tile's chunks consecutive, per-pass fills
    ("Q4_K-3B", "Q4_K", {"M": 512, "K": 3072, "passes": 3, "silu": True}),
    ("Q4_K-3B", "Q4_K", {"M": 256, "K": 8192, "passes": 2, "kc_group": 2}),  # down: the decode's activation objects
    # Q4_0 tiles of 1024 columns (Llama 1B Q4_0: the header half a slice, as Q4_K's)
    ("Q4_0-1K", "Q4_0", {"M": 256, "K": 2048, "passes": 3}),
    ("Q4_0-1K", "Q4_0", {"M": 1024, "K": 2048, "passes": 2, "silu": True}),
    ("Q4_K-gu", "Q4_K", {"M": 1024, "K": 1024, "passes": 6, "c_panels": 128}),  # (PARO's gate / up: bf16 panels)
    ("BFP16-pairs", "BFP16", {"M": 1024, "K": 2048, "passes": 1, "pairs": True, "c_panels": 128}),  # (fp32 panels)
]


def _check_l1_q(op: GemmQOperator) -> None:
    assert op._l1_layout() is not None
    _check_l1(op)
    assert op._l1_bytes(op.geo, op.plan) <= 62 * 1024


def _check_l1_qd(op: GemmQdOperator) -> None:
    """The L1 choices are a pure function of the geometry: asking for another token count changes nothing of the
    operator."""
    _check_l1(op)
    geo, plan = op.geo, op.plan
    assert op._plan_l1(geo) == replace(plan, csplit=0)
    for m in (16, 32, 48):
        op._l1_bytes(geo.with_m(m), op._plan_l1(geo.with_m(m)))
        assert (op.geo, op.plan) == (geo, plan)


@pytest.mark.parametrize("tag,fmt,kw", CASES,
                         ids=[f"{t}-" + "-".join(f"{k}{v}" for k, v in kw.items()) for t, _, kw in CASES])
def test_gemm_q_dataflow(tag: str, fmt: str, kw: dict) -> None:
    op = _op3b(fmt=fmt, **kw)
    assert op.c_parts == 1
    df = op.flow
    dm.check_memtile_object(df.b_obj * 4, df.b_wdims)
    dm.check_memtile_object(df.a_obj * 2, df.a_wdims, repeated=df.a_repeat > 1)

    _check_weights(op, df)
    _check_activations(op, df)
    _check_outputs(op, df)
    _check_l1_q(op)


@pytest.mark.parametrize("tiles, passes", [(8, 2), (10, 1)])
def test_gemm_q_router(tiles: int, passes: int) -> None:
    """An MoE router (``moe.gemm.router``): BFP16 tiles against A of two planes (``k_rep``), each weight k-tile
    streamed once and multiplied by both planes' k-tiles; fp32 C of row pairs (``c_pairs``). Two passes: A resident;
    one (Qwen's 10 tiles): A in K chunks."""
    R, S, pitch = 8, 9280, passes * tiles * 8
    op = GemmQOperator(fmt="BFP16", rows=R, M=256, K=2048, N=COLS * pitch, tile_bytes=S, col_bytes=2 * 17 * S,
                       passes=passes, out_cols=[[pitch * c + tiles * R * p for p in range(passes)] for c in range(COLS)],
                       kc=1024, kc_group=2, blocks=((1, passes),), region_rt=1 + passes * tiles, k_rep=2, c_pairs=True,
                       tiles=tiles)
    df = op.flow
    assert df.a_res == (passes > 1) and op.k_tiles == 2 * 2048 // KT and op.m == 64
    dm.check_memtile_object(df.b_obj * 4, df.b_wdims)
    dm.check_memtile_object(df.a_obj * 2, df.a_wdims, repeated=df.a_repeat > 1)
    _check_weights(op, df)
    _check_activations(op, df)


def test_gemm_q_runs() -> None:
    """BFP16 row-group tiles (a PARO checkpoint's F16 shared down: 2 slots of 512 columns in a 9280-byte object) as
    GemmQ tiles of 512 columns, two to an object (``run``)."""
    passes, S = 4, 9280
    out_cols = [[c * 256 + 64 * p for p in range(passes)] for c in range(COLS)]
    op = GemmQOperator(fmt="BFP16", rows=8, M=256, K=512, N=COLS * 256, tile_bytes=S, col_bytes=passes * 4 * S,
                       passes=passes, out_cols=out_cols, kc=512, kc_group=1, run=2)
    df = op.flow
    assert df.b_chain(0) is not None
    dm.check_memtile_object(df.b_obj * 4, df.b_wdims)
    _check_weights(op, df)
    _check_activations(op, df)
    _check_outputs(op, df)
    _check_l1_q(op)


def _check_weights(op: GemmQOperator, df: object) -> None:
    """Weights: column 0 and the last one (the column base offset matters)."""
    w_units = np.arange(op.w_bytes // 2, dtype=np.int64)
    for c in (0, COLS - 1):
        stream = np.concatenate([dm.read(w_units, tap) for _, tap in op.flow.b_taps(c)])
        for _, tap in op.flow.b_taps(c):
            if op.geo.qt_groups == 1:
                dm.check_shim_tap(tap, 2)
            else:  # (two tail tiles' units, each tile's one contiguous run: the BD's wraps split it)
                assert len(tap.sizes) == 4 and tap.strides[-1] == 1 and tap.sizes[-1] // 2 <= dm.SHIM_INNER_WORDS_MAX
        chains = op.flow.b_chain(c)
        if chains is not None:  # one task per block: [repeat (each BD's iteration)][BD of the chain][3 dims]
            parts = []
            for chain in chains:
                reps = chain[0].sizes[0]
                parts.append(np.concatenate([dm.read(w_units, t).reshape(reps, -1) for t in chain], axis=1).reshape(-1))
            assert (np.concatenate(parts) == stream).all(), "the chained fill differs"
        pairs = stream.reshape(-1, 2)
        assert (pairs[:, 1] == pairs[:, 0] + 1).all() and (pairs[:, 0] % 2 == 0).all(), "weights move in words"
        # the memtile object in b_parts segments, each written with b_wdims; segment h read to the cores of half h
        nparts = df.b_parts
        segs = dm.receive(pairs[:, 0] // 2, df.b_obj // nparts, df.b_wdims)
        for h in range(nparts):
            l1 = dm.receive(dm.send(segs[h::nparts], df.b_rdims), df.b_l1)
            want = _expected_b(op, c, h)
            assert len(l1) == len(want)
            for i, (got, exp) in enumerate(zip(l1, want)):
                assert (got == exp).all(), f"column {c}, half {h}: weight object {i} differs"


def _check_activations(op: GemmQOperator, df: object) -> None:
    """Every core row of every token chunk, all passes."""
    a_units = np.arange(op.M * op.a_K * 9 // 16, dtype=np.int64)
    for ch in range(op.mc):
        for row in range(op.nrows):
            tap = op.flow.a_tap(ch, row)
            dm.check_shim_tap(tap, 2)
            l2 = dm.receive(dm.read(a_units, tap), df.a_obj, df.a_wdims)
            l1 = dm.receive(dm.send(l2, None, repeat=df.a_repeat), df.a_l1)
            want = _in_turns(op, _expected_a(op, ch, row)) * op.passes
            assert len(l1) == len(want), (len(l1), len(want))
            for i, (got, exp) in enumerate(zip(l1, want)):
                assert (got == exp).all(), f"chunk {ch} row {row}: A object {i} differs"


def _check_outputs(op: GemmQOperator, df: object) -> None:
    """Outputs: numbered per (chunk, pass, core row, element) in the kernel's C layout (``w_res``: per pass, then
    chunk)."""
    m, no, N = op.m, op.n_out, op.N
    c_len = op.c_elems
    order = [(ch, p) for p in range(op.passes) for ch in range(op.mc)] if op.w_res else [(ch, None) for ch in range(op.mc)]
    for c in (0, COLS - 1):
        C = np.full(c_len, -1, np.int64)
        expect = np.full(c_len, -1, np.int64)
        uid = 0
        for ch, only in order:
            objs = []  # per core row, per C object (halves: two per pass)
            for row in range(op.nrows):
                objs.append([])
                for p, col0 in enumerate(op.flow.c_out_cols(c)):
                    if only is not None and p != only:
                        continue
                    ids = uid + np.arange(df.c_l1)
                    uid += df.c_l1
                    objs[row].append(ids)
                    t0 = (ch * op.nrows + row) * m
                    cols = col0 + np.arange(no)
                    if op.carry is not None:  # windows of win columns from each row (into the next row or the
                        # object's tail) at the pass's line boundary; a later pass overwrites
                        start = col0 - op.carry[p][0]
                        assert start % LINE == 0 and op.win % LINE == 0 and N % LINE == 0
                        for tok in range(m):
                            expect[(t0 + tok) * N + start + np.arange(op.win)] = ids[tok * op.n_c + np.arange(op.win)]
                    elif op.c_panels and op.c_pairs:  # fp32 panels [group][column][token 8][8] (128 units), as they lie
                        for g in range(m // 8):
                            dst = (t0 // 8 + g) * 8 * N + col0 * 8
                            expect[dst:dst + 128] = ids[128 * g:128 * (g + 1)]
                    elif op.c_panels:  # bf16 panels [group][col block][c_panels units], the C object's first
                        v = ids.reshape(m // 8, no // 8, 64)
                        for g in range(m // 8):
                            for j in range(no // 8):
                                dst = ((t0 // 8 + g) * (N // 8) + cols[8 * j] // 8) * op.c_panels
                                expect[dst:dst + 64] = v[g, j]
                    elif op.c_bfp16:  # panels [group][col block][36 units] (two parts: [part][group][...], a
                        # group's row of both parts' panels in C; ``ptail``: a pass pair's even and odd tiles' two in turn)
                        v = ids.reshape(op.c_parts, m // 8, no // 8, 36)
                        v = (v.reshape(op.c_parts, m // 8, -1, 72).transpose(1, 2, 0, 3) if op.ptail else
                             v.transpose(1, 0, 2, 3))
                        v = v.reshape(m // 8, -1, 36)
                        cols = col0 + np.arange(no * op.c_parts)
                        for g in range(m // 8):
                            for j in range(no * op.c_parts // 8):
                                dst = ((t0 // 8 + g) * (N // 8) + cols[8 * j] // 8) * 36
                                expect[dst:dst + 36] = v[g, j]
                    elif op.c_pack:  # row-major rows of n_c columns, the first n_out reach C
                        v = ids.reshape(m, op.n_c)[:, :no]
                        for tok in range(m):
                            expect[(t0 + tok) * N + cols] = v[tok]
                    else:  # 8x8 row-major sub-blocks [token panel][col block][8][8]
                        v = ids.reshape(m // 8, no // 8, 8, 8).transpose(0, 2, 1, 3).reshape(m, no)
                        for tok in range(m):
                            expect[(t0 + tok) * N + cols] = v[tok]
            # (the memtile walks each core's segment of the join)
            stream = dm.send([seg for obj in dm.join(objs) for seg in np.split(obj, op.nrows)], df.c_dims)
            pos = 0
            for tap in op.flow.c_taps(ch, c, only):
                dm.check_shim_tap(tap, 2)
                n = int(np.prod(tap.sizes))
                dm.write(C, tap, stream[pos:pos + n])
                pos += n
            assert pos == stream.size, "the drains consume the whole C stream"
        assert (C == expect).all(), f"column {c}: C layout differs at {np.flatnonzero(C != expect)[:4]}"


def test_walk_offsets_outer_loop() -> None:
    """An object longer than its walk: the outermost dimension keeps stepping; padding inserts -1."""
    from artlite.iron.taplib import TensorAccessPattern

    walk = TensorAccessPattern((32,), 0, [2, 2], [8, 1])
    assert dm.walk_offsets(walk, 8).tolist() == [0, 1, 8, 9, 16, 17, 24, 25]
    assert dm.walk_offsets(walk.pad([(0, 0), (0, 1)]), 4).tolist() == [0, 1, -1, 8, 9, -1]


def test_check_shim_tap() -> None:
    from artlite.iron.taplib import TensorAccessPattern

    dm.check_shim_tap(TensorAccessPattern((4096,), 0, [2, 2046], [2048, 1]), 2)
    dm.check_shim_tap(TensorAccessPattern((8192,), 0, [2, 4096], [4096, 1]), 2)  # contiguous: one linear run
    with pytest.raises(ValueError):
        dm.check_shim_tap(TensorAccessPattern((16384,), 0, [2, 4096], [8192, 1]), 2)


# planar tiles (GemmQd): (format, rows, tile bytes, columns, kwargs)
CASES_PLANAR = [
    ("Q5_K", 13, 9280, 1024, {"M": 192, "K": 2048, "tiles": 10, "blocks": ((0, 4),), "region_rt": 40, "silu": True,
                              "lines": True}),  # (a pass's halves in one C object)
    ("Q5_K", 13, 9280, 1024, {"M": 64, "K": 3072, "tiles": 10, "blocks": ((0, 3),), "region_rt": 30, "silu": True,
                              "mac_rows": 1}),
    ("Q4_1", 14, 9280, 1024, {"M": 128, "K": 8192, "tiles": 4, "blocks": ((0, 7),), "region_rt": 28, "kc_group": 2,
                              "mac_rows": 2}),
    ("Q6_K", 11, 9280, 1024, {"M": 192, "K": 3072, "tiles": 6, "blocks": ((0, 2),), "region_rt": 12}),
    # whole-line drains (passes of 66 columns: carries of 0, 2, 4, 6 columns; of 65 rows and a zero column, in blocks)
    ("Q6_K", 11, 9280, 1024, {"M": 288, "K": 2048, "tiles": 6, "blocks": ((0, 4),), "region_rt": 24, "m": 96,
                              "lines": True}),
    ("Q5_K", 13, 9280, 1024, {"M": 192, "K": 2048, "tiles": 5, "blocks": ((0, 4), (20, 1), (25, 1)), "region_rt": 30,
                              "lines": True}),
    # SiLU groups whose padding rows reach the MMUL (Q6_K's d chunks; a half-slice Q4 header): outputs dropped
    ("Q6_K", 11, 9280, 1024, {"M": 144, "K": 3072, "tiles": 12, "blocks": ((0, 2),), "region_rt": 24, "silu": True,
                              "m": 48}),
    ("Q4_1", 14, 9280, 1024, {"M": 96, "K": 3072, "tiles": 10, "blocks": ((0, 2),), "region_rt": 20, "silu": True,
                              "m": 48, "mac_rows": 2}),
    # word-major tiles ([word][row]: Q2_K, Q3_K, Q2_0; header units from before the tile, row-direct)
    ("Q2_K", 26, 9408, 1024, {"M": 192, "K": 3072, "tiles": 3, "blocks": ((0, 2), (6, 1)), "region_rt": 9}),
    ("Q2_K", 26, 9408, 1024, {"M": 192, "K": 3072, "tiles": 5, "blocks": ((0, 2),), "region_rt": 10, "silu": True}),
    ("Q3_K", 21, 9408, 1024, {"M": 192, "K": 8192, "tiles": 4, "blocks": ((0, 3),), "region_rt": 12, "kc_group": 2}),
    ("Q3_K", 22, 9856, 1024, {"M": 128, "K": 2048, "tiles": 6, "blocks": ((0, 2),), "region_rt": 12, "silu": True,
                              "mac_rows": 2}),
    ("Q2_0", 32, 9280, 1024, {"M": 192, "K": 2048, "tiles": 3, "blocks": ((0, 2), (6, 1)), "region_rt": 9}),
    ("Q2_0", 32, 9280, 1024, {"M": 192, "K": 2048, "tiles": 4, "blocks": ((0, 2),), "region_rt": 8, "silu": True}),
    # Gemma's Q4_0 tiles of 32 rows x 512 columns: 16-row sub-units, a header unit per 4 K chunks (groups of 4 and 1)
    ("Q4_0", 32, 9216, 512, {"M": 288, "K": 2560, "tiles": 2, "blocks": ((0, 5),), "region_rt": 10, "m": 96}),
    ("Q4_0", 32, 9216, 512, {"M": 288, "K": 2560, "tiles": 4, "blocks": ((0, 3),), "region_rt": 12, "silu": True,
                             "m": 96}),
    ("Q4_0", 32, 9216, 512, {"M": 288, "K": 4096, "tiles": 2, "blocks": ((0, 2),), "region_rt": 4, "kc_group": 4,
                             "m": 96}),
    ("Q4_0", 32, 9216, 512, {"M": 288, "K": 512, "tiles": 2, "blocks": ((0, 3),), "region_rt": 6, "m": 96}),
    # super-block units (Q8_0 of 1024 columns: 8-row tiles, 2176-byte units; IQ3_XXS: 2320 bytes, padded to 2336)
    ("Q8_0", 8, 9280, 1024, {"M": 192, "K": 2048, "tiles": 8, "blocks": ((0, 2), (16, 1)), "region_rt": 24}),
    ("Q8_0", 8, 9280, 1024, {"M": 64, "K": 3072, "tiles": 4, "blocks": ((0, 3),), "region_rt": 12, "mac_rows": 1}),
    # (Gemma's Q8_0 of 16 rows x 512 columns: 4352-byte units, read in halves; chunk groups of 5 and 1)
    ("Q8_0", 16, 9216, 512, {"M": 192, "K": 2560, "tiles": 4, "blocks": ((0, 3),), "region_rt": 12}),
    ("Q8_0", 16, 9216, 512, {"M": 192, "K": 2560, "tiles": 3, "blocks": ((0, 2), (6, 1)), "region_rt": 9,
                             "kc_group": 1}),
    # (IQ4_XS: 16-row tiles of 2176-byte units; IQ3_S: 20 rows, 2304-byte units, a SiLU group of 7 tiles)
    ("IQ4_XS", 16, 9280, 1024, {"M": 192, "K": 2048, "tiles": 4, "blocks": ((0, 2), (8, 1)), "region_rt": 12}),
    ("IQ4_XS", 16, 9280, 1024, {"M": 192, "K": 2048, "tiles": 8, "blocks": ((0, 2),), "region_rt": 16, "silu": True}),
    ("IQ4_NL", 16, 9280, 1024, {"M": 64, "K": 3072, "tiles": 8, "blocks": ((0, 2),), "region_rt": 16, "mac_rows": 1}),
    ("IQ3_S", 20, 9280, 1024, {"M": 192, "K": 2048, "tiles": 6, "blocks": ((0, 2),), "region_rt": 12}),
    ("IQ3_S", 20, 9280, 1024, {"M": 192, "K": 2048, "tiles": 7, "blocks": ((0, 2),), "region_rt": 14, "silu": True}),
    # (gpt-oss: MXFP4 experts' 64 rows of 16-row units and Q5_0's planes of 13 rows, a K of 3 chunks)
    ("MXFP4", 16, 9280, 1024, {"M": 192, "K": 3072, "tiles": 4, "blocks": ((0, 2),), "region_rt": 8}),
    ("Q5_0", 13, 9280, 1024, {"M": 192, "K": 3072, "tiles": 4, "blocks": ((0, 2),), "region_rt": 8}),
    ("Q5_1", 12, 9280, 1024, {"M": 192, "K": 2048, "tiles": 5, "blocks": ((0, 2),), "region_rt": 10}),
    # (Inkling's ``Region.qt`` input, 2304 = 2 chunks of 1024 and a super-block, groups of 4 row tiles: passes of a
    # group, of two groups over two image blocks, and one pass of a group and half of a second)
    ("Q8_0", 8, 9280, 1024, {"M": 192, "K": 2304, "tiles": 4, "blocks": ((0, 4),), "region_rt": 36,
                             "qt": ((0, 0, 8), (8, 18, 8))}),
    ("Q8_0", 8, 9280, 1024, {"M": 192, "K": 2304, "tiles": 8, "blocks": ((0, 2),), "region_rt": 36,
                             "qt": ((0, 0, 8), (8, 18, 8))}),
    ("Q8_0", 8, 9280, 1024, {"M": 192, "K": 2304, "tiles": 8, "blocks": ((0, 1),), "region_rt": 14,
                             "qt": ((0, 0, 6),)}),
]


@pytest.mark.parametrize("fmt,R,S,kc,kw", CASES_PLANAR,
                         ids=[f"{f}-r{r}-kc{k}-" + "-".join(f"{a}{v}" for a, v in kw.items() if a != "blocks")
                              for f, r, _, k, kw in CASES_PLANAR])
def test_gemm_qd_planar_dataflow(fmt: str, R: int, S: int, kc: int, kw: dict) -> None:
    """The planar gather: [plane][row] k-tile objects of the pass's rows (any row count, zero-padded to the
    MMUL's n), blocks of passes, packed C rows (odd row counts: one column more; whole-line windows), SiLU passes of
    whole groups."""
    op = _op_planar(fmt, R=R, S=S, kc=kc, **kw)
    assert op.planar and (op.carry is not None or op.c_parts == 2) == kw.get("lines", False)
    df = op.flow
    dm.check_memtile_object(df.b_obj * 4, df.b_wdims)
    dm.check_memtile_object(df.a_obj * 2, df.a_wdims, repeated=df.a_repeat > 1)
    _check_weights(op, df)
    _check_activations(op, df)
    _check_outputs(op, df)
    _check_l1_qd(op)


# (gate format, rows, up format, rows, m, K, groups of 128 rows a column, A resident): two weight streams
CASES_UP = [("Q4_K", 16, "Q6_K", 11, 96, 4096, 6, True), ("IQ3_S", 20, "IQ4_XS", 16, 64, 2048, 4, True),
            ("Q4_K", 16, "Q6_K", 11, 96, 5120, 8, False), ("Q3_K", 21, "Q4_K", 16, 96, 6144, 3, False),
            ("Q8_0", 8, "BFP16", 8, 64, 2048, 1, True), ("Q8_0", 8, "Q6_K", 11, 64, 2048, 1, True)]  # (one pass)


@pytest.mark.parametrize("fmt,R,fmt2,R2,m,K,passes,resident", CASES_UP,
                         ids=[f"{a}+{b}-K{k}" for a, _, b, _, _, k, *_ in CASES_UP])
def test_gemm_qd_two_streams(fmt: str, R: int, fmt2: str, R2: int, m: int, K: int, passes: int, resident: bool) -> None:
    """Gate and up rows of two formats: a column's fills give each stream its tiles, in turns of equal parts of K, and A
    follows the turns."""
    S, kc = 9280, 1024
    na, nb = -(-64 // R), -(-64 // R2)
    op = GemmQdOperator(fmt=fmt, rows=R, up=(fmt2, R2, 1), M=6 * m, m=m, K=K, N=COLS * passes * 64, tile_bytes=S,
                        col_bytes=passes * (na + nb) * (K // kc) * S, passes=passes, silu=True, c_bfp16=True, kc=kc,
                        out_cols=[[c * passes * 64 + 64 * p for p in range(passes)] for c in range(COLS)],
                        kc_group=K // kc, tiles=na + nb, region_rt=passes * (na + nb), blocks=((0, passes),))
    df, streams = op.flow, op.geo.weights
    assert df.a_res == resident and df.turns == (1 if resident else K // kc) and len(streams) == 2
    w_units = np.arange(op.w_bytes // 2, dtype=np.int64)
    for c in (0, COLS - 1):
        got: list[list[np.ndarray]] = [[], []]
        for task in df.b_tasks(c):
            assert {tap.sizes[0] for _, tap in task} == {passes}, "a task's BDs iterate over the block's passes"
            fills = [(i, dm.read(w_units, tap).reshape(passes, -1)) for i, tap in task]
            order = [i for i, _ in itertools.groupby(fills, key=lambda f: f[0])]
            assert order == [0, 1] * df.turns, "the streams alternate"
            for i in (0, 1):
                turns = [sum(f.shape[1] for _, f in g) for j, g in itertools.groupby(fills, key=lambda f: f[0]) if j == i]
                assert len(set(turns)) == 1, "equal turns"
                got[i].append(np.concatenate([f for j, f in fills if j == i], axis=1).reshape(-1))
        for geo, words in zip(streams, got, strict=True):
            flow = Dataflow.make(geo)
            pairs = np.concatenate(words).reshape(-1, 2)
            assert (pairs[:, 1] == pairs[:, 0] + 1).all() and (pairs[:, 0] % 2 == 0).all(), "weights move in words"
            l1 = dm.receive(dm.send(dm.receive(pairs[:, 0] // 2, flow.b_obj, flow.b_wdims), flow.b_rdims), flow.b_l1)
            want = _expected_b(geo, c)
            assert len(l1) == len(want) and all((a == b).all() for a, b in zip(l1, want, strict=True)), (c, geo.fmt)
    _check_activations(op, df)
    _check_outputs(op, df)


# (format, rows, tile bytes, kc, kwargs): weight-resident passes (``w_res``)
CASES_W_RES = [
    # Qwen4's output projections (Q8_0 tiles of 8 rows, chunk groups of 2: a chained fill of 4 BDs per pass)
    ("Q8_0", 8, 9280, 1024, {"M": 864, "K": 4096, "tiles": 8, "blocks": ((0, 4),), "region_rt": 32, "kc_group": 2,
                             "m": 96}),
    ("Q8_0", 8, 9280, 1024, {"M": 576, "K": 2048, "tiles": 2, "blocks": ((0, 1),), "region_rt": 2, "m": 96}),
    ("Q3_K", 22, 9856, 1024, {"M": 288, "K": 2048, "tiles": 6, "blocks": ((0, 2),), "region_rt": 12, "m": 48}),  # (walks)
]


@pytest.mark.parametrize("fmt,R,S,kc,kw", CASES_W_RES,
                         ids=[f"{f}-r{r}-" + "-".join(f"{a}{v}" for a, v in kw.items() if a != "blocks")
                              for f, r, _, _, kw in CASES_W_RES])
def test_gemm_qd_w_res(fmt: str, R: int, S: int, kc: int, kw: dict) -> None:
    """Weight-resident passes (``w_res``): each pass's weights in one memtile object, filled once and sent once per
    token chunk; A per pass and chunk in K chunks; C drained per pass and chunk."""
    op = _op_planar(fmt, R=R, S=S, kc=kc, w_res=True, **kw)
    df = op.flow
    assert not df.a_res and df.a_repeat == 1 and df.b_repeat == op.mc > 1
    dm.check_memtile_object(df.b_obj * 4, df.b_wdims)
    dm.check_memtile_object(df.a_obj * 2, df.a_wdims)
    w_units = np.arange(op.w_bytes // 2, dtype=np.int64)
    for c in (0, COLS - 1):
        want = _expected_b(op, c)
        per = len(want) // op.passes
        for p, chain in enumerate(df.w_fills(c)):
            for tap in chain:
                dm.check_shim_tap(tap, 2)
            pairs = np.concatenate([dm.read(w_units, tap) for tap in chain]).reshape(-1, 2)
            assert (pairs[:, 1] == pairs[:, 0] + 1).all() and (pairs[:, 0] % 2 == 0).all(), "weights move in words"
            (obj,) = dm.receive(pairs[:, 0] // 2, df.b_obj, df.b_wdims)
            l1 = dm.receive(dm.send([obj], df.b_rdims, repeat=df.b_repeat), df.b_l1)
            exp = want[p * per:(p + 1) * per] * op.mc
            assert len(l1) == len(exp), (len(l1), len(exp))
            for i, (got, e) in enumerate(zip(l1, exp)):
                assert (got == e).all(), f"column {c}, pass {p}: weight object {i} differs"
    a_units = np.arange(op.M * op.a_K * 9 // 16, dtype=np.int64)
    for ch in range(op.mc):
        for row in range(op.nrows):
            tap = df.a_tap(ch, row)
            dm.check_shim_tap(tap, 2)
            l1 = dm.receive(dm.send(dm.receive(dm.read(a_units, tap), df.a_obj, df.a_wdims)), df.a_l1)
            want = _expected_a(op, ch, row)
            assert len(l1) == len(want) and all((g == e).all() for g, e in zip(l1, want)), f"chunk {ch} row {row}"
    _check_outputs(op, df)
    _check_l1_qd(op)


def _op_half(fmt: str, *, R: int, S: int, M: int, blocks: list[tuple[int, bool]], silu: bool = False,
             tiles: int = 0, planar_dq: bool = False, **kw: object) -> GemmQOperator:
    """A GEMM of the K = 2560 region (3 chunks of 1024 columns, ``decode.image.Region.half``) of ``blocks`` (row tiles,
    paired: ``Block.pt``) as ``prefill.gemm`` plans it: passes of ``tiles`` row tiles of every block (a paired one's
    in pass pairs, ``ptail``: its even then its odd row tiles), the operator's ``region`` the image's."""
    bl = [Block(f"b{i}", ("t",), np.zeros((COLS, n * R), np.int64), fmt, R, pt=pt) for i, (n, pt) in enumerate(blocks)]
    region = Region(0, "x", bl, 3, 3, S, 1024, offset=0, col_stride=0, half=True)
    tiles = tiles or 64 // R
    col_bytes = region.n_t * S
    if any(b.pt for b in bl):
        assert len(bl) == 1 and bl[0].tiles % (2 * tiles) == 0
        passes = bl[0].tiles // tiles
        kw.update(ptail=True, blocks=((0, passes),), region_rt=region.n_t)
    else:
        passes_b = [-(-b.tiles // tiles) for b in bl]
        passes = sum(passes_b)
        kw.update(blocks=tuple((region.rt0[b.name], n) for b, n in zip(bl, passes_b)), region_rt=region.n_rt)
    step = 32 if silu else tiles * R + tiles * R % 2
    pitch = -(-passes * step // 64) * 64
    out_cols = [[c * pitch + step * p for p in range(passes)] for c in range(COLS)]
    cls = GemmQdOperator if planar_dq else GemmQOperator
    op = cls(fmt=fmt, rows=R, M=M, K=2560, N=COLS * pitch, tile_bytes=S, col_bytes=col_bytes, passes=passes,
             out_cols=out_cols, silu=silu, c_bfp16=silu, kc=1024, kc_group=3, **({"tiles": tiles} if tiles != 64 // R
                                                                                 or planar_dq else {}), **kw)
    op.region = region
    return op


CASES_HALF = [
    # (unpaired: every row tile's tail tile read for its first half, as today's padded tiles less the zero half)
    ("Q4_K", 16, 9280, {"M": 256, "blocks": [(8, False)]}),
    ("Q4_K", 16, 9280, {"M": 512, "blocks": [(12, False)], "silu": True, "lines": True}),
    ("BFP16", 8, 9280, {"M": 256, "blocks": [(16, False)]}),
    ("Q4_0", 16, 9280, {"M": 256, "blocks": [(8, False), (4, False)]}),
    ("Q6_K", 11, 9280, {"M": 192, "blocks": [(13, False), (4, False)], "tiles": 6, "planar_dq": True, "c_pack": True,
                        "m": 64}),
    ("Q4_K", 16, 9280, {"M": 192, "blocks": [(8, False), (4, False)], "planar_dq": True, "c_pack": True, "m": 64}),
    # (pairs: gate / up's pass pairs, a pair's even and odd row tiles the two parts of a C object)
    ("Q4_K", 16, 9280, {"M": 512, "blocks": [(16, True)], "silu": True, "lines": True}),
    ("Q4_K", 16, 9280, {"M": 256, "blocks": [(24, True)], "silu": True, "lines": True}),
    ("Q4_0", 16, 9280, {"M": 512, "blocks": [(16, True)], "silu": True, "lines": True}),
]


@pytest.mark.parametrize("fmt,R,S,kw", CASES_HALF, ids=[f"{f}-" + "-".join(f"{k}{v}" for k, v in kw.items())
                                                       .replace(" ", "") for f, _, _, kw in CASES_HALF])
def test_gemm_half_dataflow(fmt: str, R: int, S: int, kw: dict) -> None:
    """A K of half a chunk short (``decode.image.Region.half``): per pass 2 chunks and the tail tile's header units and
    first super-blocks (40 k-tiles); a block of pairs (``Block.pt``) in pass pairs (``ptail``): the even pass's tiles,
    then the odd one's, the tail tile's second half for the odd row tiles, at the region's tile indices; their two
    parts of a C object's panels in the output's order."""
    op = _op_half(fmt, R=R, S=S, **kw)
    assert op.tail == 2 and op.k_tiles == 40 and op.n_kc == 3
    df = op.flow
    dm.check_memtile_object(df.b_obj * 4, df.b_wdims)
    dm.check_memtile_object(df.a_obj * 2, df.a_wdims, repeated=df.a_repeat > 1)
    assert sum(map(len, df.b_chain(0))) <= 14
    _check_weights(op, df)
    _check_activations(op, df)
    _check_outputs(op, df)
    _check_l1(op)


def _check_l1(op: GemmQOperator) -> None:
    """The pinned layout of each role's buffers (a GemmQ core: ``_buffers``; GemmQd: the MAC cores' and the
    dequantizing core's, which share the D objects' addresses): 64-byte aligned, inside the core's memory, disjoint."""
    layout = op._l1_layout()
    if layout is None:
        return
    mac = op._buffers(op.geo, op.plan)
    if op.plan.csplit:  # (the C tiles in halves: ``acc`` and ``accb`` hold the first, ``acch`` and ``accbh`` the second)
        mac |= {k: (1, op.m * op.nm) for k in ("acc", "accb", "acch", "accbh")}
    else:
        mac["accb"] = mac["acc"]
    roles = [mac] + ([op._dq_buffers(op.geo, op.plan.b_depth)] if op.DQ_CORE else [])
    for sizes in roles:
        spans = []
        for name, addrs in layout.items():
            if name in sizes:
                spans += [(a, a + sizes[name][1], name) for a in addrs]
        spans.sort()
        for a, end, name in spans:
            assert a % 64 == 0 and 0 <= a and end <= 0x10000, (name, a, end)
        for (a0, e0, n0), (a1, _, n1) in itertools.pairwise(spans):
            assert e0 <= a1, (n0, a0, e0, n1, a1)


HALF_FILES = {"embedding-4B": (qwen3_gguf, "embedding-4B", (0, 4)), "kev": (decision_gguf, "kev", (0, 3)),
              "minicpmv-1B": (minicpmv_gguf, None, (0, 3)), "d3-lite": (decision_gguf, "d3-lite", (0, 3))}


# (MiniCPM-V 1B's and d3-lite's half regions are only down: pairs change nothing there)
HALF_CASES = [(n, p) for n in HALF_FILES for p in (False, True) if p <= (n in ("embedding-4B", "kev"))]


@pytest.mark.parametrize("name,pairs", HALF_CASES,
                         ids=[f"{n}-{'pairs' if p else 'unpaired'}" if n in ("embedding-4B", "kev") else n
                              for n, p in HALF_CASES])
def test_gemm_half_plans(name: str, pairs: bool) -> None:
    """The prefill's GEMMs of a file's half regions (``decode.image.Region.half``; Qwen3-Embedding-4B's qkv: Q4_K and a
    planar Q6_K v, gate_up; Kev-4B's gdn_in and attn_in: planar Q8_0, gate_up; ``pairs``: gate / up in pass pairs;
    MiniCPM-V 1B's and d3-lite's down of 3584: Q4_K / Q6_K, planar Q8_0) as ``prefill.gemm.plan_phase`` plans them at
    256 tokens, each region separately (region-major, with the image's tile indices), against the walks of its
    ``Region.tile`` and ``tail_half``."""
    fn, key, layers = HALF_FILES[name]
    path = fn(key) if key else fn()
    require(path)
    g = GGUFFile(path)
    img = (LlamaImage if name == "embedding-4B" else QwenImage)(g, layers=list(layers), vocab=COLS * 64, pairs=pairs)
    stub = SimpleNamespace(cfg=img.cfg, region=img.region)  # (gate / up's C: down's K_in)
    n = 0
    for r in img.regions:
        if not r.half or r.name == "lm":
            continue
        region = Region(r.layer, r.name, r.blocks, r.n_kc, r.kc_group, r.tile_bytes, r.kc, half=True)
        region.col_stride = region.col_bytes
        pitch = PG.d_pitch(img, 256) if r.name in PG.OUT else 0
        for gm in PG.plan_phase(stub, region, 256, pitch=pitch).gemms:
            op = gm.op
            assert op.tail == 2 and op.k_tiles == 8 * (2 * r.n_kc - 1) and op.ptail == (pairs and r.name == "gate_up")
            op.region = region
            n += 1
            df = op.flow
            dm.check_memtile_object(df.b_obj * 4, df.b_wdims)
            assert sum(map(len, df.b_chain(0))) <= 14
            _check_weights(op, df)
            _check_activations(op, df)
            _check_outputs(op, df)
    assert n >= (4 if name in ("embedding-4B", "kev") else 2)


@pytest.mark.parametrize(("fmt", "R", "m", "passes", "gb"),
                         [("Q6_K", 11, 48, 6, 264), ("Q5_K", 13, 32, 5, 260), ("Q8_0", 8, 48, 8, 256),
                          ("Q4_K", 16, 32, 4, 256)])
def test_gemm_c_u8_bricks(fmt: str, R: int, m: int, passes: int, gb: int) -> None:
    """``c_u8``'s bricks (Qwen4's HC up): what ``c_chain`` writes, ``HcMixOperator``'s shim read and memtile walks give
    its cores as each stream's gates of 8 tokens in token order."""
    G, tiles, pitch, M, T = 4, 4, 1056, 288, 256
    step = tiles * G * R  # (a pass's bytes of a token)
    op = GemmQdOperator(fmt=fmt, rows=R, M=M, K=1024, N=COLS * pitch, tile_bytes=9280, col_bytes=passes * tiles * 9280,
                        passes=passes, out_cols=[[c * pitch + step * p for p in range(passes)] for c in range(COLS)],
                        kc=1024, kc_group=1, tiles=tiles, groups=G, slots=G, c_pack=True, c_u8=True, mac_rows=3, m=m)
    N, rows = op.N // 2, op.nrows * op.m  # (bf16 units a token row; tokens of a chunk)
    hg = np.full(op.flow.c_elems, -1, np.int64)
    token = np.arange(op.M)[:, None] * N  # (a value's id: its token's row and place in it)
    for c in range(COLS):
        for ch in range(op.mc):
            (tap,) = op.flow.c_chain(ch, c)
            dm.check_shim_tap(tap, 2)
            sent = [token[ch * rows:(ch + 1) * rows] + o // 2 + np.arange(step // 2) for o in op.out_cols[c]]
            dm.write(hg, tap, np.stack(sent).reshape(-1))  # (the memtile's stream: [pass][token][the pass's bytes])
    mix = HcMixOperator(T=T, g_pitch=pitch, g_blk=gb, g_pass=step)
    g_in, g_out = mix.gate_walks()
    gg = 8 * mix.passes * step // 2  # (a token group's)
    dm.check_memtile_object(2 * gg * 2, g_in)
    for c in range(COLS):
        tap = mix.gate_tap(c)
        assert tap.sizes[-1] // 2 <= dm.SHIM_INNER_WORDS_MAX  # (the BD's runs: a brick's longer one is split)
        got = dm.send(dm.receive(dm.read(hg, tap), gg, g_in), g_out).reshape(T // 8, 4, 32, 8, 4)
        for s in range(4):
            first = (c * pitch + s * gb) // 2
            want = token[:T].reshape(T // 8, 1, 8, 1) + first + np.arange(32 * 4).reshape(32, 1, 4)
            assert np.array_equal(got[:, s], want), (c, s)
