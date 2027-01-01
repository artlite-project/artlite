"""GemmQ's / GemmQd's data movement: the shim taps of the weight fills, the A strips and the C drains, and the memtile
walks of the FIFOs (``Dataflow``), pure host arithmetic over a ``Geometry`` that ``tests/gemm/test_dma.py`` checks
against the layout the kernels expect.

B (weights; of two formats: a stream each, ``b_tasks``): shim -> memtile objects of ``b_obj`` words (one super-block
slice of the pass's tiles, written with ``b_wdims``) -> L1 objects of ``b_l1`` words (one 64-k tile, sent with
``b_rdims``, which may zero-pad it) to the column's cores (``b_parts`` = 2: the memtile object in two segments, each
written with ``b_wdims``, segment h read with ``b_rdims`` to the cores of half h). A: shim -> memtile objects of
``a_obj`` (bfp16 panels: the row's strip if ``a_res``, sent ``a_repeat`` times, else K chunks; written with ``a_wdims``
in MAC pop order) -> L1 objects of ``a_l1`` (one k-tile). Two weight streams take turns over the strip: one each per
pass over a resident one, else one each per K chunk (``turns`` a pass), which the memtile sends to both. A resident
strip is a ring of ``a_pieces`` pieces (``l1_layout.ring_pools``): the next token chunk's comes in behind the last pass
over this one's.
C: each core's objects of ``c_l1`` joined in the memtile, sent to the shim with ``c_dims``. Sizes in elements of the
FIFO object types: weights i32 words, A and C bf16 units.

The weights of all passes come as one chained task per column and token chunk where a fill per pass would need a task
each (``b_chain``): per-pass groups blew the prefill's control code past a 64 MB heap BO, and more than ``SHIM_QUEUE``
queued fills on a channel stall the controller before the A fills are issued (a hang).
"""

import itertools
from dataclasses import dataclass

from ..formats import FORMATS, KT, slot
from ..iron.taplib import TensorAccessPattern
from ..operators.design import MAX_BD_ITER, MAX_CHAIN_BDS, stream_walk
from .geometry import U8_BRICK, Geometry, MemtileError

# Bytes of a core row's A strip kept in its memtile: a ring of ``a_pieces`` pieces (a BD each, whose locks count the
# passes), or one object that a BD repeat resends per pass (``a_split``, an odd number of k-tiles: depth x repeat BDs
# within 24 per channel, the object in one BD of < 512 KB, a 17-bit length: 442 KB strips run)
A_RESIDENT_MAX = 448 * 1024
MEMTILE_BYTES = 512 * 1024


@dataclass(frozen=True)
class Dataflow:
    """The walks of a GEMM's FIFOs (the fields) and the taps of its runtime sequence (the methods), of the geometry
    ``geo``."""

    geo: Geometry
    b_obj: int
    b_l1: int
    b_wdims: TensorAccessPattern | None
    b_rdims: TensorAccessPattern | None
    b_parts: int  # (pair: the memtile object in 2 segments, each written with b_wdims and read with b_rdims)
    a_res: bool
    a_obj: int
    a_l1: int
    a_wdims: TensorAccessPattern | None
    a_repeat: int
    a_pieces: int
    turns: int  # (two weight streams: the turns that each takes in a pass, over K / turns)
    c_l1: int
    c_l2: int  # (the memtile's C objects: 2, or 1 where the A strip is resident only beside one)
    c_dims: TensorAccessPattern | None
    b_repeat: int  # (``w_res``: the pass's weight object sent once per token chunk)

    @classmethod
    def make(cls, geo: Geometry) -> "Dataflow":
        """The walks of ``geo`` (its tokens per core row ``m`` chosen)."""
        assert geo.m, "the walks scale with the tokens per core row"
        m, K, no = geo.m, geo.KA, geo.n_out
        r = t = 8
        cb = geo.c_bfp16
        noperm = "noperm" in geo.ablate
        obj_w = geo.tiles * geo.slice // 4  # words per memtile object (the pass's tiles x one slice)
        rpad = None
        if geo.planar:
            # tile slices of 32-byte planes per row (plane major: [plane][row R][8 words], Q5_K / Q6_K; row major:
            # the Q4 nibbles [row R][step s][8 words]): S2MM writes [plane][g = t R + r][8 words]; MM2S reads
            # k-tile objects [plane][g][word ii 2] (words 2 kt + ii: groups 2 kt + ii) of the first n_read rows,
            # zero-padded to n (blocks of 16 rows, 128 aligned bytes, for the dequant's loads). The two words of a row
            # stay together: a memtile channel sends 8 bytes a cycle, but 4 where its walk's runs are of one word
            # ([plane][ii][g], which would spare the kernels ``al::unzip_nibbles``)
            R, T, TR, P = geo.R, geo.tiles, geo.TR, FORMATS[geo.fmt].planes
            if geo.units:  # (the unit of the pass's tiles as it arrives, each tile's padded to whole lines; in
                # parts: the stream [part][tile] written as [tile][part])
                uw, pw, us = geo.units // 4, geo.unit_pitch // 4, geo.us
                assert us == 1 or pw == uw, (us, pw, uw)
                wdims = [(us, uw // us), (T, uw), (uw // us, 1)] if us > 1 else None
                rdims = [(T * us, uw // us), (uw // us, 1)]
                rpad = [(0, 0), (0, pw - uw)] if pw > uw else None
            elif FORMATS[geo.fmt].word_major:
                # word-major slices ([word][row R], Q2_K / Q3_K: 2 P words per k-tile): S2MM writes [word][g];
                # MM2S reads k-tile objects [word 2 P][g] (words 2 P kt ..)
                wdims = [(T, R), (8 * P, TR), (R, 1)]
                rdims = [(4, 2 * P * TR), (2 * P, TR), (geo.n_read, 1)]
            else:
                if FORMATS[geo.fmt].plane_major:
                    wdims = [(T, 8 * R), (P, 8 * TR), (8 * R, 1)]
                elif geo.us > 1:  # (sub-units: the stream [sub-unit][tile][row 16][step][8 words], g = its row)
                    wdims = [(TR, 8), (P, 8 * TR), (8, 1)]
                else:
                    wdims = [(T, 8 * R), (R, 8), (P, 8 * TR), (8, 1)]
                rdims = [(4, 2), (P, 8 * TR), (geo.n_read, 8), (2, 1)]
            # (a padded MM2S BD moves its padded walk, not the object: reading fewer rows than the memtile
            # holds needs a padding, if only of zeros)
            if not geo.units and (geo.n > geo.n_read or geo.n_read < TR):
                rows = len(rdims) - (1 if FORMATS[geo.fmt].word_major else 2)  # (their dimension)
                rpad = [(0, geo.n - geo.n_read if i == rows else 0) for i in range(len(rdims))]
        elif (dims := slot(geo.fmt).tile_major_dims(geo)) is not None:  # (BFP16; Q4_K: word-major, no S2MM walk)
            wdims, rdims = dims
        else:
            # Q4_0, Q4_1: tile rows store words of 8 consecutive k ((s, i) = k in [32 i + 8 s, +8)), a MMUL panel
            # is 8 rows x 8 k: S2MM writes each slice [tile][i][s][row], MM2S reads k-tile objects
            # [kt][tile][i % 2][s][row] (i = 2 kt + i % 2) = packed panels in the dequant's order
            # (pair: the memtile object in two segments of tq tiles, each written and read the same way: a
            # distribute link writes its input per segment; segment h to the cores of half h)
            wdims = [(geo.tq, 512), (16, 1), (4, 16), (8, 64)]
            rdims = [(4, 128), (geo.tq, 512), (2, 64), (64, 1)]
        # A strip of a core row: resident in the memtile and resent per pass when it fits next to the
        # column's B and C FIFOs, else refetched per pass in K chunks. One pass per token chunk: K chunks (two deep,
        # the next chunk's fetch overlaps this one's MACs; a resident strip's, one deep, its last pass: ``a_pieces``)
        c_obj = m * no * 9 // 8 * geo.c_parts if cb else (m * geo.n_c + geo.c_tail) * 2
        # (``w_res``: the memtile object holds the pass's slices, one deep, each read as a slice object is)
        n_obj = geo.pass_fill_words // 2 // obj_w if geo.w_res else 1
        c_l2, c_col = 2, geo.nrows * c_obj
        others = (n_obj if geo.w_res else 2) * obj_w * 4 + c_l2 * c_col  # (B: depth 2)
        if geo.up is not None:  # (the up rows' weights)
            others += 2 * geo.up.tiles * geo.up.slice
        room = min(A_RESIDENT_MAX, MEMTILE_BYTES - others)
        sweeps = geo.passes * geo.G * len(geo.weights)  # (over the A strip, per token chunk)
        one = (sweeps == 1 and not (geo.a_split or geo.dual) and K % geo.kc == 0
               and 2 * m * geo.kc * 9 // 8 <= room)
        # (``a_split``: the column's core rows' strips in one memtile object)
        strip = (geo.nrows if geo.a_split else 1) * m * K * 9 // 8
        if sweeps > 1 and not geo.w_res and room < strip <= min(A_RESIDENT_MAX, room + c_col):
            # (one C object: a pass's leaves the memtile in a tenth of the next pass's time)
            c_l2, room = 1, room + c_col
        a_res = not (one or geo.w_res) and strip <= room
        assert a_res or not geo.a_split, "a_split: the column's strips resident in its memtile"
        assert a_res or all(w.kc == geo.kc and w.hg == 1 and not w.tail for w in geo.weights[1:]), "turns of whole K chunks"
        ak = K if a_res else geo.kc
        if geo.w_res:  # (A's K chunks two deep beside the pass's weights: the largest that fit)
            ak = next((a for a in (geo.kc, geo.kc // 2, geo.kc // 4) if K % a == 0 and a % KT == 0
                       and 2 * m * a * 9 // 8 <= MEMTILE_BYTES - others), 0)
            if not ak:
                raise MemtileError(f"w_res: no K chunks of A fit beside the pass's {n_obj * obj_w * 4} weight bytes")
        # bfp16 panels (36 bf16 units) arrive [kt][token group g = 2 band + half][k-step][panel] (shim
        # pattern); the memtile stores them [kt][band][k-step][half][panel] = the MAC pop order
        a_wdims = [(ak // KT * (m // 16), 8 * 72), (2, 36), (8, 72), (36, 1)]
        a_obj = m * ak * 9 // 16
        c_l1 = m * no * 9 // 16 * geo.c_parts if cb else m * geo.n_c + geo.c_tail
        parts = 2 if geo.pair else 1
        if geo.w_res:  # (the slices of the pass in one object: each walk per slice)
            assert parts == 1
            wdims = None if wdims is None else [(n_obj, obj_w), *wdims]
            # (a contiguous read: none, a BD dimension holds at most 1023 elements)
            rdims, rpad = (None, None) if rpad is None and _contiguous(rdims, obj_w) else \
                ([(n_obj, obj_w), *rdims], None if rpad is None else [(0, 0), *rpad])
            if len(rdims or ()) > 4 or len(wdims or ()) > 4:
                raise MemtileError("w_res: a pass's walks of more than 4 dimensions")
        return cls(
            geo=geo, b_obj=obj_w * n_obj, b_l1=geo.b_l1_words,
            b_wdims=None if noperm or wdims is None else stream_walk(obj_w * n_obj // parts, wdims),
            b_rdims=None if noperm or rdims is None else stream_walk(obj_w * n_obj // parts, rdims, rpad), b_parts=parts,
            a_res=a_res, a_obj=a_obj, a_l1=m * 36, a_wdims=stream_walk(a_obj, a_wdims),
            # (``dual``: a pass pair takes the strip once, a part its half)
            # (else a K chunk once per weight stream)
            a_repeat=max(sweeps // (2 if geo.dual else 1), 1) if a_res else len(geo.weights),
            turns=1 if a_res or geo.up is None else geo.n_kc,
            # (whole k-tiles; ``a_split``'s strips come in one after another, not piece by piece)
            a_pieces=next(n for n in (4, 2, 1) if ak // KT % n == 0) if a_res and not geo.a_split else 1,
            c_l1=c_l1, c_l2=c_l2,
            # the join of the 4 cores' 8x8 sub-blocks is un-panelized to row-major on the way to the shim
            # (packed C objects: row-major already, the columns past n_out dropped: a partial read of each
            # core's segment of the join)
            # (whole-line windows: win columns of each row, the rest from the next row's or the object's tail, ``lines``)
            # (two bfp16 parts: [part][group][panels] to the groups' rows of both parts' panels)
            # (``ptail``: the parts are a pass pair's even and odd row tiles: a tile's two panels of each in turn)
            # (``c_u8``: each core's object's bytes, in its first half: rows of n_c bytes)
            c_dims=(stream_walk(c_l1, [(m, geo.n_c // 2), (geo.n_c // 2, 1)], [(0, 0)] * 2)
                    if geo.c_u8 else
                    stream_walk(c_l1, [(m // 8, no // 8 * 36), (no // 16, 72), (2, m // 8 * no // 8 * 36), (72, 1)])
                    if geo.c_parts == 2 and geo.ptail else
                    stream_walk(c_l1, [(m // 8, no // 8 * 36), (2, m // 8 * no // 8 * 36), (no // 8 * 36, 1)])
                    if geo.c_parts == 2 else
                    stream_walk(c_l1, [(m, geo.n_c), (geo.win, 1)], [(0, 0), (0, 0)])
                    if geo.n_c != geo.win else
                    None if cb or geo.c_pack or geo.c_pairs or geo.c_panels else
                    stream_walk(c_l1, [(m // r, r * no), (r, t), (no // t, r * t), (t, 1)])),
            b_repeat=geo.mc if geo.w_res else 1)

    def _column(self, c: int) -> int:
        """Where column c's weight units start in the W argument (bf16 units): ``hdr_skip`` bytes before its tiles."""
        geo = self.geo
        return (c * geo.col_bytes + geo.w_skip - geo.hdr_skip) // 2

    def _hg_bds(self, c: int, j0: int, np_: int) -> list[TensorAccessPattern]:
        """``hg`` > 1: the weight fill of passes j0 .. (row tiles j0 + tiles p) as BDs [np_ (passes), 3 dims]: per
        header group its unit's two 16-row sub-units ([tile][chunks 2 su, 2 su + 1][1 KB]; a group of fewer than 4
        chunks reads its last tile's header and first codes into the unused slots), then per chunk its codes
        ([sub-unit 4][tile][2 KB] after the header)."""
        geo = self.geo
        tw, (nsl, sw) = geo.tile_bytes // 2, geo.fill_units
        nt, g, rs, n_rt, ps = geo.tiles, geo.kc_group, geo.rt_stride, geo.region_rt, geo.pass_step
        base = self._column(c)
        w_dims = (1, geo.w_bytes // 2)
        hw = geo.slice // 2 // geo.hg  # (a tile's header, bf16 units)

        def at(k: int) -> int:  # tile (j0, k)
            return base + ((k // g) * n_rt * rs + j0 * rs + k % g) * tw

        out = []
        for k0, r in geo.hdr_groups:
            for su in range(2):
                qa, qb = min(2 * su, r - 1), min(2 * su + 1, r - 1)
                step = at(k0 + qb) - at(k0 + qa) if qb > qa else hw  # (no zero strides in a shim BD)
                out.append(TensorAccessPattern(w_dims, at(k0 + qa), [np_, nt, 2, hw], [ps * rs * tw, rs * tw, step, 1]))
            out += [TensorAccessPattern(w_dims, at(k) + hw, [np_, nsl, nt, sw], [ps * rs * tw, sw, rs * tw, 1])
                    for k in range(k0, k0 + r)]
        return out

    def _tail_units(self, k: int, e: int) -> list[tuple[int, int]]:
        """(a geometry with a ``tail``) The weight fills of K chunk k of a pass of parity e (``ptail``; else 0) as
        (first unit, units) of its tiles: a whole chunk's units; the tail's header units and its super-blocks from tail e
        (an odd pass's: the tail tile's second half; one run, or two where the header is not next to them)."""
        geo = self.geo
        nsl, _ = geo.fill_units
        hu, s0 = geo.hdr_units, geo.tail * e
        if k < geo.n_kc - 1:
            return [(0, nsl)]
        return [(0, hu + geo.tail)] if s0 == 0 or not hu else [(0, hu), (hu + s0, geo.tail)]

    def _tail_bds(self, c: int, p0: int, np_: int) -> list[TensorAccessPattern]:
        """(a geometry with a ``tail``) The BDs of the weight fills of passes p0 .. p0 + np_ of a block, each
        [iteration, units, tiles, words] at ``Geometry.tile``'s tiles: per K chunk (``ptail``: per pass pair, the even
        pass's chunks, then the odd one's)."""
        geo = self.geo
        tw, (_, sw) = geo.tile_bytes // 2, geo.fill_units
        assert geo.us == 1 and geo.hg == 1 and (geo.k_rep == 1 or geo.qt), "a tail: plain units"
        base = self._column(c)
        w_dims = (1, geo.w_bytes // 2)
        step = 2 if geo.ptail or geo.dual else 1  # (passes per iteration)
        pt = max(geo.pt_part, 0)  # (parity e: ``pt_part``'s every pass; ``dual``: both parts of a pair)
        out = []
        if geo.qt:  # (``Geometry.qt``: a pass's tiles one group's, row tile after row tile in the full chunks; the tail's
            # units in the group's tail tile, tile t's at ``tail_unit``; a block's passes at one group stride. Two
            # groups' a pass: ``_two_group_bds``)
            assert geo.hdr_units == 0, "qt: tiles of units without headers"
            if geo.qt_groups > 1:
                return self._two_group_bds(base, p0, np_)
            last = geo.n_kc - 1
            for k in range(geo.n_kc):
                it = (geo.tile(p0 + 1, 0, k) - geo.tile(p0, 0, k)) * tw if np_ > 1 else tw
                if k < last:
                    ts = (geo.tile(p0, 1, k) - geo.tile(p0, 0, k)) * tw if geo.tiles > 1 else tw
                    out.append(TensorAccessPattern(w_dims, base + geo.tile(p0, 0, k) * tw, [np_, geo.nsb, geo.tiles, sw],
                                                   [it, sw, ts, 1]))
                else:
                    assert all(geo.tail_unit(p0, t) == geo.tail * t for t in range(geo.tiles))
                    out.append(TensorAccessPattern(w_dims, base + geo.tile(p0, 0, k) * tw + geo.tail_unit(p0, 0) * sw,
                                                   [np_, geo.tail, geo.tiles, sw], [it, sw, geo.tail * sw, 1]))
                assert all(geo.tile(p0 + q, 0, k) - geo.tile(p0, 0, k) == q * it // tw for q in range(np_)), \
                    "qt: a block's passes at one group stride (a partial last group is a separate block)"
            return out
        for i, e in enumerate((0, 1) if geo.ptail else (pt, pt) if geo.dual else (pt,)):
            p = p0 + i
            it = (geo.tile(p + step, 0, 0) - geo.tile(p, 0, 0)) * tw if np_ > step else tw  # (the next iteration's)
            for k in range(geo.n_kc):
                ts = (geo.tile(p, 1, k) - geo.tile(p, 0, k)) * tw if geo.tiles > 1 else tw
                for u0, nu in self._tail_units(k, e):
                    out.append(TensorAccessPattern(w_dims, base + geo.tile(p, 0, k) * tw + u0 * sw,
                                                   [np_ // step, nu, geo.tiles, sw], [it, sw, ts, 1]))
        return out

    def _two_group_bds(self, base: int, p0: int, np_: int) -> list[TensorAccessPattern]:
        """``_tail_bds`` of passes of two ``Geometry.qt`` groups (``qt_groups``). The groups' row tiles are not at one
        tile stride, so a shim BD [pass, group, tile, words] covers one unit: a BD per unit of each full K chunk and
        one for the tail chunk (a unit of each row tile, its group's tail tile's from unit 0 on)."""
        geo = self.geo
        tw, (nsl, sw), qg, last = geo.tile_bytes // 2, geo.fill_units, geo.qg, geo.n_kc - 1
        assert geo.tail == 1, "two qt groups a pass: a tail of one super-block"
        w_dims = (1, geo.w_bytes // 2)
        out = []
        for k in range(geo.n_kc):
            first = geo.tile(p0, 0, k)
            it = (geo.tile(p0 + 1, 0, k) - first) * tw if np_ > 1 else tw
            group = (geo.tile(p0, qg, k) - first) * tw
            member = (geo.tile(p0, 1, k) - first) * tw if k < last else sw
            for u in range(nsl if k < last else 1):
                out.append(TensorAccessPattern(w_dims, base + first * tw + u * sw, [np_, 2, qg, sw],
                                               [it, group, member, 1]))
            assert all(geo.tile(p0 + q, 0, k) - first == q * it // tw and
                       geo.tile(p0 + q, qg, k) - geo.tile(p0 + q, 0, k) == group // tw for q in range(np_)), \
                "qt: a block's passes at one group stride (a partial last group is a separate block)"
        return out

    def b_taps(self, c: int) -> list[tuple[int, TensorAccessPattern]]:
        """(first pass, tap) of the weight fills of column c in bf16 units (one fill for all passes of a
        block where one pattern covers them): per pass and K chunk the header units and the super-block
        slices of the pass's tiles."""
        geo = self.geo
        if geo.tail or geo.dual:  # (per pass, ``ptail`` / ``dual``: per pass pair, the pieces of the chained fill's
            # iterations)
            out, p0 = [], 0
            step = 2 if geo.ptail or geo.dual else 1
            chains = None if geo.tail else self.b_chain(c)
            for b, (_, np_) in enumerate(geo.blocks):
                bds = self._tail_bds(c, p0, np_) if chains is None else chains[b]
                for q in range(np_ // step):
                    out += [(p0 + q * step, TensorAccessPattern(t.tensor_dims, t.offset + q * t.strides[0],
                                                                 [1, *t.sizes[1:]], [0, *t.strides[1:]])) for t in bds]
                p0 += np_
            return out
        tw, (nsl, sw) = geo.tile_bytes // 2, geo.fill_units
        nt, nk, g, rs, ps = geo.tiles, geo.n_kc, geo.kc_group, geo.rt_stride, geo.pass_step
        # (units start hdr_skip bytes before each tile, a header shorter than a slice: see ``Geometry.variants``)
        base = self._column(c)
        w_dims = (1, geo.w_bytes // 2)
        n_rt = geo.region_rt  # row tiles of the column
        out: list[tuple[int, TensorAccessPattern]] = []
        p0 = 0
        for rt0, np_ in geo.blocks:
            if geo.hg > 1:  # (per pass: the header groups' units and the chunks' codes, ``_hg_bds``)
                for p_ in range(p0, p0 + np_):
                    out += [(p_, t) for t in self._hg_bds(c, geo.pass_rt[p_], 1)]
            elif geo.object_tiles > 1:  # (per pass: [unit][object][its tile][words], the tiles of an object back to back)
                n = geo.object_tiles
                out += [(p_, TensorAccessPattern(w_dims, base + geo.pass_rt[p_] // n * tw, [nsl, nt // n, n, sw],
                                                 [sw, tw, nsl * sw, 1])) for p_ in range(p0, p0 + np_)]
            elif nk == 1:
                out.append((p0, TensorAccessPattern(w_dims, base + rt0 * rs * tw, [np_, nsl, nt, sw],
                                                    [ps * rs * tw, sw, rs * tw, 1])))
            elif g == nk and tw == nsl * sw:  # (chunk, unit) as one dimension: tiles of whole slices, no padding
                out.append((p0, TensorAccessPattern(w_dims, base + rt0 * rs * tw, [np_, nk * nsl, nt, sw],
                                                    [ps * rs * tw, sw, rs * tw, 1])))
            else:  # per pass (more than the 3 dimensions + repeat of a shim BD): tile (j, k) of row tile j and
                # chunk k is at (k // g) n_rt rs + j rs + k % g
                for p_ in range(p0, p0 + np_):
                    j0 = geo.pass_rt[p_]
                    if g in (1, nk):  # the chunks at one stride: one fill per pass
                        sk = tw if g == nk else n_rt * rs * tw
                        out.append((p_, TensorAccessPattern(w_dims, base + j0 * rs * tw, [nk, nsl, nt, sw],
                                                            [sk, sw, rs * tw, 1])))
                    else:
                        out += [(p_, TensorAccessPattern(w_dims, base + (G * n_rt + j0) * rs * tw, [g, nsl, nt, sw],
                                                         [tw, sw, rs * tw, 1])) for G in range(nk // g)]
            p0 += np_
        return out

    def b_chain(self, c: int) -> list[list[TensorAccessPattern]] | None:
        """The weight fill of column c as one chained task per block, when b_taps needs fills per pass:
        one BD per K chunk, each 4-dimensional [pass (BD iteration), unit, tile, words] (the task repeats
        once per pass of the block and every BD of the chain advances its iteration then), or None. A geometry with a
        ``tail``: always (``_tail_bds``; ``ptail``: the task repeats per pass pair)."""
        geo = self.geo
        if geo.tail:
            chains, p0 = [], 0
            for _, np_ in geo.blocks:
                assert np_ // (2 if geo.ptail or geo.dual else 1) <= MAX_BD_ITER, "a BD iterates at most MAX_BD_ITER times"
                chains.append(self._tail_bds(c, p0, np_))
                p0 += np_
            assert sum(map(len, chains)) <= MAX_CHAIN_BDS, "chained weight fills of more than MAX_CHAIN_BDS shim BDs"
            return chains
        if geo.hg > 1:
            assert max(n for _, n in geo.blocks) <= MAX_BD_ITER, "a BD iterates at most MAX_BD_ITER times"
            chains = [self._hg_bds(c, rt0, np_) for rt0, np_ in geo.blocks]
            assert sum(map(len, chains)) <= MAX_CHAIN_BDS, "chained weight fills of more than MAX_CHAIN_BDS shim BDs"
            return chains
        if not geo.dual and (len(self.b_taps(c)) == len(geo.blocks) or max(n for _, n in geo.blocks) > MAX_BD_ITER):
            return None  # (one fill per block already; a BD iterates at most MAX_BD_ITER times)
        return self._pass_chains(c)

    def _pass_chains(self, c: int) -> list[list[TensorAccessPattern]]:
        """``b_chain``'s tasks of a geometry of whole K chunks, a header unit per chunk."""
        geo = self.geo
        tw, (nsl, sw) = geo.tile_bytes // 2, geo.fill_units
        nt, nk, g, rs, ps = geo.tiles, geo.n_kc, geo.kc_group, geo.rt_stride, geo.pass_step
        base = self._column(c)
        n_rt = geo.region_rt
        w_dims = (1, geo.w_bytes // 2)
        assert max(n for _, n in geo.blocks) <= MAX_BD_ITER * (2 if geo.dual else 1)
        if geo.dual:  # (per pass pair, each part's chunks: a BD each, its row tiles ``dual`` on for the second)
            assert g == nk and geo.object_tiles == 1 and geo.k_rep == 1
            chains = [[TensorAccessPattern(w_dims, base + ((rt0 + part * geo.dual) * rs + k) * tw,
                                           [np_ // 2, nsl, nt, sw], [ps * rs * tw, sw, rs * tw, 1])
                       for part in range(2) for k in range(nk)] for rt0, np_ in geo.blocks]
            assert sum(map(len, chains)) <= MAX_CHAIN_BDS, "chained weight fills of more than MAX_CHAIN_BDS shim BDs"
            return chains
        if geo.object_tiles > 1:  # (objects of several tiles: a BD per unit, [pass][object][its tile][words])
            n = geo.object_tiles
            return [[TensorAccessPattern(w_dims, base + rt0 // n * tw + u * sw, [np_, nt // n, n, sw],
                                         [ps // n * tw, tw, nsl * sw, 1]) for u in range(nsl)]
                    for rt0, np_ in geo.blocks]
        # chunk k: tile (j, k) at (k // g) n_rt rs + j rs + k % g; pass p's tiles j = rt0 + nt p ..
        return [[TensorAccessPattern(w_dims, base + ((k // g) * n_rt * rs + rt0 * rs + k % g) * tw, [np_, nsl, nt, sw],
                                     [ps * rs * tw, sw, rs * tw, 1]) for k in range(nk)]
                for rt0, np_ in geo.blocks]

    def b_tasks(self, c: int) -> list[list[tuple[int, TensorAccessPattern]]]:
        """The weight fills of column c for a token chunk as shim tasks, each a chain of BDs (weight stream, tap) that
        iterate over a block's passes together: ``b_chain``'s, else a task per tap of ``b_taps``; of two streams
        (``Geometry.up``) a block's gate and up fills in one chain, a turn's of each at a time (``turns``): the order in
        which its core reads them."""
        if (up := self.geo.up) is None:
            return [[(0, t) for t in task] for task in self.b_chain(c) or [[t] for _, t in self.b_taps(c)]]
        turns = [[self._turn_fills(task) for task in flow._block_tasks(c)] for flow in (self, Dataflow.make(up))]
        tasks = [[(i, t) for pair in zip(*block, strict=True) for i, fills in enumerate(pair) for t in fills]
                 for block in zip(*turns, strict=True)]
        assert max(map(len, tasks)) <= MAX_CHAIN_BDS, "two weight streams' chained fills of more than MAX_CHAIN_BDS shim BDs"
        return tasks

    def _block_tasks(self, c: int) -> list[list[TensorAccessPattern]]:
        """A weight stream's fills of column c as a task per block whose BDs iterate over its passes (a tap of ``b_taps``
        that covers one pass can iterate over its K chunks instead)."""
        if (chains := self.b_chain(c)) is not None:
            return chains
        taps = [t for _, t in self.b_taps(c)]
        if [t.sizes[0] for t in taps] == [n for _, n in self.geo.blocks]:
            return [[t] for t in taps]
        return self._pass_chains(c)

    def _turn_fills(self, task: list[TensorAccessPattern]) -> list[list[TensorAccessPattern]]:
        """A weight stream's fills of a pass by turn (``turns``): a tap over the whole K [pass, unit, tile, words] a part of
        its units each, a chain of taps a K chunk each."""
        n = self.turns
        if len(task) == 1 < n:
            (t,) = task
            (np_, nu, *run), (sp, su, *steps) = t.sizes, t.strides
            assert nu % n == 0, "a turn: whole units"
            return [[TensorAccessPattern(t.tensor_dims, t.offset + i * (nu // n) * su, [np_, nu // n, *run],
                                         [sp, su, *steps])]
                    for i in range(n)]
        assert len(task) % n == 0, "a turn: whole BDs"
        k = len(task) // n
        return [task[i * k:(i + 1) * k] for i in range(n)]

    def w_fills(self, c: int) -> list[list[TensorAccessPattern]]:
        """``w_res``: the weight fill of each pass of column c as a chained task, a BD per K chunk: its tiles' units
        [1, unit, tile, words] (bf16 units), into the pass's memtile object."""
        geo = self.geo
        assert geo.w_res and not geo.tail and geo.hg == 1
        tw, (nsl, sw) = geo.tile_bytes // 2, geo.fill_units
        base = self._column(c)
        w_dims = (1, geo.w_bytes // 2)
        out = []
        for p in range(geo.passes):
            ts = (geo.tile(p, 1, 0) - geo.tile(p, 0, 0)) * tw if geo.tiles > 1 else tw
            out.append([TensorAccessPattern(w_dims, base + geo.tile(p, 0, k) * tw, [1, nsl, geo.tiles, sw], [0, sw, ts, 1])
                        for k in range(geo.n_kc)])
        assert max(map(len, out)) <= MAX_CHAIN_BDS, "w_res: a pass's chained fill of more than MAX_CHAIN_BDS shim BDs"
        return out

    def a_tap(self, ch: int, row: int) -> TensorAccessPattern:
        """Core row ``row``'s A strip of token chunk ``ch`` (bf16 units): once (resident, resent by
        the memtile) or once per pass."""
        geo = self.geo
        m, K, aK, df = geo.m, geo.KA, geo.a_K, self
        assert df.a_res or not geo.dual, "dual: A resident"
        n = 1 if df.a_res or geo.w_res else geo.passes  # (``w_res``: a fill per pass)
        # panels [group][k8][36]: read [kt][group][8 k-steps x panel]
        sizes, strides = [n, K // KT, m // 8, 8 * 36], [0, 8 * 36, aK // 8 * 36, 1]
        if geo.k_rep > 1:  # (the planes' k-tiles in turn per weight k-tile: [kt][plane][group][...], resident)
            kr = K // geo.k_rep // KT
            assert (df.a_res or geo.passes == 1) and kr <= MAX_BD_ITER, "k_rep: A once per chunk, its k-tiles a BD's"
            sizes, strides = [kr, geo.k_rep, m // 8, 8 * 36], [8 * 36, kr * 8 * 36, aK // 8 * 36, 1]
        return TensorAccessPattern((geo.M * aK * 9 // 16,),
                                   (ch * geo.nrows + row) * (m // 8) * (aK // 8) * 36 + geo.a_k0 // 8 * 36,
                                   sizes, strides)

    def a_split_tap(self, ch: int, c: int) -> TensorAccessPattern:
        """``a_split``: column c's strips of token chunk ``ch`` (bf16 units), its core rows' in turn, each of the
        column's K slice (resident: once)."""
        geo = self.geo
        m, K, aK = geo.m, geo.KA, geo.a_K
        g = (m // 8) * (aK // 8) * 36  # (a strip's panels of the whole A row)
        return TensorAccessPattern((geo.M * aK * 9 // 16,), ch * geo.nrows * g + (geo.a_k0 + c * geo.a_split) // 8 * 36,
                                   [geo.nrows, K // KT, m // 8, 8 * 36], [g, 8 * 36, aK // 8 * 36, 1])

    @property
    def c_elems(self) -> int:
        """bf16 elements of the C argument (``c_panels``: through the last panel, its slot's 64 values first)."""
        geo = self.geo
        if geo.c_panels and not geo.c_pairs:
            return geo.M * geo.N // 64 * geo.c_panels - (geo.c_panels - 64)
        return geo.M * geo.N * 9 // 16 if geo.c_bfp16 else geo.M * geo.N // 2 if geo.c_u8 else geo.M * geo.N

    def c_chain(self, ch: int, c: int) -> list[TensorAccessPattern]:
        """Row groups: the C drain of column c for token chunk ``ch`` as one chained task, a BD per C object of a pass
        (its slots' rows of the pass's tiles: [token][tile G R apart][slots R]), each iterating over the passes (bf16
        units; the passes' outputs evenly spaced). ``c_u8``: one BD, into bricks (``GemmQOperator``'s ``c_u8``):
        [pass][brick][its tokens' bytes of the pass in a row]."""
        geo = self.geo
        m, rows, G, R = geo.m, geo.nrows, geo.G, geo.R
        cols = geo.out_cols[c]
        step = cols[1] - cols[0] if len(cols) > 1 else G * geo.TR
        assert all(b - a == step for a, b in itertools.pairwise(cols)) and geo.passes <= MAX_BD_ITER, cols
        assert (geo.slots * R) % 2 == 0 and (G * R) % 2 == 0, "C runs of whole 32-bit words"
        if geo.c_u8:  # (bytes, in bf16 units: two a unit)
            B, N, pw = U8_BRICK, geo.N // 2, step // 2  # (pw: a token's bytes of a pass)
            assert rows * m % B == 0 and step == geo.n_out and cols[0] % 2 == 0, (cols, step, rows * m)
            return [TensorAccessPattern((geo.M, N), ch * rows * m * N + B * cols[0] // 2,
                                        [geo.passes, rows * m // B, B, pw], [B * pw, B * N, pw, 1])]
        return [TensorAccessPattern((geo.M, geo.N), ch * rows * m * geo.N + cols[0] + geo.slots * R * v,
                                    [geo.passes, rows * m, geo.tiles, geo.slots * R], [step, geo.N, G * R, 1])
                for v in range(geo.vp)]

    def c_out_cols(self, c: int) -> list[int]:
        """The first output column of each C object of column c (``out_cols``; two per pass in halves; of two parts:
        one per pass, or per pair of passes)."""
        geo = self.geo
        if geo.dual:  # (a pass pair's one C object)
            return list(geo.out_cols[c][0::2])
        if geo.c_parts == 2:
            return list(geo.out_cols[c]) if geo.halves == 2 else list(geo.out_cols[c][0::2])
        return [o + geo.n_out * h for o in geo.out_cols[c] for h in range(geo.halves)]

    def c_taps(self, ch: int, c: int, p: int | None = None) -> list[TensorAccessPattern]:
        """The C drains of column c for token chunk ``ch`` (bf16 units): one per run of evenly
        spaced C objects' outputs (``p``: of pass p's objects alone, ``w_res``)."""
        geo = self.geo
        m, no, rows = geo.m, geo.n_out * geo.c_parts, geo.nrows
        cols = self.c_out_cols(c)
        if p is not None:
            k = len(cols) // geo.passes
            assert geo.carry is None and k * geo.passes == len(cols), "per-pass drains: a pass's own C objects"
            cols = cols[p * k:(p + 1) * k]
        if geo.carry is not None:  # (whole-line windows from each pass's line boundary)
            cols, no = [o - cr for o, (cr, _) in zip(cols, geo.carry, strict=True)], geo.win
        taps = []
        for p0, cnt, step in drain_runs(cols):
            if geo.c_panels and geo.pt_part >= 0:  # (one parity of row tile pairs: a pass's row tiles 2 R apart, each
                # R = 16 outputs, panels of 64: [pass][the chunk's groups][tile][its two panels])
                pp = geo.c_panels
                assert pp == 64 and geo.R == 16, (pp, geo.R)
                taps.append(TensorAccessPattern((self.c_elems,), (ch * rows * m // 8 * geo.N + cols[p0]) // 8 * pp,
                                                [cnt, rows * m // 8, geo.tiles, 2 * pp],
                                                [step // 8 * pp, geo.N // 8 * pp, 4 * pp, 1]))
            elif geo.c_panels and geo.c_pairs:  # fp32 panels [group][N / 16][128 units]: [pass][the chunk's groups][panel]
                taps.append(TensorAccessPattern((self.c_elems,), (ch * rows * m * geo.N) + cols[p0] * 8,
                                                [1, cnt, rows * m // 8, geo.c_panels], [0, step * 8, geo.N * 8, 1]))
            elif geo.c_panels:  # bf16 panels [group][N / 8][c_panels]: [pass][the chunk's groups][no / 8 blocks][64]
                pp = geo.c_panels
                taps.append(TensorAccessPattern((self.c_elems,), (ch * rows * m // 8 * geo.N + cols[p0]) // 8 * pp,
                                                [cnt, rows * m // 8, no // 8, 64], [step // 8 * pp, geo.N // 8 * pp, pp, 1]))
            elif geo.c_bfp16:  # panels [group][N / 8][36]: [pass][the chunk's groups][no / 8 blocks][panel]
                taps.append(TensorAccessPattern((geo.M * geo.N * 9 // 16,),
                                                (ch * rows * m // 8 * geo.N + cols[p0]) // 8 * 36,
                                                [cnt, rows * m // 8, no // 8, 36],
                                                [step // 8 * 36, geo.N // 8 * 36, 36, 1]))
            else:
                taps.append(TensorAccessPattern((geo.M, geo.N), ch * rows * m * geo.N + cols[p0],
                                                [1, cnt, rows * m, no], [0, step, geo.N, 1]))
        return taps


def _contiguous(dims: list[tuple[int, int]], n: int) -> bool:
    """Whether the walk ``dims`` ((size, stride), outermost first) reads n elements in order."""
    step = 1
    for size, stride in reversed(dims):
        if size > 1 and stride != step:
            return False
        step *= size
    return step == n


def drain_runs(cols: list[int]) -> list[tuple[int, int, int]]:
    """Split pass output columns into runs (first pass, count, column step) of at most MAX_BD_ITER (a drain BD's iteration
    count)."""
    out: list[tuple[int, int, int]] = []
    i = 0
    while i < len(cols):
        step = cols[i + 1] - cols[i] if i + 1 < len(cols) else 1
        j = i + 1
        while j < len(cols) and cols[j] - cols[j - 1] == step and step > 0 and j - i < MAX_BD_ITER:
            j += 1
        out.append((i, j - i, max(step, 1)))
        i = j
    return out
