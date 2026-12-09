"""QSA on the decode overlay (Qwen4's indexer, ``QwenConfig.indexer_heads``; llama.cpp's ``src/models/qwen4exp.cpp``): a
query at position q attends the blocks of ``qsa_block`` positions whose pooled keys score best against its index query,
``indexer_top`` / ``qsa_block`` of its complete blocks ((q + 1) / 4 of them; all of them up to 2051 positions), and its
open block. The attention reads the whole cache and masks the other blocks' scores (``attn256``'s ``SPLIT_QSA``).

The indexer's key rows are a block of attn_in ("ik": ``indexer_dim`` / 8 rows a column, BFP16 tiles, fp32 out), its query
rows the region "attn_iq" after attn_in (``models.qwen35.image``), which a step that selects streams after attn_in's
tiles. Per attention layer L, in GOBJ (a snapshot keeps them):

- IDX[L][h], an X object per block parity h: the ring of a block's raw keys ([position % 4][dim] fp32: column c's rows
  at dim / 8 c of its position's, the rest of its C object past the object's payload, ``raw_drain``), the key norm's
  weights and the rotation of the block's first position [cos 32 | sin 32] fp32 (``rotation``: the host writes it at the
  block's steps; a step's positions span two blocks: the one that completes in it and the next);
- KEYS[L]: the pooled keys, records of 8 blocks' keys ([d-block dim / 8][key 8] bfp16 panels, ``decode.kv``'s K panels:
  a key's d-block 9 bytes, ``operators.bfp16``) one after another.

A step of S <= 4 slots at positions p .. p + S - 1 drains each slot's raw keys into the ring of its block's parity (the
positions take distinct ring slots) and runs after its attention (a step that selects: before its scores) one phase
of one slot on column ``COL`` (``pool``) for
block b = max(0, (p + S - 4) // 4) (``pooled``): the block that completes in the step (4 b + 3 among its positions)
where one does, else the last complete block again (its ring is untouched since: the same bytes into its lane) or block
0 before it completes, so that every position patches the same phase. The phase takes its metadata object (``META``'s
b % 8: ``hinjc``'s K_HEPS commands from M_HE ``E0`` + 2 (b % 8) on), IDX[L][b % 2], then KEYS' window from record b // 8
on. The helper (``hidx``, on QSA's first page) sums the ring's keys, norms and rotates the sum and puts it as bfp16 blocks
into lane b % 8 of the record, which goes out into its place.

A step that selects (``selects``: a slot past 2051 positions; ``attn256.SPLIT_QSA`` in its sub-steps) runs before each
attention layer's attention, after attn_in and attn_iq (the slots' index queries into QI, [slot][heads dim] bf16) and
the pooled key, two combine-kind phases on the helpers (``protocol``'s M_HCOMB 4: each X object a K_HEPS command), each
after a sync (``select_phases``):

- the scores, on every column (``score``): its metadata object (META_S's j), the step's CSW[L] object (the q norm's
  weights, the slots' rotations, the step's words: ``csw_words``), QI, then 8 j windows of KEYS of 3 records each
  (column c's records 24 j c ..: the blocks 192 j c .. of every slot; j = ``chunks``). The helper (``hscore``) norms and
  rotates the slots' heads' queries into Q panels (bfp16, the rows 4 s + h), scores each record against them on the
  MMUL (bfp16 x bfp16, fp32 accumulation; relu per head, the heads summed) and keeps a 16-bit key per block and slot
  (the score's fp32 bits' top 20 less those of 2^-12, then less 32767, within +-32767); after its last object the slots'
  keys out into K16 ([slot][block] int16);
- the selection, slot s on column s (``select``): META_SEL's (s, m), CSW[L] (its words), then m windows of the slot's
  K16 row of 2048 keys. The helper (``hsel``) finds the largest key t that the top keys reach (16 counting passes), takes the keys above it,
  those equal to it from the first block on (ties: the first ones) and every block from the slot's complete ones
  (n_s = (p + s + 1) // 4) on, a bit each, out into BM ([slot][bmrow] bytes: a byte a group of 32 positions).

The attention's sub-steps then take after their F_ATT object a QSA object of BM's rows of their slots from the core's
first group on (``attn_object``), whose unselected blocks' scores the cores mask. The pooled key, the scores and the
selection are three pages of the helper (``design``'s ``pgr_idx``, ``pgr_score``, ``pgr_sel``: their K_HEPS commands in
ranges of ``E_RANGE``).

Numerics (the other engines': bf16 queries and keys, fp32 scores, the query's own complete block among the others,
ties in any order): bfp16 queries and keys, fp32 accumulation, 1 / sqrt(dim) left out (the order of the scores is
the same), keys of 11 mantissa bits (2^-11 relative: within the bfp16 scores' own error)."""

import dataclasses
from typing import Any

import numpy as np

from ..operators.bfp16 import block_values
from ..operators.design import COLS
from ..operators.util import rup
from ..overlay import Sequence
from . import attn256 as attn
from .protocol import (
    C_LEN,
    DIMS_OBJ,
    F_MAIN,
    M_FLAGS,
    M_HCOMB,
    M_HE,
    M_HNA,
    M_HNC,
    M_HNI,
    M_HS,
    M_NS,
    M_NT,
    M_NX,
    META,
    SLOTS,
    XB,
    XPAY,
    input_fill,
)

COL = 1  # (the pooled key's column: a chain's second, which emits no records, ``decode.attn256``)
# (the K_HEPS commands of a phase's object i, ``hinjc``'s M_HE + i - 8: the pool's 16 + 2 j + h, ``hidx``; the score's
# from 16 + E_RANGE on; the select's of slot s from 16 + 2 E_RANGE + 16 s on: a page's range each)
E_SHIFT = 7
E_RANGE = 1 << E_SHIFT
E0, E_SCORE, E_SEL = 24, 24 + E_RANGE, 24 + 2 * E_RANGE
RING, KEYS = 4, 8  # (the ring's positions: a block's; the keys of a record)
OBJ_RECS, CHUNK = 3, 8  # (records of a score object; a column's objects per j)
BLOCKS_J = COLS * CHUNK * OBJ_RECS * KEYS  # (blocks scored per j: 1536)
SEL_KEYS = XPAY // 2  # (keys of a select object)
TOP = 0  # (tests: the selection's top blocks instead of ``indexer_top`` / ``qsa_block``, 0: the model's)
# the CSW object's words (int32 after the q norm's weights and the slots' rotations): the step's slots, first position,
# pooled block, top blocks, chunks j of the score phase, K16 objects m of the select phase
W_S, W_P, W_B, W_TOP, W_J, W_M = range(6)
KEY_BASE = (115 << 23) + (32767 << 12)  # (a block's key: the bits of 2^-12, then -32767 in the top 20 bits)
KEY_CLAMP = 32767 << 12
XP_BYTES, HS_BYTES = 27648, 8192  # (the helper's x panels and scratch, which QSA's phases use whole)
RING_K, META_K, IDX_K, REC_IN, REC_OUT = range(5)  # (the pool's transfers that a position patches)
SC_META, SC_KEYS, SC_OUT, SEL_META, SEL_K16, SEL_OUT = range(5, 11)  # (the score's, the select's)
CSW_K, ATT_K = 12, 13  # (the CSW fills: the step's buffer; the attention's QSA objects: its cores' first groups)


def kernel_consts(dim: int) -> dict[str, int]:
    """The helper's layouts of QSA's objects and its memory (``design.cc.jinja``'s ``hscore``, ``hsel``): the IDX
    object's weights and rotation (byte offsets in its payload), the CSW object's rotations, words and bytes, the
    scratch's Q panels, the x panels' rows, words and K16 objects, the commands' ranges, the keys' constants."""
    idx_w = RING * 4 * dim
    csw_cs = 4 * dim
    csw_w = csw_cs + 4 * 64 * SLOTS
    scr_q = rup(csw_w + 64, 64)
    xp_rows = 2 * SLOTS * 192 * max_chunks()  # (past the score's keys)
    out = {"IDX_W": idx_w, "IDX_ROT": idx_w + 4 * dim, "CSW_CS": csw_cs, "CSW_W": csw_w, "CSW_BYTES": csw_w + 64,
           "SCR_Q": scr_q, "XP_ROWS": xp_rows, "XP_W": XP_BYTES - 64, "XP_OBJS": (XP_BYTES - 64) // (2 * SEL_KEYS),
           "W_S": W_S, "W_P": W_P, "W_B": W_B, "W_TOP": W_TOP, "W_J": W_J, "W_M": W_M,
           "KEY_BASE": KEY_BASE, "KEY_CLAMP": KEY_CLAMP, "E_SCORE": E_SCORE, "E_SEL": E_SEL, "E_RANGE": E_RANGE,
           "E_SHIFT": E_SHIFT}
    assert scr_q + 2 * dim // 8 * 72 <= HS_BYTES and xp_rows + 16 * 4 * dim <= out["XP_W"] and dim % 64 == 0, out
    assert out["CSW_BYTES"] % 64 == 0 and 2 + CHUNK * max_chunks() <= E_RANGE and 16 * SLOTS <= E_RANGE
    # (the select's bits past the x panels' keys, which end on a 256-key group: ``hsel``'s counts)
    assert 2 * SEL_KEYS * out["XP_OBJS"] + max_blocks() // 8 <= out["XP_W"] and SEL_KEYS * out["XP_OBJS"] % 256 == 0
    return out


def max_chunks() -> int:
    """The score phase's chunks j at most: 64K positions (``max_blocks``)."""
    return -(-max_blocks() // BLOCKS_J)


def max_blocks() -> int:
    """The blocks QSA selects among at most: the select's keys in the helper's x panels and scratch, 64K positions."""
    return SEL_KEYS * ((XP_BYTES - 64) // (2 * SEL_KEYS) + HS_BYTES // (2 * SEL_KEYS))


@dataclasses.dataclass(frozen=True)
class Shape:
    """A step's QSA sizes at p .. p + S - 1: its slots' complete blocks at most (``nb``), the score phase's chunks
    ``j`` (blocks 1536 j), the select's K16 objects ``m`` (keys 2048 m: through the groups of 32 positions the
    attention reads) and the pooled block ``b``."""

    nb: int
    j: int
    m: int
    b: int

    @classmethod
    def of(cls, p: int, S: int) -> "Shape":
        nb = (p + S) // RING
        groups = (p + S - 1) // 32 + 1
        return cls(nb, max(1, -(-nb // BLOCKS_J)), max(1, -(-8 * groups // SEL_KEYS)), QsaTransfers.pooled(p, S))


class QsaTransfers:
    """A model overlay's QSA (module docstring): its buffers, the phases' metadata objects, the raw keys' drains
    (``raw_drain``: attn_in's, after K and V), the index query rows (``iq_phase``), the score and select phases
    (``score``, ``select``), the attention's QSA objects (``attn_object``), the pooled key's phase (``pool``) and what a
    step's position patches (``patch``, ``rotation``, ``write_csw``); ``keys`` reads a layer's keys back. ``ov``: the
    overlay (``models.qwen35``'s, of hyper-connections)."""

    def __init__(self, ov: Any):
        self.ov = ov
        cfg = ov.cfg
        self.dim = cfg.indexer_dim
        self.heads = cfg.indexer_heads
        assert cfg.qsa_block == RING and self.dim // COLS * 4 == C_LEN and self.heads * self.dim * 2 <= XPAY, \
            "QSA: blocks of 4 positions, a column's raw key rows half a C object, the slots' queries an X object"
        assert self.heads == 4, "QSA: the heads of a slot an MMUL row set"
        self.top = TOP or cfg.indexer_top // cfg.qsa_block
        self.dense = cfg.indexer_top + cfg.qsa_block - 1  # (positions up to which every query attends every key)
        self.layers = [L for L in ov.layers if cfg.attention[L]]
        self.rec = 9 * self.dim  # (a record's bytes: 8 keys of dim / 8 blocks of 9 bytes)
        self.ring = RING * 4 * self.dim  # (IDX's ring bytes)
        self.k = kernel_consts(self.dim)
        self.junk = self.k["IDX_ROT"] + 256  # (the raw drains' rest: past the object's rotation)
        assert self.rec + 256 <= XPAY and self.junk <= XPAY
        self._bds: list[tuple[int, int, int, int, int]] = []

    def selects(self, p: int, S: int) -> bool:
        """Whether a step at p .. p + S - 1 selects blocks (a slot past ``indexer_top`` + 3 positions, ``TOP``'s)."""
        return (p + S) // RING > self.top

    # ------------------------------------------------------------------
    # Buffers
    # ------------------------------------------------------------------

    def plan(self) -> None:
        """The buffers' offsets (the overlay's ``_take``)."""
        take, mp = self.ov._take, self.ov.max_positions
        nb = -(-mp // RING)
        assert nb <= max_blocks(), f"QSA: {mp} positions, the selection holds {max_blocks()} blocks' keys"
        self.jmax, self.mmax = Shape.of(mp - 1, 1).j, Shape.of(mp - 1, 1).m
        self.meta = [take("ACT", XB) for _ in range(KEYS)]
        self.meta_s = {j: take("ACT", XB) for j in range(1, self.jmax + 1)}
        self.meta_sel = {(s, m): take("ACT", XB) for s in range(SLOTS) for m in range(1, self.mmax + 1)}
        self.nrec = BLOCKS_J * self.jmax // KEYS
        self.idx = {(L, h): take("GOBJ", 256 + self.junk + self.ring) + 256 for L in self.layers for h in (0, 1)}
        self.recs = {L: take("GOBJ", 256 + self.nrec * self.rec + XB) + 256 for L in self.layers}  # (KEYS[L])
        # (past the last KEYS: the prefill's pooled-key slices, ``prefill.qsa.QsaPoolOperator``'s ``pad``)
        take("GOBJ", self.ov.KV_PAD // (RING * KEYS) * self.rec)
        self.csw = {(L, b): take("ACT", XB) + 256 for L in self.layers for b in (0, 1)}  # (payloads; per step buffer)
        self.qi = take("ACT", XB) + 256  # (the slots' queries: [slot][heads dim] bf16)
        self.krow = rup(max(2 * BLOCKS_J * self.jmax, 2 * SEL_KEYS * self.mmax), 64)
        self.k16 = take("ACT", 256 + SLOTS * self.krow) + 256
        self.bmrow = SEL_KEYS * self.mmax // 8
        self.bm = take("ACT", 8 * self.bmrow + XB)  # (a QSA object reads 4 rows from a slot's row and a group on)

    def load(self) -> None:
        """The rings and keys zero, the key norm's weights; the CSW objects' q norm weights (flushed)."""
        dev, ov = self.ov.dev, self.ov
        v = dev.view("GOBJ")
        for L in self.layers:
            w = ov._f32(f"blk.{L}.indexer.k_norm.weight").view(np.uint8)
            for h in (0, 1):
                o = self.idx[L, h]
                v[o - 256:o + self.junk + self.ring] = 0
                v[o + self.k["IDX_W"]:o + self.k["IDX_ROT"]] = w
                dev.flush("GOBJ", o - 256, 256 + self.junk + self.ring)
            p = self.recs[L]
            v[p - 256:p + self.nrec * self.rec + XB - 256] = 0
            dev.flush("GOBJ", p - 256, self.nrec * self.rec + XB)
        a = dev.view("ACT")
        for (L, _), o in self.csw.items():
            a[o:o + XPAY] = 0
            a[o:o + 4 * self.dim] = ov._f32(f"blk.{L}.indexer.q_norm.weight").view(np.uint8)
            dev.flush("ACT", o, XPAY)

    def meta_writes(self, S: int) -> list[tuple[int, np.ndarray]]:
        """The phases' metadata objects (combine-kind phases, ``protocol``'s M_HCOMB 4: the pool's lane j, the score's
        of j chunks, the select's of slot s and m objects): (ACT offset, bytes) each."""
        out = []

        def meta(off: int, n: int, e: int) -> None:
            m = np.zeros(META, np.int32)
            m[M_FLAGS], m[M_NS], m[M_NX], m[M_NT], m[M_HCOMB] = F_MAIN, 1, n, 0, 4  # (one slot's work at any S)
            m[M_HNI], m[M_HE], m[M_HNA], m[M_HNC], m[M_HS] = n, e, 0, 0, 0
            out.append((off, m.view(np.uint8)))

        for j, off in enumerate(self.meta):
            meta(off, 2, E0 + 2 * j)
        for j, off in self.meta_s.items():
            meta(off, 2 + CHUNK * j, E_SCORE)
        for (s, m), off in self.meta_sel.items():
            meta(off, 1 + m, E_SEL + 16 * s)  # (CSW, then m K16 windows)
        return out

    def begin(self) -> None:
        """A step's build starts: its transfers that the position patches, from none."""
        self._bds = []

    # ------------------------------------------------------------------
    # Transfers
    # ------------------------------------------------------------------

    def raw_drain(self, seq: Sequence, L: int, S: int, c: int) -> None:
        """Column c's raw key rows of S slots (attn_in's last C object of each slot: its dim / 8 rows, then what the
        staging held) -> slot s's into the ring of its position's block parity at the position's slot (``patch``), the
        rest past the object's rotation. A drain per slot: two blocks' rings are no affine walk, and the tasks cost
        ~0.5 us each."""
        n0 = self.dim // COLS
        for s in range(S):
            at = seq.drain("C", c, self.ov.dev.address("GOBJ", self.idx[L, 0] + 4 * n0 * c), 2 * C_LEN,
                           (n0, 2, self.junk // 4, self.dim))[0]
            self._bds.append((at, L, c, RING_K, s))

    def iq_phase(self, seq: Sequence, L: int, S: int) -> None:
        """The index queries (attn_iq, its tiles after attn_in's in the weight run): its metadata object, attn_in's
        x; column c's rows (heads dim / 8, bf16) of S slots -> QI's [slot][heads dim] at c heads dim / 8."""
        ov = self.ov
        dev = ov.dev
        (iq,), (xin,) = ov.inp[(L, "attn_iq")], ov.inp[(L, "attn_in")]
        nbytes, dims = input_fill(xin.K, ov._sp(S, (L, "attn_in")), ov.SLOTS)
        assert dims == DIMS_OBJ and not xin.staged
        for c in range(COLS):
            seq.fill("X", c, dev.address("ACT", iq.off), XB)
            seq.fill("X", c, dev.address("ACT", xin.off + XPAY), nbytes - XB, DIMS_OBJ)
        n = self.heads * self.dim // COLS
        assert n == C_LEN
        for c in range(COLS):
            seq.drain("C", c, dev.address("ACT", self.qi + 2 * n * c), S * 2 * n,
                      (n // 2, S, self.heads * self.dim // 2, n // 2))

    def score(self, seq: Sequence, L: int, S: int) -> None:
        """Layer L's score phase (module docstring; j: ``patch``): per column its objects, then its keys out."""
        dev = self.ov.dev
        for c in range(COLS):
            self._bds.append((seq.fill("X", c, dev.address("ACT", self.meta_s[1]), XB), L, c, SC_META, 0))
            self._bds.append((seq.fill("X", c, dev.address("ACT", self.csw[L, 0] - 256), XB), L, c, CSW_K, 0))
            seq.fill("X", c, dev.address("ACT", self.qi - 256), XB)
            self._bds.append((seq.fill("X", c, dev.address("GOBJ", self.recs[L] - 256), CHUNK * XB,
                                       (XB // 8, 2, XB // 8, OBJ_RECS * self.rec // 4)), L, c, SC_KEYS, 0))
        for c in range(COLS):
            self._bds.append((seq.drain("C", c, dev.address("ACT", self.k16), S * 384,
                                        (96, 1, 96, self.krow // 4))[0], L, c, SC_OUT, 0))

    def select(self, seq: Sequence, L: int, S: int) -> None:
        """Layer L's selection (module docstring; m, b: ``patch``): slot s on column s, its objects, then its bits out."""
        dev = self.ov.dev
        for s in range(S):
            self._bds.append((seq.fill("X", s, dev.address("ACT", self.meta_sel[s, 1]), XB), L, s, SEL_META, s))
            self._bds.append((seq.fill("X", s, dev.address("ACT", self.csw[L, 0] - 256), XB), L, s, CSW_K, s))
            self._bds.append((seq.fill("X", s, dev.address("ACT", self.k16 + s * self.krow - 256), XB,
                                       (XB // 8, 2, XB // 8, SEL_KEYS // 2)), L, s, SEL_K16, s))
        for s in range(S):
            self._bds.append((seq.drain("C", s, dev.address("ACT", self.bm + s * self.bmrow), 2 * 2 * C_LEN)[0],
                              L, s, SEL_OUT, s))

    def select_phases(self, seq: Sequence, L: int, S: int) -> None:
        """Layer L's pooled key (after attn_in's raw keys and QI's rows are in DDR), its scores, its selection, each
        after a sync, then a sync (BM's bits)."""
        self.pool(seq, L, S)
        seq.sync()
        self.score(seq, L, S)
        seq.sync()
        self.select(seq, L, S)
        seq.sync()

    def attn_object(self, seq: Sequence, L: int, c: int, a: int) -> None:
        """Layer L's sub-step's QSA object on column c (its first slot a): BM's 4 rows from a's (``attn256.QSA_ROW``
        bytes each), from the column's core's first group on (``patch``)."""
        assert attn.QSA_ROW * 4 == XB
        self._bds.append((seq.fill("X", c, self.ov.dev.address("ACT", self.bm + a * self.bmrow), XB,
                                   (attn.QSA_ROW // 4, 4, self.bmrow // 4, attn.QSA_ROW // 4)), L, c, ATT_K, a))

    def pool(self, seq: Sequence, L: int, S: int) -> None:
        """Layer L's pooled key (module docstring: the block ``pooled``): column COL's metadata
        object, IDX[L][b % 2], KEYS' window of the key's record in; the record out."""
        dev = self.ov.dev
        self._bds.append((seq.fill("X", COL, dev.address("ACT", self.meta[0]), XB), L, COL, META_K, 0))
        self._bds.append((seq.fill("X", COL, dev.address("GOBJ", self.idx[L, 0] - 256), XB), L, COL, IDX_K, 0))
        self._bds.append((seq.fill("X", COL, dev.address("GOBJ", self.recs[L] - 256), XB), L, COL, REC_IN, 0))
        self._bds.append((seq.drain("C", COL, dev.address("GOBJ", self.recs[L]), self.rec)[0], L, COL, REC_OUT, 0))

    @staticmethod
    def pooled(p: int, S: int) -> int:
        """The block a step of S slots at position p pools (module docstring)."""
        return max(0, (p + S - 4) // RING)

    def bds(self) -> np.ndarray:
        """The step's transfers that the position patches (``begin`` on): (BD word index, layer, column, kind, slot)
        each."""
        return np.array(self._bds, np.int64).reshape(-1, 5)

    # ------------------------------------------------------------------
    # A step's position
    # ------------------------------------------------------------------

    def patch(self, words: np.ndarray, bds: np.ndarray, p: int, S: int, buf: int = 0) -> np.ndarray:
        """The transfers ``bds`` (``bds``) of a step of S slots at position p in its transaction's words (``buf``: its
        transaction buffer's CSW objects): slot s's raw keys into ring slot q % 4 of block parity q // 4 % 2 (q = p + s);
        the pooled block b's (``pooled``) metadata object of lane b % 8, its ring IDX[L][b % 2] and KEYS' window from
        record b // 8 in, the record out; the score's metadata of j chunks, its windows and keys out, the select's
        metadata of m objects, its K16 windows and bits out (``Shape``); the attention's QSA objects from their
        cores' first groups (``attn256_steps.att_words``' g0). Returns the words' byte offsets (to flush)."""
        at, L, c, kind, s = bds.T
        sh = Shape.of(p, S)
        q, b = p + s, sh.b
        dev, ash = self.ov.dev, self.ov.ash
        g = (p + s) // attn.POS_PER_GROUP  # (an attention object's: its sub-step's first slot's group, ``bounds``)
        g0 = np.where(g >= 3, (g + 1) * (c % ash.nph) // ash.nph, 0)
        assert all(ash.splits(x) == (x >= 3) for x in (2, 3))
        csw = np.array([self.csw[x, buf] for x in L.tolist()], np.int64)
        idx = np.array([self.idx[x, h] for x, h in zip(L.tolist(), np.where(kind == RING_K, q // RING % 2, b % 2).tolist(),
                                                        strict=True)], np.int64)
        rec = np.array([self.recs[x] for x in L.tolist()], np.int64)
        a = dev.address("ACT")
        j, m = sh.j, sh.m
        meta_sel = np.array([self.meta_sel[min(int(x), SLOTS - 1), m] for x in s.tolist()], np.int64)
        go = dev.address("GOBJ")
        addr = np.select(
            [kind == RING_K, kind == META_K, kind == IDX_K, kind == REC_IN, kind == REC_OUT, kind == SC_META,
             kind == SC_KEYS, kind == SC_OUT, kind == SEL_META, kind == SEL_K16, kind == SEL_OUT, kind == CSW_K],
            [go + idx + 4 * (self.dim // COLS) * c + 4 * self.dim * (q % RING),
             np.full(len(at), a + self.meta[b % KEYS]), go + idx - 256, go + rec + b // KEYS * self.rec - 256,
             go + rec + b // KEYS * self.rec, np.full(len(at), a + self.meta_s[j]),
             go + rec - 256 + OBJ_RECS * self.rec * CHUNK * j * c, a + self.k16 + 384 * j * c, a + meta_sel,
             a + self.k16 + s * self.krow - 256, a + self.bm + s * self.bmrow, a + csw - 256],
            a + self.bm + s * self.bmrow + (g0 & ~3))
        n = np.select([kind == RING_K, kind == REC_OUT, kind == SC_KEYS, kind == SC_OUT, kind == SEL_K16,
                       kind == SEL_OUT],
                      [2 * C_LEN, self.rec, CHUNK * j * XB, S * 384 * j, m * XB, 2 * 2 * C_LEN * m], XB)
        self.ov._bd_words(words, at, addr, n)
        out = kind == SC_OUT  # (its walk's n1: j)
        words[at[out] + 4] = words[at[out] + 4] & ~np.int64(0x3FF << 20) | j << 20
        return np.concatenate([4 * at, 4 * at + 8, 4 * at[out] + 16])

    def rotation(self, b: int, cs: np.ndarray) -> None:
        """The rotation [cos 32 | sin 32] (fp32, ``decode.attn256.rope_cs``) of block b's first position into its
        IDX object, in every layer (flushed)."""
        v = self.ov.dev.view("GOBJ")
        for L in self.layers:
            o = self.idx[L, b % 2] + self.k["IDX_ROT"]
            v[o:o + 256] = np.asarray(cs, np.float32).view(np.uint8)
            self.ov.dev.flush("GOBJ", o, 256)

    def csw_words(self, p: int, S: int) -> np.ndarray:
        """A step's CSW words (int32, ``W_*``)."""
        sh = Shape.of(p, S)
        w = np.zeros(16, np.int32)
        w[[W_S, W_P, W_B, W_TOP, W_J, W_M]] = S, p, sh.b, self.top, sh.j, sh.m
        return w

    def write_csw(self, buf: int, p: int, S: int, cs: np.ndarray) -> None:
        """Buffer ``buf``'s CSW objects of a step at p (cs: its slots' rotations (S, 64) fp32), flushed."""
        dev = self.ov.dev
        v = dev.view("ACT")
        rot = np.zeros((SLOTS, 64), np.float32)
        rot[:S] = cs
        body = np.concatenate([rot.reshape(-1).view(np.uint8), self.csw_words(p, S).view(np.uint8)])
        for L in self.layers:
            o = self.csw[L, buf] + self.k["CSW_CS"]
            v[o:o + body.size] = body
            dev.flush("ACT", o, body.size)

    # ------------------------------------------------------------------
    # Reads (tests)
    # ------------------------------------------------------------------

    def keys(self, L: int, n: int) -> np.ndarray:
        """(n, dim) fp32: layer L's keys of blocks 0 .. n - 1 (fetched)."""
        dev = self.ov.dev
        dev.fetch("GOBJ")
        v = dev.view("GOBJ")
        out = np.empty((n, self.dim), np.float32)
        for b in range(n):
            o = self.recs[L] + b // KEYS * self.rec
            out[b] = block_values(v[o:o + self.rec].reshape(-1, KEYS, 9)[:, b % KEYS]).reshape(-1)
        return out

    def queries(self, S: int) -> np.ndarray:
        """(S, heads, dim) fp32: the last layer's index query rows of the step's slots (QI, fetched)."""
        from ml_dtypes import bfloat16
        self.ov.dev.fetch("ACT")
        v = self.ov.dev.view("ACT")[self.qi:self.qi + 2 * SLOTS * self.heads * self.dim]
        return v.view(bfloat16).astype(np.float32).reshape(SLOTS, self.heads, self.dim)[:S]

    def block_keys(self, S: int, n: int) -> np.ndarray:
        """(S, n) int16: the last score phase's keys of blocks 0 .. n - 1 per slot (K16, fetched)."""
        self.ov.dev.fetch("ACT")
        v = self.ov.dev.view("ACT")
        return np.stack([v[self.k16 + s * self.krow:self.k16 + s * self.krow + 2 * n].view(np.int16) for s in range(S)])

    def selection(self, S: int, n: int) -> np.ndarray:
        """(S, n) bool: the last select phase's bits of blocks 0 .. n - 1 per slot (BM, fetched)."""
        self.ov.dev.fetch("ACT")
        v = self.ov.dev.view("ACT")
        rows = np.stack([v[self.bm + s * self.bmrow:self.bm + (s + 1) * self.bmrow] for s in range(S)])
        return np.unpackbits(rows, axis=1, bitorder="little")[:, :n].astype(bool)
