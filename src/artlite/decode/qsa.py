"""QSA's pooled index keys on the decode overlay (Qwen4's indexer, ``QwenConfig.indexer_heads``; llama.cpp's
``src/models/qwen4exp.cpp``). Up to ``indexer_top + qsa_block - 1`` positions every query attends every key
(``models.qwen35.qwen``): a step writes the keys of the blocks of ``qsa_block`` positions, which the selection reads
past them.

The indexer's key rows are a block of attn_in ("ik": ``indexer_dim`` / 8 rows a column, BFP16 tiles, fp32 out), its query
rows a region after attn_in that no step streams ("attn_iq", ``models.qwen35.image``). Per attention layer L, in GOBJ (a
snapshot keeps them):

- IDX[L], an X object: the ring of the open block's raw keys ([position % 4][dim] fp32: column c's rows at dim / 8 c of
  its position's, the rest of its C object past the key norm's weights, ``raw_drain``), then the key norm's weights;
- REC[L], an X object per record of 8 blocks' keys: the record ([d-block dim / 8][key 8] bfp16 panels, ``decode.kv``'s
  K panels: a key's d-block 9 bytes, ``operators.bfp16``), then per key the rotation of its block's first position
  [cos 32 | sin 32] fp32 (``rotation``: the host writes it at the block's steps).

A step of one slot at position p (its block b = p // 4) runs after its attention a phase on column ``COL`` (``pool``):
its metadata object (``META``'s b % 8: ``hinjc``'s K_HEPS commands from M_HE ``E0`` + 2 (b % 8) on), IDX[L], then record
b // 8. The helper (``hidx``, a page of its own) normalizes the sum of the ring's keys with the first, rotates it and puts
it as bfp16 blocks into lane b % 8 of the second, which goes out into its place. A block's key is final at its last
position (p % 4 == 3); before, its lane holds the positions so far with the ring's slots that the block before left,
which no query reads (QSA scores the complete blocks up to a query's)."""

from typing import Any

import numpy as np

from ..operators.bfp16 import block_values
from ..operators.design import COLS
from ..overlay import Sequence
from .protocol import (
    C_LEN,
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
    XB,
    XPAY,
)

COL = 1  # (the pooled key's column: a chain's second, which emits no records, ``decode.attn256``)
E0 = 24  # (the phase's first command, M_HE: ``hinjc``'s K_HEPS of object 16 + 2 j + h, ``hidx``)
RING, KEYS = 4, 8  # (the ring's positions: a block's; the keys of a record)
RING_K, META_K, REC_IN, REC_OUT = range(4)  # (the kinds of the transfers a position patches)


class QsaTransfers:
    """A model overlay's pooled index keys (module docstring): its buffers, the phase's metadata objects, the raw keys'
    drains (``raw_drain``: attn_in's, after K and V), the pooled key's phase (``pool``) and what a step's position
    patches (``patch``, ``rotation``); ``keys`` reads a layer's keys back. ``ov``: the overlay (``models.qwen35``'s, of
    hyper-connections)."""

    def __init__(self, ov: Any):
        self.ov = ov
        cfg = ov.cfg
        self.dim = cfg.indexer_dim
        assert cfg.qsa_block == RING and self.dim // COLS * 4 == C_LEN, \
            "QSA: blocks of 4 positions, a column's raw key rows half a C object"
        self.layers = [L for L in ov.layers if cfg.attention[L]]
        self.rec = 9 * self.dim  # (a record's bytes: 8 keys of dim / 8 blocks of 9 bytes)
        self.ring = RING * 4 * self.dim  # (IDX's ring bytes, then the weights'; the drains' rest past them)
        self.junk = self.ring + 4 * self.dim
        assert self.rec + KEYS * 256 <= XPAY and self.junk <= XPAY
        self._bds: list[tuple[int, int, int, int]] = []

    def plan(self) -> None:
        """The buffers' offsets (the overlay's ``_take``)."""
        take = self.ov._take
        self.meta = [take("ACT", XB) for _ in range(KEYS)]
        self.nrec = -(-self.ov.max_positions // (RING * KEYS))
        self.idx = {L: take("GOBJ", 256 + self.junk + self.ring) + 256 for L in self.layers}
        self.recs = {L: take("GOBJ", self.nrec * XB) + 256 for L in self.layers}  # (REC[L]: its records' payloads)

    def load(self) -> None:
        """The rings and records zero, the key norm's weights (flushed)."""
        dev = self.ov.dev
        v = dev.view("GOBJ")
        for L in self.layers:
            o, p = self.idx[L], self.recs[L]
            v[o - 256:o + self.junk + self.ring] = 0
            v[o + self.ring:o + self.junk] = self.ov._f32(f"blk.{L}.indexer.k_norm.weight").view(np.uint8)
            v[p - 256:p - 256 + self.nrec * XB] = 0
            dev.flush("GOBJ", o - 256, 256 + self.junk + self.ring)
            dev.flush("GOBJ", p - 256, self.nrec * XB)

    def meta_writes(self, S: int) -> list[tuple[int, np.ndarray]]:
        """The phase's metadata objects (``META``'s j: lane j's commands, a combine's kind of the Engram's sums,
        ``protocol``'s M_HCOMB 4): (ACT offset, bytes) each."""
        out = []
        for j, off in enumerate(self.meta):
            m = np.zeros(META, np.int32)
            m[M_FLAGS], m[M_NS], m[M_NX], m[M_NT], m[M_HCOMB] = F_MAIN, S, 2, 0, 4
            m[M_HNI], m[M_HE], m[M_HNA], m[M_HNC], m[M_HS] = 2, E0 + 2 * j, 0, 0, 0
            out.append((off, m.view(np.uint8)))
        return out

    def begin(self) -> None:
        """A step's build starts: its transfers that the position patches, from none."""
        self._bds = []

    def raw_drain(self, seq: Sequence, L: int, S: int, c: int) -> None:
        """Column c's raw key rows of one slot (attn_in's last C object: its dim / 8 rows, then what the staging held)
        -> IDX[L]'s ring at the position's slot (``patch``), the rest past the weights."""
        assert S == 1, "QSA's pooled keys: steps of one slot"
        n0 = self.dim // COLS
        at = seq.drain("C", c, self.ov.dev.address("GOBJ", self.idx[L] + 4 * n0 * c), 2 * C_LEN,
                       (n0, 2, self.junk // 4, self.dim))[0]
        self._bds.append((at, L, c, RING_K))

    def pool(self, seq: Sequence, L: int, S: int) -> None:
        """Layer L's pooled key after its attention (module docstring): column COL's metadata object, IDX[L], the key's
        record in; the record out."""
        assert S == 1, "QSA's pooled keys: steps of one slot"
        dev = self.ov.dev
        self._bds.append((seq.fill("X", COL, dev.address("ACT", self.meta[0]), XB), L, COL, META_K))
        seq.fill("X", COL, dev.address("GOBJ", self.idx[L] - 256), XB)
        self._bds.append((seq.fill("X", COL, dev.address("GOBJ", self.recs[L] - 256), XB), L, COL, REC_IN))
        self._bds.append((seq.drain("C", COL, dev.address("GOBJ", self.recs[L]), self.rec)[0], L, COL, REC_OUT))

    def bds(self) -> np.ndarray:
        """The step's transfers that the position patches (``begin`` on): (BD word index, layer, column, kind) each."""
        return np.array(self._bds, np.int64).reshape(-1, 4)

    def patch(self, words: np.ndarray, bds: np.ndarray, p: int) -> np.ndarray:
        """The transfers ``bds`` (``bds``) of a step at position p in its transaction's words: the raw keys into the
        ring's slot p % 4, the metadata object of lane j = b % 8 and record b // 8 in and out (b = p // 4). Returns the
        words' byte offsets (to flush)."""
        at, L, c, kind = bds.T
        b = p // RING
        dev = self.ov.dev
        idx = np.array([self.idx[x] for x in L], np.int64)
        rec = np.array([self.recs[x] for x in L], np.int64) + b // KEYS * XB
        g = dev.address("GOBJ")
        addr = np.select([kind == RING_K, kind == META_K, kind == REC_IN],
                         [g + idx + 4 * (self.dim // COLS) * c + 4 * self.dim * (p % RING),
                          np.full(len(at), dev.address("ACT", self.meta[b % KEYS])), g + rec - 256], g + rec)
        self.ov._bd_words(words, at, addr, np.select([kind == RING_K, kind == REC_OUT], [2 * C_LEN, self.rec], XB))
        return np.concatenate([4 * at, 4 * at + 8])

    def rotation(self, p: int, cs: np.ndarray) -> None:
        """The rotation [cos 32 | sin 32] (fp32, ``decode.attn256.rope_cs``) of the first position of position p's
        block into its slot of the block's record, in every layer (flushed)."""
        b = p // RING
        v = self.ov.dev.view("GOBJ")
        for L in self.layers:
            o = self.recs[L] + b // KEYS * XB + self.rec + 256 * (b % KEYS)
            v[o:o + 256] = np.asarray(cs, np.float32).view(np.uint8)
            self.ov.dev.flush("GOBJ", o, 256)

    def keys(self, L: int, n: int) -> np.ndarray:
        """(n, dim) fp32: layer L's keys of blocks 0 .. n - 1 (fetched)."""
        dev = self.ov.dev
        dev.fetch("GOBJ")
        v = dev.view("GOBJ")
        out = np.empty((n, self.dim), np.float32)
        for b in range(n):
            o = self.recs[L] + b // KEYS * XB
            out[b] = block_values(v[o:o + self.rec].reshape(-1, KEYS, 9)[:, b % KEYS]).reshape(-1)
        return out
