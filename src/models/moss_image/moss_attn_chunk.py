"""The DiT block's attention in the prefill form (`prefill.attn`): the chunk's 512 tokens, all of it one dispatch.

The block's attention is MHA-24 over its chunk: head_dim 128, 64 rotated pairs, every row every key (non-causal).
A chunk that runs as parts (past a design's 2048 rows: the 1024 x 1024 frame) takes 128-query passes (``QB4``: qb 4 of
``AttnOperator``, L1 49 024 B of a core), half the passes and so half the cache bytes of the 64-query designs. The
decode form (`moss_attn.BlockAttention`) runs it as 4-row passes of the decode design: 128 passes, the chunk's cache
(K / V records) read once per pass. Here the prefill overlay's operators run it as 64-query passes of the chunk's cache:
one `PrepOperator` builds the chunk's K / V records and the Q panels, three `AttnOperator`s (one per head of a column)
attend with 2 row blocks of 8 queries per core and pass, and all four designs dispatch once (`FusedOperator`).

Geometry (the array's 8 columns, 24 query = 24 KV heads): a column of the prep holds its 3 heads (q heads 3 c ..,
the qkv GEMM's C row q | k | v of the model's 9 216, a column's slice 3 heads at 3 c hd — `Layout(pitch, off, stride)`);
the column's 3 KV heads are the cache's heads 3 c .. (MHA: head 3 c + k of the column's k-th query head). A cache
object (`Shape.a_bytes`) is 64 positions of one head: a K object of 8 records (8 positions each) of the ND = 16
d-blocks' single bfp16 panels, 9 216 B, and the V object likewise (a group of 64 positions = 2 objects, 18 432 B);
the chunk is 8 groups, so a head's cache is 147 456 B and the array's 24 heads 3.5 MB. The attention's passes:
`pq` = 32 qb = 64 queries (qb 2 from L1: 30 272 B of a core; the multi-part chunk's 128, ``QB4``) over the four cores
of a design, `m` = pg / pq = 1 pass
per cache group, 8 passes per design. Each design's one column carries head 3 c + k: its Q units are the prep's
head k of each token group (`qs_heads` 3, `qs_head` k), its KV heads the cache's `kv_head0` k + c `kv_head_step` 3,
its A panels head `a_head0` k + c `a_head_step` 3 of the o GEMM's 24-head row.

The cores see the chunk's whole cache in the non-causal mode (`AttnMode`'s `Kind.NONCAUSAL` with the chunk's length
as the state: every row every key, no mask, no skip — the SEG argument's lo 0 / hi 512 for every row), so the eight
passes stream the head's 8 groups from the cache every time: 8 passes × 147 456 B × 8 columns × 3 designs ≈ 28 MB of
DDR reads per chunk, against the decode form's 128 × 3.5 MB ≈ 450 MB.

Scale: the DiT's softmax is q k / sqrt(hd) over the per-head RMS-normed, rotate-half operands; the prep's Q panels
carry q / sqrt(hd) / log2 (its `Shape.scale`: scores in log2 units) and its K records the normed / rotated k, its V
records the raw v. The per-head norm is `adaln.head_rms`'s (eps 1e-6; the host's reference 1e-6) and the rotate-half
the DiT's (`adaln.rope_rot`: pairs (i, i + 64)), its angles the chunk's (`adaln.rope_angles`; the CS argument's rows
are the tokens' [cos 64 | sin 64] fp32).

The block has no output gate. `o` comes back as the o GEMM's A: bfp16 panels of the 24 heads' 128 dims per token.

A chunk past 4096 rows (1024 x 1024: 4096 video rows and the text's) runs as ``parts``: two preps build the chunk's
cache groups (the second its ``P_KV`` offset, groups 32 .. 64), and each part's three attentions read the whole chunk's
cache (``keys``; every row every key) over its own rows -- the parts' designs in one dispatch, their scratchpad
parameters told apart by name (``PrepOperator(part=)``), their QS / A / SEG arguments byte slices of the chunk's
(``fused.layout``). No KV moves between the parts: the cache is one device buffer both preps write their groups of.
"""

from __future__ import annotations

import itertools
import time

import numpy as np
from ml_dtypes import bfloat16

from artlite.operators import bfp16
from artlite.operators.fused.operator import FusedOperator
from artlite.prefill import attn as PA
from artlite.prefill.gemm import Layout
from artlite.vision import adaln

from .moss_attn import norm_pair

DM, HEADS, HD, ROT = 3072, 24, 128, 64
COLS = 8
HPC = HEADS // COLS  # (a column's heads: 3, one KV head each)
A_BYTES = 9216  # (a cache object: 64 positions of one head's K or V, single bfp16 panels)
TOKENS = 512
PG = 64  # (a cache group's positions: pages of a head's cache, `Shape.pg`)
EPS = 1e-6


def layout() -> Layout:
    """The qkv GEMM's C as the prep reads it: per column the model's 3 heads at 3 c hd of the row q | k | v."""
    return Layout(3 * HD, {"q": 0, "k": DM, "v": 2 * DM}, stride=3 * DM)


def shape() -> PA.Shape:
    """The prep's shape: a column's 3 q heads and its 3 KV heads (MHA), single bfp16 K and V records."""
    return PA.Shape(hd=HD, qh=HPC, kp=1, a_bytes=A_BYTES, hpc=HPC)


def attn_shape() -> PA.Shape:
    """A head's attention: one column's one query head, one KV head (the 24-head cache's slice, `kv_heads`)."""
    return PA.Shape(hd=HD, qh=1, kp=1, a_bytes=A_BYTES)


def cs_rows(angles: np.ndarray) -> np.ndarray:
    """The chunk's CS argument: (tokens, 2 * hd) bf16 words of the tokens' [cos rot | sin rot] fp32 rows."""
    c, s = np.cos(angles[:, :ROT]), np.sin(angles[:, :ROT])
    return np.concatenate([c, s], 1).astype(np.float32)


QB4 = 4  # (the attentions' row blocks per head and pass where L1 holds four (49 024 B): 128-query passes, the chunk's
# cache streamed once per 128 rows -- half of the 64-query designs' bytes; the non-causal design's, ``AttnOperator(qb)``)
PREP_TOKENS = 2048  # (a part's rows: the prep's G fill issues 3 chained BDs a 512-token task and 4 more, a shim
# tile's 16; a 2112-row prep refuses to compile -- "Too many simultaneously active buffer descriptors on tile (0,0)")


def parts(tokens: int, video: int = 0) -> tuple[int, ...]:
    """The parts a joint chunk of ``tokens`` rows (``video`` of them the frame's, the text's after) runs as: each at
    most ``PREP_TOKENS`` rows and a cache group's multiple; the video rows split evenly, the text's appended to the last
    part (a new one when it is full). A chunk of at most 2048 rows is one part; 4096 + 64 -> (2048, 2048, 64) (the
    text's 64 rows can not join the second: 2112 rows of prep refuse to compile)."""
    s = shape()
    if tokens <= PREP_TOKENS:
        return (tokens,)
    n = max(1, -(-video // PREP_TOKENS)) if video else 1
    step = -(-(video // n) // s.pg) * s.pg  # (each part's video rows, a group multiple)
    out = [step] * (n - 1)
    rest = tokens - step * (n - 1)
    if rest > PREP_TOKENS:
        out += [PREP_TOKENS]
        rest -= PREP_TOKENS
    out.append(rest)
    assert sum(out) == tokens and all(0 < p <= PREP_TOKENS and p % s.pg == 0 for p in out), out
    return tuple(out)


chunk_parts = parts  # (``ChunkAttention.__init__``'s ``parts`` parameter shadows the module's function)


class ChunkAttention:
    """The block's attention of a chunk of ``tokens`` (64-query passes over the chunk's cache): the prep and the
    three heads' attentions. The DiT's joint sequence is one chunk (the video rows then the text's).

    ``parts``: the chunk's parts (``parts(tokens, video)``: each at most 2048 rows -- the prep's ceiling, its G fill's
    chained BDs on a shim tile's 16 -- and a cache group's multiple; a chunk of at most 2048 rows one part). A part's
    prep builds its own cache groups (its ``P_KV``, the chunk's group offset) and its QS slab ([column][its token
    group][head][unit]: its column stride is its own token groups), and its three attentions read the *whole* chunk's
    cache (``AttnOperator(keys=)``: every row every key, the SEG hi the valid row count) over that slab and its A /
    SEG slices. The cache is one device buffer the preps write their groups of, no KV between them.
    A chunk of at most 2048 rows is one dispatch (``fused``, ``run``); a larger one's pieces each carry one part's
    prep or its three attentions (``splits``: a ``Library``'s program; two preps in one dispatch refuse to compile
    besides, the shim tile's 16 BDs).

    ``branches`` > 1: the CFG branches in one chunk (``moss_block.Block(branches=)``: the block's five projections and
    two norms run once over ``branches * chunk`` rows). The attention is per branch a *copy* of the chunk's designs
    (``branches`` chunks of ``chunk`` rows each, the same designs and the same parts): every item's arguments are
    byte slices, the branch's own cache (``KV``), its QS slab, its A panels, its SEG rows and its cos / sin rows
    (``CS``); the designs' scratchpad parameters are relative to those slices, so the branches' preps share one design
    (their P_CS / P_KV the same) and the parts' cache groups stay one buffer per branch. ``seg`` / ``params`` take one
    real row count per branch (``valid_b``: the branch's own keys; the parameters' key count the longest branch's).
    ``branches`` > 1 with ``parts`` > 1: every branch and part a piece of its own (the preps are told apart by their
    part's parameter names, one dispatch the second's shim BDs cannot hold); the CFG path at 512 x 512 (``parts`` 1)
    keeps both branches' preps in one piece (one design, one configuration)."""

    def __init__(self, tokens: int = TOKENS, *, parts: tuple[int, ...] | None = None, branches: int = 1,
                 qb: int | None = None) -> None:
        """``qb``: the attentions' row blocks per head and pass (``AttnOperator(qb)``): ``QB4`` (4, 128-query passes)
        where a chunk runs as parts (past a design's 2048 rows: the 1024 x 1024 frame) and the part holds 128 rows, the
        L1 fitting it; 0 or 2, the legacy 64-query passes (a single-part chunk's, the 512 x 512 frame's: bit-identical
        to the earlier designs). None: ``QB4`` for a multi-part chunk, else the shape's own."""
        s, s1 = shape(), attn_shape()
        assert branches >= 1 and tokens % branches == 0, (tokens, branches)
        self.branches, self.chunk = branches, tokens // branches  # (a branch's rows: the chunk its designs see)
        assert self.chunk % s.pg == 0 and s.pg == PG
        self.tokens = tokens  # (the block's rows: ``branches`` chunks of ``chunk``)
        self.parts: tuple[int, ...] = tuple(parts) if parts else chunk_parts(self.chunk, self.chunk - 64)
        assert sum(self.parts) == self.chunk and all(0 < p <= PREP_TOKENS and p % s.pg == 0 for p in self.parts), self.parts
        self.bases = self.prep_bases = tuple(itertools.accumulate((0, *self.parts[:-1])))  # (each part's first row)
        self.groups = self.chunk // s.pg
        self.passes = self.chunk // PG  # (64 queries a pass)
        self.qb = QB4 if qb is None and len(self.parts) > 1 else (qb or 0)
        self.kv_bytes = self.groups * s.group  # (one head's cache)
        self.preps = [PA.PrepOperator(T=p, shape=s, layout=layout(), kv_bytes=self.kv_bytes,
                                      cs_positions=self.chunk, norm=True, eps=EPS, part=k)
                      for k, p in enumerate(self.parts)]
        self.attns = [[PA.AttnOperator(T=p, shape=s1, kv_bytes=self.kv_bytes, causal=False, keys=self.chunk,
                                       qs_heads=HPC, qs_head=h, kv_heads=HEADS, kv_head0=h, kv_head_step=HPC,
                                       a_heads=HEADS, a_head0=h, a_head_step=HPC,
                                       qb=self.qb if p >= 32 * self.qb else 0) for h in range(HPC)]
                      for p in self.parts]
        self.prep = self.preps[0]  # (the chunk's; the parts' shared shapes)
        self.n_a = sum(part[0].n_a for part in self.attns)  # (a branch's A: each design's argument its rows' head row)
        self.n_qs = sum(p.n_qs for p in self.preps)  # (a branch's QS slab)
        self.n_kv = self.attns[0][0].n_kv  # (a branch's cache)
        self.n_seg = sum(part[0].n_seg for part in self.attns)  # (a branch's SEG)
        self.n_cs = self.prep.n_cs  # (a branch's cos / sin rows)
        N = self.prep.layout.N
        self.g_off = tuple(b * N for b in self.prep_bases)  # (bf16 elements of a prep chunk's first)
        self.qs_off = tuple(b // 8 * COLS * s.tgu // 2 for b in self.prep_bases)
        self.a_off = tuple(b * HEADS * HD * 9 // 16 for b in self.bases)
        self.seg_off = tuple(sum(self.attns[j][0].n_seg for j in range(k)) for k in range(len(self.parts)))
        self.splits = ([] if len(self.parts) == 1 else  # (a piece a prep, then a part's three attentions)
                       [*range(1, branches * len(self.parts))]
                       + [branches * len(self.parts) + HPC * g for g in range(branches * len(self.parts))])
        self.ms: list[tuple[float, float]] = []  # (step, dispatch)
        self.o = np.zeros((tokens, DM), np.float32)
        self.fused = None
        if branches == 1 and len(self.preps) == 1:  # (one dispatch: the chunk's 512-token form)
            self.fused = FusedOperator(name=f"moss_attn_chunk{tokens}", runlist=self.items(),
                                       buffer_sizes=self.sizes(),
                                       input_args=["G", "CS", "NW", "SEG"], output_args=["A"]).compile()

    @property
    def ops(self) -> list:
        """The distinct operators of the chunk (a ``Library``'s entries): the preps, then every part's attentions."""
        return [*self.preps, *[a for part in self.attns for a in part]]

    def sizes(self) -> dict[str, int]:
        """Bytes of the block's buffers: G (the whole chunk's rows), the attention's -- CS, QS, KV, A, SEG -- one
        branch's each per branch, and NW (one object, the same gammas for every branch)."""
        N = self.prep.layout.N
        b = self.branches
        return {"G": 2 * self.tokens * N, "CS": 2 * b * self.n_cs, "NW": self.prep.nw_bytes(HD),
                "QS": 2 * b * self.n_qs, "KV": 2 * b * self.n_kv, "A": 2 * b * self.n_a, "SEG": 2 * b * self.n_seg}

    @staticmethod
    def _slice(name: str, start: int, n: int, total: int) -> str:
        """A buffer or its byte range ``start .. start + n`` (whole where it covers it; the elements are bf16's)."""
        return name if start == 0 and n == total else f"{name}[{2 * start}:{2 * (start + n)}]"

    def items(self, *, g: str = "G", cs: str = "CS", qs: str = "QS", kv: str = "KV", nw: str = "NW", a: str = "A",
              seg: str = "SEG") -> list:
        """The chunk's items (a runlist): its prep chunks (their G, CS and QS slices) first, then every branch's every
        part's three head designs (its QS, A and SEG slices; its own cache)."""
        N = self.prep.layout.N
        total = self.branches
        out = []
        for branch in range(total):  # (a branch's rows: its G, CS, QS, KV, A and SEG byte ranges)
            g0 = branch * self.chunk * N
            for k, prep in enumerate(self.preps):
                out.append((prep, self._slice(g, g0 + self.g_off[k], self.parts[k] * N, self.tokens * N),
                            self._slice(cs, branch * self.n_cs, self.n_cs, total * self.n_cs),
                            self._slice(qs, branch * self.n_qs + self.qs_off[k], prep.n_qs, total * self.n_qs),
                            self._slice(kv, branch * self.n_kv, self.n_kv, total * self.n_kv), nw))
        for branch in range(total):
            for k, heads in enumerate(self.attns):
                for at in heads:
                    out.append((at,
                                self._slice(qs, branch * self.n_qs + self.qs_off_of(self.bases[k]), at.n_qs,
                                            total * self.n_qs),
                                self._slice(kv, branch * self.n_kv, self.n_kv, total * self.n_kv),
                                self._slice(a, branch * self.n_a + self.a_off[k], at.n_a, total * self.n_a),
                                self._slice(seg, branch * self.n_seg + self.seg_off[k], at.n_seg,
                                            total * self.n_seg)))
        return out

    def qs_off_of(self, base: int) -> int:
        """bf16 of a row's first token group in QS."""
        return base // 8 * COLS * self.prep.shape.tgu // 2

    def valids(self, valid: int | tuple[int, ...]) -> tuple[int, ...]:
        """One real row count per branch (``valid``: the same for every branch; a branch's ≤ ``chunk``)."""
        vals = (valid,) * self.branches if not isinstance(valid, (tuple, list)) else tuple(int(v) for v in valid)
        assert len(vals) == self.branches and all(0 < int(v) <= self.chunk for v in vals), (vals, self.chunk)
        return tuple(int(v) for v in vals)

    def params(self, valid: int | tuple[int, ...]) -> dict[str, int]:
        """The dispatch's scratchpad parameters: each prep chunk's cache-group and cos / sin offsets (its own names),
        and the attentions' keys (the longest branch's real rows; every branch's SEG hi its own: the padded text rows
        masked)."""
        out: dict[str, int] = {}
        for k, prep in enumerate(self.preps):
            out |= prep.params(self.prep_bases[k])
        out |= self.attns[0][0].set_params((max(self.valids(valid)),))
        return out

    def seg(self, valid: int | tuple[int, ...]) -> np.ndarray:
        """The SEG argument's bytes of the whole block: the branches' parts' passes in order (a branch's rows their keys
        0 .. its ``valid``)."""
        vals = self.valids(valid)
        return np.concatenate([self.attns[k][0].set_seg((vals[branch],))
                               for branch in range(self.branches) for k in range(len(self.parts))])

    # ---- one chunk

    def run(self, q3: np.ndarray, q_norm: np.ndarray, angles: np.ndarray, valid: int | None = None, *, timing: int = 0,
            rows: bool = True) -> dict:
        """The chunk's attention: ``q3`` the qkv rows (tokens, 3 * d_model: q | k | v, raw: the prep norms and rotates
        q and k and scales q), ``q_norm`` the heads' norm weight (hd, one for both, or the (2, hd) pair [q | k]: the
        prep's NW object's two halves) and the chunk's ``angles`` (tokens, rot). ``timing``: measured dispatches after
        a warm-up; ``rows``: decode the A panels back to rows (its values; a chain hands the panels straight to the o
        GEMM). Returns the o rows (or the last one's), the A panels and the ms: ``ms`` (the ELF call alone) and
        ``step_ms`` (the hand-off + the call + the read-back)."""
        f = self.fused
        assert f is not None, "ChunkAttention.run: the one-branch one-part chunk's fused dispatch only (a block: ``items`` / ``Library``)"
        q = np.asarray(q3).reshape(self.chunk, 3 * DM)
        q3 = (np.ascontiguousarray(q) if q.dtype == bfloat16 else
              np.ascontiguousarray(np.asarray(q, np.float32).astype(bfloat16)))
        cs = np.ascontiguousarray(cs_rows(np.asarray(angles, np.float32)))
        nw = np.zeros(self.prep.nw_bytes(HD) // 4, np.float32)
        qg, kg = norm_pair(q_norm)
        nw[:HD] = qg.reshape(-1)
        nw[HD:2 * HD] = kg.reshape(-1)
        valid = self.tokens if valid is None else int(valid)
        assert 0 < valid <= self.tokens, (valid, self.tokens)
        self.ms = []
        a, o = None, None
        for k in range(1 + timing):
            record = bool(timing) and k > 0
            t0 = time.perf_counter()
            f.get_buffer("G")[:] = q3.reshape(-1)
            f.get_buffer("CS").view(np.uint8)[:] = cs.view(np.uint8).reshape(-1)
            f.get_buffer("NW").view(np.uint8)[:] = nw.view(np.uint8)
            f.get_buffer("SEG").view(np.uint8)[:] = self.seg(valid)
            f.sync_inputs()
            f.set_params(self.params(valid))
            t1 = time.perf_counter()
            f()
            t2 = time.perf_counter()
            f.sync_outputs()
            a = np.ascontiguousarray(f.get_buffer("A")[:self.n_a])
            t3 = time.perf_counter()
            if record:
                self.ms.append((t3 - t0, t2 - t1))
            if k == 0 and rows:
                o = np.asarray(bfp16.from_panels(a, self.tokens, DM), np.float32).reshape(self.tokens, DM)
                self.o = o
        return {"o": o if o is not None else self.o, "a": a, "passes": self.passes,
                "ms": float(np.median([m[1] for m in self.ms]) * 1e3) if self.ms else 0.0,
                "step_ms": float(np.median([m[0] for m in self.ms]) * 1e3) if self.ms else 0.0}


def ref(q3: np.ndarray, q_norm: np.ndarray, angles: np.ndarray, tokens: int = TOKENS) -> np.ndarray:
    """The block's attention on the host (`dit_chain`'s arithmetic) of the same qkv rows: the per-head norm, the
    rotate-half, softmax(q k / sqrt(hd)) v, non-causal — the device's reference."""
    from . import dit_chain as C

    q3 = np.asarray(q3, np.float32).reshape(tokens, 3 * DM)
    qg, kg = (adaln.bf(g) for g in norm_pair(q_norm))
    q = C.head_prep(q3[:, :DM], angles, qg)[:, :DM]
    k = C.head_prep(q3[:, DM:2 * DM], angles, kg)[:, :DM]
    return C.attn(q, k, q3[:, 2 * DM:])[:, :DM]
