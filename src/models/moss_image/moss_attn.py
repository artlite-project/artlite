"""The DiT block's attention (MHA-24, head_dim 128, 64 rotated pairs) on the NPU: the decode overlay's attention cores,
driven past the whole chunk (`moss_chain`'s attention segment).

The block's attention is *non-causal over the chunk's 512 tokens*: every row sees every key. The decode design's rows
see a cache's positions up to their own, so the chunk's K / V records are the per-head cache (positions 0 .. T - 1) and
a pass's rows sit at the positions T .. T + S - 1, past every one of them: each row then sees the whole chunk. The
pass's own new K / V rows are zero (the chunk is already complete in the cache), so the only keys a row sees beyond the
chunk are those few zero rows: a zero key scores 0, which costs one of the chunk's T keys' weights in the softmax's
denominator (a zero row's V adds nothing). Their count is the row's index in the pass (1 .. S), so a pass's last row
pays S keys of T: the segment's measured rel-L2 carries it (``tests/moss_image/test_dit.py``).

Rows come 4 to a pass (`AttnShape.slots`; the 8-slot design is the one-pass form and is refused for more KV heads than
columns), so a 512-token chunk takes 128 passes. Every pass has the *same* cache (the chunk's K / V) and the same
positions, so one transaction's words are replayed with only the pass's q objects and its rows' angles written between
dispatches (`run`).

The block has no output gate: the q objects' gates are 16 (sigmoid(16) rounds to 1.0 in bf16). The design's core scale
is q k log2(e) / 16 at every head dim while the block's softmax is q k / sqrt(hd): the host's q-norm weight carries the
difference (16 / sqrt(hd)), so the design's exponents are the block's.

The design's per-head K / Q norms are the DiT's `adaln.head_rms` (its eps baked into the kernels: ``EPS``, 1e-6 as the
decode designs' ``cfg.rms_norm_eps``; the host's 1e-5 is within 1e-5 relative of it, invisible in bf16), and its
rotate-half on the first 2 * rot dims is the DiT's (`adaln.rope_rot`: pairs (k, k + 64)): the chunk's angles
(`adaln.rope_angles`) reach the cores as the F_ATT objects' cos / sin rows.
"""

from __future__ import annotations

import math
import time

import numpy as np

from artlite.decode import attn256 as AT
from artlite.decode import gemv
from artlite.decode import kv as KV
from artlite.decode import protocol as PR
from artlite.decode.attn256_design import Attn256DecodeOperator
from artlite.model_config import QwenConfig
from artlite.operators.design import COLS
from artlite.overlay import OverlayDevice, Sequence, Transaction

DM, HEADS, HD = 3072, 24, 128
ROT = 64
AB, A_OBJ = 4608, 9216  # (a cache group packs into one A object: 2 x 4608)
SLOTS = 4  # (rows per pass: the sub-step designs' slots)
EPS = 1e-6  # (the design's kernels' per-head RMSNorm eps)
GATE = 16.0  # (sigmoid(16) rounds to 1.0 in bf16: the block has no output gate)
SCALE = 16.0 / math.sqrt(HD)  # (the design's q k log2(e) / 16 against the block's q k / sqrt(hd))


def norm_pair(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A q / k per-head gamma argument: one array used for both norms, or the (2, hd) pair [q | k] (the checkpoint's
    `q_norm` and `k_norm` differ; the synthetic models carry one)."""
    a = np.asarray(v, np.float32)
    if a.ndim == 2:
        return np.asarray(a[0], np.float32), np.asarray(a[1], np.float32)
    return a, a
RING = 2  # (a KV head's ring slots (decode.vring): the pass's open records' V rows)


def config(tokens: int) -> QwenConfig:
    """The block's attention as the design's config: MHA (24 KV heads = 24 query heads), head_dim 128, rope 128 dims
    (the whole head), the cache's positions incl. the pass's own group."""
    pos = -(-(tokens + SLOTS) // 32) * 32
    return QwenConfig(vocab_size=1024, hidden_size=DM, intermediate_size=8192, num_hidden_layers=42,
                      num_attention_heads=HEADS, num_key_value_heads=HEADS, head_dim=HD, attention=(True,) * 42,
                      ssm_conv=4, ssm_state=128, ssm_k_heads=16, ssm_v_heads=32, rms_norm_eps=EPS, rope_base=10000.0,
                      rope_dims=2 * ROT, rope_sections=(21, 21, 22), rope_section_order="tyxz", nextn_layers=0,
                      max_position_embeddings=pos, eos_token_ids=(), sampling={})


def bits(v: np.ndarray) -> np.ndarray:
    """bf16 values as the uint8 words a fill writes (hi, lo)."""
    v = np.ascontiguousarray(np.asarray(v, np.float32)).view(np.uint32).__rshift__(16).astype(np.uint16)
    return v.view(np.uint8)


def to_f32(u: np.ndarray) -> np.ndarray:
    return (np.asarray(u, np.uint16).astype(np.uint32) << 16).view(np.float32)


def norm_rope(x: np.ndarray, w: np.ndarray, cs: tuple[np.ndarray, np.ndarray], eps: float = EPS) -> np.ndarray:
    """A head's K (or Q) as the core computes it: RMS-normed with w, the first 2 ROT dims rotated by cs (NeoX)."""
    c, s = (np.asarray(v, np.float64) for v in cs)
    x = np.asarray(x, np.float64)
    y = x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * np.asarray(w, np.float64)
    a, b = y[..., :ROT].copy(), y[..., ROT:2 * ROT].copy()
    y[..., :ROT], y[..., ROT:2 * ROT] = a * c - b * s, a * s + b * c
    return y


def ref(q: np.ndarray, k: np.ndarray, v: np.ndarray, *, q_norm: np.ndarray, k_norm: np.ndarray,
        cos: np.ndarray, sin: np.ndarray, eps: float = EPS) -> np.ndarray:
    """The block's attention of a pass's rows, fp64: per head the per-head RMSNorm of q and k (``q_norm`` /
    ``k_norm``), the rotate-half of (``cos``, ``sin``) (n, ROT each, a row per query), then softmax(q k / sqrt(hd)) v —
    non-causal, every key."""
    qq = norm_rope(q, q_norm, (cos, sin), eps)
    kk = norm_rope(k, k_norm, (cos, sin), eps)
    sc = np.asarray(qq, np.float64) @ np.asarray(kk, np.float64).T / math.sqrt(HD)
    pr = np.exp(sc - sc.max(-1, keepdims=True))
    return (pr @ np.asarray(v, np.float64)) / pr.sum(-1, keepdims=True)


class BlockAttention:
    """The block's attention on the NPU: the chunk's K / V records as the cache (built once a chunk), a pass of
    ``SLOTS`` rows per dispatch at the positions past it, the rows' o back to the block's head rows."""

    def __init__(self, tokens: int = 512) -> None:
        self.tokens = tokens
        self.cfg = config(tokens)
        self.ash = AT.AttnShape(self.cfg, self.cfg.max_position_embeddings, a_bytes=AB, a_obj=A_OBJ, slots=SLOTS,
                                spec=AT.AttnSpec(hd=HD, rot=ROT))
        ash = self.ash
        assert ash.groups * 32 >= tokens + SLOTS and ash.hpc == HEADS // COLS == ash.qc and ash.rqc == 1, (ash.hpc,)
        self.op = Attn256DecodeOperator(hidden=DM, rows={"BFP16": gemv.tile_rows_of("BFP16", A_OBJ, 4)},
                                       tile_bytes=A_OBJ, eps=EPS, attn=ash, slots=SLOTS)
        self.dev = OverlayDevice(self.op)
        self.POS = tokens  # (a pass's rows: past the whole cache)
        self.G = self.POS // 32 + 1  # (its last row's group: the range's groups)
        self.g = self.POS // 32
        self.nt = ash.records(SLOTS)
        self.hb = ash.head_bytes  # (a KV head's cache: the design's groups)
        self.rb = RING * A_OBJ  # (its ring)
        self.nr = self.nt * 2 * ash.rec_k + self.nt * (ash.rec_v + ash.rows_b)
        self.dev.alloc("KV", HEADS * (self.hb + self.rb) + 64)
        fatt = ash.u * COLS * PR.XB
        self.qobj = self.kvo = COLS * SLOTS * PR.XB
        self.x0, self.xq, self.xk = 0, fatt, fatt + self.qobj
        self.dev.alloc("ACT", fatt + self.qobj + self.kvo + 256)
        self.ob = ash.rqc * ash.nd * SLOTS * 8 * 2  # (a round's and column's o: bf16)
        self.dev.alloc("OUT", ash.hpc * COLS * self.ob)
        self.dev.alloc("REC", COLS * self.nr)
        self.tr = self._sequence()
        self.ms: list[float] = []

    # ---- the chunk's cache

    def cache(self, k: np.ndarray, v: np.ndarray, k_norm: np.ndarray, angles: np.ndarray) -> None:
        """The chunk's K / V as the cache: ``k`` / ``v`` the (tokens, DM) rows of the chain's qkv (the K raw: the
        cores norm and rotate what they write, as the block does), the chunk's ``angles`` (tokens, ROT)."""
        dev, pos = self.dev, self.cfg.max_position_embeddings
        kn = np.zeros((HEADS, pos, HD), np.float32)
        vn = np.zeros((HEADS, pos, HD), np.float32)
        kk = np.asarray(k, np.float32).reshape(self.tokens, HEADS, HD)
        cs = (np.cos(angles[:, :ROT]), np.sin(angles[:, :ROT]))
        for h in range(HEADS):
            kn[h, :self.tokens] = norm_rope(kk[:, h], k_norm, cs)  # ([token][pair] of the whole chunk)
        vn[:, :self.tokens] = np.asarray(v, np.float32).reshape(self.tokens, HEADS, HD).transpose(1, 0, 2)
        groups = [KV.kv_groups(kn[h], vn[h], AB, 1, dmajor=True) for h in range(HEADS)]
        kvv = dev.view("KV")
        kvv[:] = 0
        for h in range(HEADS):
            kvv[h * self.hb:(h + 1) * self.hb] = groups[h].reshape(-1)
        dev.flush("KV")
        self.cache_rows = [KV.kv_from_groups(groups[h], HD, dmajor=True) for h in range(HEADS)]  # (as stored)

    # ---- the transaction (one pass's words; the same words serve every pass)

    def _addrs(self, c: int, u: int) -> tuple[int, int]:
        h = c * self.ash.hpc + u
        return self.dev.address("KV", h * self.hb), self.dev.address("KV", HEADS * self.hb + h * self.rb)

    def _sequence(self) -> Transaction:
        ash, dev, op = self.ash, self.dev, self.op
        seq = Sequence(op, inputs=("X",))
        for u in range(ash.hpc):
            for c in range(COLS):
                base, ring = self._addrs(c, u)
                seq.fill("A", c, base, ash.a_objs * self.G * A_OBJ)  # (the head's whole cache: G groups)
                for t in range(self.nt):
                    seq.fill("A", c, ring + (((self.POS // 8) & 1) * A_OBJ), A_OBJ)  # (the open record's ring slot)
                seq.fill("A", c, base + ash.a_objs * self.g * A_OBJ, ash.a_objs * A_OBJ)  # (the pass's group again)
                seq.fill("X", c, dev.address("ACT", self.x0 + (c * ash.u + u) * PR.XB), PR.XB)
                seq.fill("X", c, dev.address("ACT", self.xq + c * SLOTS * PR.XB), SLOTS * PR.XB)
                seq.fill("X", c, dev.address("ACT", self.xk + c * SLOTS * PR.XB), SLOTS * PR.XB)
            for c in range(COLS):
                seq.drain("C", c, dev.address("OUT", (u * COLS + c) * self.ob), self.ob)
                seq.drain("C", c, dev.address("REC", c * self.nr), self.nr)
            if u + 1 < ash.hpc:
                seq.sync()
        seq.sync(fills=True)
        return Transaction(dev, seq.words())

    # ---- the rows

    def run(self, q3: np.ndarray, q_norm: np.ndarray, angles: np.ndarray, *, timing: int = 0) -> dict:
        """The chunk's attention: ``q3`` the chain's qkv rows (q | k | v of its (tokens, 3 * DM) stream, q and k raw),
        ``q_norm`` the heads' norm weight (HD) and the chunk's ``angles`` (tokens, ROT); ``timing``: measured passes
        after a warm-up (the dispatch alone, ms). Returns the o rows (tokens, DM) and the passes' ms."""
        ash = self.ash
        q = np.asarray(q3, np.float32).reshape(self.tokens, 3, HEADS, HD)
        kg, kn = norm_pair(q_norm)
        qn = kn * SCALE * np.float32(np.log2(np.e) / 16)  # (the design's core scale)
        kn = np.asarray(kg, np.float32)
        a8 = self.dev.view("ACT")
        cos, sin = np.cos(angles[:, :ROT]), np.sin(angles[:, :ROT])
        npass = -(-self.tokens // SLOTS)
        out = np.zeros((self.tokens, DM), np.float32)
        self.ms = []
        for k in range(1 + timing):
            record = bool(timing) and k > 0
            outs = np.zeros((self.tokens, DM), np.float32)
            for p in range(npass):
                t0 = p * SLOTS
                for c in range(COLS):
                    for u in range(ash.hpc):
                        o = self.x0 + (c * ash.u + u) * PR.XB
                        m = np.zeros(PR.META, np.int32)
                        sw = AT.SPLIT_HEADS | (u << 2)
                        m[PR.M_FLAGS], m[PR.M_NS], m[PR.M_SKIP] = AT.F_ATT, SLOTS, 2 * SLOTS
                        m[PR.M_NREL], m[AT.M_POS], m[AT.M_SPLIT] = ash.n_rel(c, sw, SLOTS), self.POS, sw
                        m[AT.M_NTAIL] = self.nt
                        m[PR.M_NASKIP], m[AT.M_G0], m[AT.M_GATT], m[AT.M_GJ] = (ash.a_objs * self.G + self.nt
                                                                               + ash.hold, 0, self.G, self.g)
                        a8[o:o + 4 * PR.META] = m.view(np.uint8)
                        nrm = np.zeros(2 * HD + 2 * ROT * ash.smax, np.float32)
                        nrm[:HD], nrm[HD:2 * HD] = qn, kn
                        for s in range(SLOTS):
                            lo = 2 * HD + 2 * ROT * s
                            j = min(t0 + s, self.tokens - 1)
                            nrm[lo:lo + ROT], nrm[lo + ROT:lo + 2 * ROT] = cos[j], sin[j]
                        a8[o + 4 * PR.META:o + 4 * PR.META + nrm.nbytes] = nrm.view(np.uint8)
                    for s in range(SLOTS):
                        j = min(t0 + s, self.tokens - 1)
                        qo = np.zeros((ash.qc, 2 * HD), np.float32)
                        for u in range(ash.hpc):
                            qo[u, :HD] = q[j, 0, c * ash.qc + u]
                            qo[u, HD:] = GATE
                        q0 = self.xq + (c * SLOTS + s) * PR.XB + 4 * PR.META
                        a8[q0:q0 + ash.qc * 2 * HD * 2] = bits(qo.reshape(-1))
                        k0 = self.xk + (c * SLOTS + s) * PR.XB + 4 * PR.META
                        a8[k0:k0 + ash.hpc * 2 * HD * 2] = bits(np.zeros((ash.hpc, 2 * HD), np.float32).reshape(-1))
                self.dev.flush("ACT")
                t1 = time.perf_counter()
                self.dev.dispatch(self.tr)
                t2 = time.perf_counter()
                self.dev.fetch("OUT")
                if record:
                    self.ms.append(t2 - t1)
                if k:
                    continue
                out_u16 = self.dev.view("OUT").view(np.uint16)
                for u in range(ash.hpc):
                    for c in range(COLS):
                        o0 = (u * COLS + c) * self.ob // 2
                        o_c = to_f32(out_u16[o0:o0 + self.ob // 2]).reshape(ash.nd, SLOTS, 8)
                        for s in range(SLOTS):
                            if t0 + s < self.tokens:
                                outs[t0 + s, (c * ash.qc + u) * HD:(c * ash.qc + u + 1) * HD] = o_c[:, s].reshape(HD)
            out = outs
        return {"o": out, "passes": npass,
                "pass_ms": float(np.median(self.ms) * 1e3) if self.ms else 0.0,
                "pass_ms_sum": float(np.sum(self.ms) * 1e3) if self.ms else 0.0}
