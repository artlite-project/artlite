"""CPU references of the DiT attention (``artlite.dit.attn``): ``exact`` (softmax in base 2 of the scores, float64) and
``emulate``, the cores' arithmetic (``core``'s K_ATTN) on the bfp16 operands: per key block of 64 the scores in fp32
(the MMUL's exact 8-term dots added in d-step order on the accumulators' adder, ``kmath_sim.add``), the last block's
masked keys, the rows' integer references m (raised per pair of row blocks when a vexp2(s - m) reaches 2^``core.ATT_T``,
and in each pass's first block, to the rows' maxima of bf16(s) rounded plus 1), P = kmath's chord2 of s - m as bfp16
blocks of 8 keys, l += P's row sums, O += P V (fp32, O and l times 2^(m - m') at a raise), then O / l as bfp16 (1 / l
from a correctly rounded inverse: the NPU's ``aie::inv`` is within an fp32 ULP of it)."""

import numpy as np

from artlite.dit import attn as A
from artlite.dit import core
from artlite.operators import bfp16
from artlite.operators.kmath.exponent import CHORD2_C

from ..operators import kmath_sim as ks

BIG = np.float32(1.5 * 2 ** 23)  # (``core``'s raise: an fp32 sum's integer grid)


def exact(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """softmax_2(q k^T) v of one head: q (queries, 128) in log2 units, k, v (keys, 128): float64."""
    s = np.asarray(q, np.float64) @ np.asarray(k, np.float64).T
    p = np.exp2(s - s.max(1, keepdims=True))
    return (p @ np.asarray(v, np.float64)) / p.sum(1, keepdims=True)


def _dots(a: np.ndarray, b: np.ndarray, acc: np.ndarray | None = None) -> np.ndarray:
    """acc + a b^T over 8-wide steps of the reduction (each step's dot exact, added on the accumulators' adder; acc
    None: the first step's result as is)."""
    for j in range(0, a.shape[1], 8):
        d = a[:, j:j + 8].astype(np.float64) @ b[:, j:j + 8].astype(np.float64).T
        acc = ks._f32(d) if acc is None else ks.add(acc, d)
    return acc


def _ldexp(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """x 2^k (k <= 0 integers) by the exponent bits; a result below the normals (zero among them): 0 (``core``'s
    raise)."""
    b = x.view(np.int32).astype(np.int64)
    k23 = k.astype(np.int64) << 23
    keep = (b & 0x7F800000) > -k23
    return np.where(keep, b + k23, 0).astype(np.int32).view(np.float32)


def _p(s: np.ndarray, bias: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P (bfp16 values, blocks of 8 keys) of scores s (rows, 64) and the rows' bias -m; and vexp2(s - m)."""
    a = ks.mac(s, bias[:, None], 1.0)
    e1 = ks.vexp2(a)
    e2 = ks.vexp2(ks.add(a, 0.5))
    acc = ks.mac(ks.mul(e1, CHORD2_C[0]), e2, CHORD2_C[1])
    return bfp16.values(acc), e1


def emulate(q: np.ndarray, k: np.ndarray, v: np.ndarray, S: int) -> np.ndarray:
    """O of one head as the cores compute it: q (queries, 128), k, v (nk keys, 128) the bfp16 values (q, k blocks of 8
    channels; v blocks of 8 keys), S the sequence's keys (the rest masked). Returns fp32 (queries, 128): O / l's bfp16
    values."""
    nq, nk = q.shape[0], k.shape[0]
    nkb = nk // A.KB
    mask = np.where(np.arange(A.KB) < S - A.KB * (nkb - 1), 0.0, A.MASKED).astype(np.float32)
    o = np.zeros((nq, A.HD), np.float32)
    lsum = np.zeros(nq, np.float32)
    bias = np.zeros(nq, np.float32)
    pairs = np.arange(nq).reshape(-1, 16)  # (a core's pair of row blocks: 16 queries)
    for b in range(nkb):
        kb, vb = k[A.KB * b:A.KB * (b + 1)], v[A.KB * b:A.KB * (b + 1)]
        s = _dots(q, kb)
        if b == nkb - 1 and S % A.KB:
            s = ks.mac(s, mask[None, :], 1.0)
        p, e1 = _p(s, bias)
        raised = np.ones(len(pairs), bool) if b == 0 else (e1.reshape(len(pairs), -1) >= 2 ** core.ATT_T).any(1)
        rows = pairs[raised].reshape(-1)
        if len(rows):
            t = ks.add(ks.bf16(s[rows]).max(1), BIG)
            cand = ks.bf16(ks.add(BIG - 1, -t))
            if b == 0:
                bias[rows] = cand
            else:
                nb = np.minimum(bias[rows], cand)
                kk = np.maximum(nb - bias[rows], -64).astype(np.int64)  # (``core``: past 64 below fp32's resolution)
                o[rows] = _ldexp(o[rows], kk[:, None])
                lsum[rows] = _ldexp(lsum[rows], kk)
                bias[rows] = nb
            p[rows] = _p(s[rows], bias[rows])[0]
        for kp in range(0, A.KB, 8):
            lsum = ks.add(lsum, p[:, kp:kp + 8].astype(np.float64).sum(1))
            o = _dots(p[:, kp:kp + 8], vb[kp:kp + 8].T, o)
    r = (np.float32(1) / (8 * lsum).astype(np.float32)) * np.float32(8)
    return bfp16.values(ks.mulff(o, np.repeat(r[:, None], A.HD, 1)))
