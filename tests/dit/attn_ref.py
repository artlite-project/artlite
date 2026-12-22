"""CPU references of the DiT attention (``artlite.dit.attn``): ``exact`` (softmax in base 2 of the scores, float64) and
``emulate``, the cores' arithmetic (``core``'s K_ATTN) on the bfp16 operands: per key block of 64 the scores less the
rows' integer references m as bf16 (the MMUL's exact 8-term dots and -m added in the cores' order on the accumulators'
adder, ``kmath_sim``), the last block's masked keys, P = vexp2 of them as bfp16 blocks of 8 keys, l += P's sums (per
lane over the 8 key panels, a row's 8 lanes at the end), O += P V (fp32); a pair of row blocks' references raised
where one of its sums reaches 2^``core.ATT_T``, and in each pass's first block, by the rows' maxima rounded plus 1, as
bf16 rounded up (O and l times 2^(m - m')); then O / l as bfp16 (1 / l from a correctly rounded inverse: the NPU's
``aie::inv`` is within an fp32 ULP of it)."""

import numpy as np

from artlite.dit import attn as A
from artlite.dit import core
from artlite.operators import bfp16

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


def _down(x: np.ndarray) -> np.ndarray:
    """fp32 -> bf16 rounded down (``aie::rounding_mode::floor``), as fp32."""
    b = np.ascontiguousarray(x, np.float32).view(np.uint32)
    up = ((b >> 31) & ((b & 0xFFFF) != 0)) << 16  # (a negative value's magnitude rounds up)
    return ((b & 0xFFFF0000) + up).astype(np.uint32).view(np.float32)


def _ldexp(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """x 2^k (k <= 0 integers) by the exponent bits; a result below the normals (zero among them): 0 (``core``'s
    raise)."""
    b = x.view(np.int32).astype(np.int64)
    k23 = k.astype(np.int64) << 23
    keep = (b & 0x7F800000) > -k23
    return np.where(keep, b + k23, 0).astype(np.int32).view(np.float32)


def emulate(q: np.ndarray, k: np.ndarray, v: np.ndarray, S: int) -> np.ndarray:
    """O of one head as the cores compute it: q (queries, 128), k, v (nk keys, 128) the bfp16 values (q, k blocks of 8
    channels; v blocks of 8 keys), S the sequence's keys (the rest masked). Returns fp32 (queries, 128): O / l's bfp16
    values."""
    nq, nk = q.shape[0], k.shape[0]
    nkb = nk // A.KB
    mask = np.where(np.arange(A.KB) < S - A.KB * (nkb - 1), 0.0, A.MASKED).astype(np.float32)
    o = np.zeros((nq, A.HD), np.float32)
    lsum = np.zeros((nq, 8), np.float32)  # (per key of a panel: a row's sum is its 8 lanes')
    bias = np.zeros(nq, np.float32)
    pairs = np.arange(nq).reshape(-1, 16)  # (a core's pair of row blocks: 16 queries)

    def scores(rows: np.ndarray, kb: np.ndarray, last: bool) -> np.ndarray:
        a = ks.bf16(ks.mac(_dots(q[rows], kb), bias[rows, None], 1.0))
        return ks.bf16(ks.add(mask[None, :], a)) if last else a

    def probs(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        e = ks.vexp2(a)
        t = np.zeros((len(a), 8), np.float32)
        for kp in range(0, A.KB, 8):
            t = ks.mac(t, e[:, kp:kp + 8], 1.0)
        return bfp16.values(e), t

    for b in range(nkb):
        kb, vb = k[A.KB * b:A.KB * (b + 1)], v[A.KB * b:A.KB * (b + 1)]
        last = b == nkb - 1 and S % A.KB != 0
        a = scores(np.arange(nq), kb, last)
        p, t = probs(a)
        raised = np.ones(len(pairs), bool) if b == 0 else (ks.bf16(t).reshape(len(pairs), -1) >= 2 ** core.ATT_T).any(1)
        rows = pairs[raised].reshape(-1)
        if len(rows):
            old = bias[rows]
            now = _down(ks.add(BIG - 1, -ks.add(a[rows].max(1), BIG)))  # (-(the maximum rounded, plus 1))
            if b:
                now = _down(ks.add(old, np.minimum(now, 0)))
                kk = np.maximum(now - old, -64).astype(np.int64)  # (``core``: past 64 below fp32's resolution)
                o[rows] = _ldexp(o[rows], kk[:, None])
                lsum[rows] = _ldexp(lsum[rows], kk[:, None])
            bias[rows] = now
            p[rows], t[rows] = probs(scores(rows, kb, last))
        lsum = ks.add(t, lsum)
        for kp in range(0, A.KB, 8):
            o = _dots(p[:, kp:kp + 8], vb[kp:kp + 8].T, o)
    for n in (4, 2, 1):  # (``al::row8_reduce``: neighbours first)
        lsum = ks.add(lsum[:, 0:2 * n:2], lsum[:, 1:2 * n:2])
    r = np.float32(1) / lsum[:, 0]
    return bfp16.values(ks.mulff(o, np.repeat(r[:, None], A.HD, 1)))
