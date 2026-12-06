"""References of Qwen4's own pieces (GGUF ``qwen4exp``: llama.cpp's ``src/models/qwen4exp.cpp``; its goldens:
``goldens.text``): numpy float32 with tokens as the leading axis. The rest of a layer is Qwen3.6's (``ref``): the GDN
(its output gate a sigmoid: ``gated_norm_sigmoid``), the attention (over QSA's selection), the MoE FFN.

``Qwen4Ref`` reads a file's weights (dequantized when first read, then kept) and runs:

- ``hc_mix``: a hyper-connection mixer: the residual's streams (T, hc, n) RMS-normed each, the low-rank gate (down,
  SiLU, up; the scatter weights ``inject`` from the same down matmul), the streams' gated mean;
- ``hc_combine``: a block's output added to every stream, scaled by 2 sigmoid(inject);
- ``engram``: the n-gram embeddings' block at its layer (``EngramConfig``): key and value of a position's gathered rows,
  the per-stream signed-root gate of the key against the residual, the gated value's norm through the causal conv
  (``conv`` taps dilated by ``ngram``, over a history of earlier positions), the gated value and the conv's SiLU added
  to the streams;
- ``qsa_*``: QSA's block selection at an attention layer: the indexer's raw keys, a block's pooled key (the mean of
  its ``qsa_block`` raw keys, normed, RoPE at the block's first position), the indexer's queries, the block scores
  (the heads' ReLU'd dot products summed, scaled; -inf for a block that ends after the query) and the top
  ``indexer_top / qsa_block`` blocks (``top_blocks``: llama.cpp's partial sort, ties in its order).

``llama``: each matmul's activations rounded as llama.cpp's CPU rounds them for the weight's type
(``numerics.ggml_act``: Q8_0 blocks, Q8_K, bf16), so that a piece fed llama.cpp's input agrees with its output to
the summation order; without it the matmuls take the fp32 activations (the model's math)."""

import numpy as np

from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig

from ..np_ops import f32, rms_norm, sigmoid, silu
from ..numerics import ggml_act
from .ref import rope_partial


def gated_norm_sigmoid(o: np.ndarray, z: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    """Qwen4's GDN output gate: rms(o) * ssm_norm * sigmoid(z) per head (o, z (..., d))."""
    return rms_norm(o, w, eps) * sigmoid(z)


def visible_blocks(pos: np.ndarray, block: int) -> np.ndarray:
    """The blocks a query at a position sees (the complete ones up to it: blocks 0 .. (pos + 1) // block - 1; the
    (pos + 1) % block positions after them, up to pos, are its tail)."""
    return (np.asarray(pos) + 1) // block


def heap_select(v: np.ndarray, k: int) -> np.ndarray:
    """The indices ``std::partial_sort(first, first + k, last, a > b)`` leaves in its first k over values v (ggml's
    CPU top_k; libstdc++'s ``__heap_select``: a heap of the first k whose top is the least, then each later element
    greater than the top taking its place), in heap order."""
    vals = v.tolist()
    a = list(range(k))

    def adjust(hole: int, n: int, value: int) -> None:  # (__adjust_heap, then __push_heap)
        top = child = hole
        while child < (n - 1) // 2:
            child = 2 * (child + 1)
            if vals[a[child]] > vals[a[child - 1]]:
                child -= 1
            a[hole] = a[child]
            hole = child
        if n % 2 == 0 and child == (n - 2) // 2:
            child = 2 * (child + 1)
            a[hole] = a[child - 1]
            hole = child - 1
        parent = (hole - 1) // 2
        while hole > top and vals[a[parent]] > vals[value]:
            a[hole] = a[parent]
            hole = parent
            parent = (hole - 1) // 2
        a[hole] = value

    for parent in range((k - 2) // 2, -1, -1):
        adjust(parent, k, a[parent])
    for i in range(k, len(vals)):
        if vals[i] > vals[a[0]]:
            adjust(0, k, i)
    return np.array(a)


def top_blocks(scores: np.ndarray, k: int) -> np.ndarray:
    """(T, blocks) bool: the blocks of finite score among each row's top k (``heap_select``'s choice where the k-th
    value ties; a row with k or fewer finite scores: all of them)."""
    scores = f32(scores)
    if k >= scores.shape[1]:
        return np.isfinite(scores)
    kth = -np.partition(-scores, k - 1, axis=1)[:, k - 1:k]
    sel = (scores > kth) | ((scores == kth) & ((scores >= kth).sum(1, keepdims=True) == k))
    for t in np.flatnonzero(np.isfinite(kth[:, 0]) & ((scores >= kth).sum(1) > k)):
        sel[t] = False
        sel[t, heap_select(scores[t], k)] = True
    return sel & np.isfinite(scores)


class Qwen4Ref:
    """A Qwen4 file's pieces (module docstring) over its weights."""

    def __init__(self, g: GGUFFile, *, llama: bool = True):
        self.g, self.cfg, self.llama = g, QwenConfig.from_gguf(g), llama
        self.hc, self.n = self.cfg.hc, self.cfg.hidden_size
        self._w: dict[str, np.ndarray] = {}

    def w(self, name: str) -> np.ndarray:
        """A weight (rows, cols) fp32 (a vector (cols,)), kept once read."""
        if name not in self._w:
            t = self.g.tensor(name)
            w = self.g.rows(name, np.arange(t.rows)) if t.rows > 1 else t.dequantize()
            self._w[name] = f32(w).reshape(t.rows, t.cols) if t.rows > 1 else f32(w).reshape(-1)
        return self._w[name]

    def mm(self, x: np.ndarray, name: str) -> np.ndarray:
        """x (..., K) @ W.T, x as llama.cpp reads it (``llama``)."""
        x = f32(x)
        return f32(ggml_act(x, self.g.tensor_info[name][1]) if self.llama else x) @ self.w(name).T

    def norm(self, x: np.ndarray, name: str) -> np.ndarray:
        """The streams' RMS norm (x (T, hc, n)) by a weight (hc n)."""
        return rms_norm(x, self.w(name).reshape(self.hc, self.n), self.cfg.rms_norm_eps)

    # ------------------------------------------------------------------
    # Hyper-connections
    # ------------------------------------------------------------------

    def hc_mix(self, x: np.ndarray, prefix: str, xn: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """A mixer (``prefix``: ``blk.L.hc_attn``, ``blk.L.hc_ffn``, ``output_hc``, ``blk.L.nextn.hc_head``) of the
        residual x (T, hc, n): llama.cpp's tensors "hc_norm" (T, hc n), "hc_inject" (T, hc; a mixer with
        ``_down_inject``), "hc_gate" (T, hc n), "hc_mixed" (T, n); ``xn``: the normed streams to go on from in place of
        "hc_norm" (llama.cpp's)."""
        T, hc = x.shape[0], self.hc
        out = {"hc_norm": self.norm(x, f"{prefix}_norm.weight").reshape(T, hc * self.n)}
        xn = out["hc_norm"] if xn is None else f32(xn).reshape(T, hc * self.n)
        if f"{prefix}_down_inject.weight" in self.g:
            lo = self.mm(xn, f"{prefix}_down_inject.weight") * np.float32(1 / hc)
            lo, out["hc_inject"] = lo[:, :-hc], lo[:, -hc:]
        else:
            lo = self.mm(xn, f"{prefix}_down.weight") * np.float32(1 / hc)
        out["hc_gate"] = gate = self.mm(silu(lo), f"{prefix}_up.weight")
        g = (xn * sigmoid(gate)).reshape(T, hc, self.n)
        out["hc_mixed"] = g.sum(1, dtype=np.float32) * np.float32(1 / hc)
        return out

    @staticmethod
    def hc_combine(res: np.ndarray, out: np.ndarray, inject: np.ndarray) -> np.ndarray:
        """The residual (T, hc, n) after a block's output (T, n) with the mixer's scatter weights (T, hc)."""
        return f32(res) + f32(out)[:, None, :] * (np.float32(2) * sigmoid(inject))[:, :, None]

    # ------------------------------------------------------------------
    # n-gram embeddings
    # ------------------------------------------------------------------

    def engram(self, emb: np.ndarray, x: np.ndarray, hist: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """The block at its layer over the positions' gathered rows ``emb`` (T, heads dim, fp32: ``Engram.embed``) and
        the residual x (T, hc, n); ``hist``: the conv's input at the ``history`` positions before (zeros: none).
        llama.cpp's "ple_gate" (T, hc, 1), "ple_gated_value", "ple_conv_out" (T, hc, n); "out": the residual after it
        (T, hc, n); "hist": the history after the positions."""
        e = self.cfg.engram
        p = f"blk.{e.layer}.ple_"
        T, hc, n = x.shape
        key = self.norm(self.mm(emb, p + "key.weight").reshape(T, hc, n), p + "norm_key.weight")
        value = self.mm(emb, p + "value.weight")
        query = self.norm(x, p + "norm_query.weight")
        s = (key * query).sum(-1, dtype=np.float32) * np.float32(1 / np.sqrt(np.float32(n)))
        gate = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), np.float32(1e-6))))[..., None]
        gated = value[:, None, :] * gate
        normed = self.norm(gated, p + "norm_conv.weight").reshape(T, hc * n)
        hist = np.zeros((e.history, hc * n), np.float32) if hist is None else f32(hist)
        xs = np.concatenate([hist, normed])
        w = self.w(p + "conv1d.weight")  # (hc n, conv; fp16 taps on fp32 inputs, in llama.cpp too)
        conv = np.zeros((T, hc * n), np.float64)
        for k in range(e.conv):
            back = (e.conv - 1 - k) * e.ngram
            conv += xs[e.history - back:e.history - back + T].astype(np.float64) * w[:, k]
        conv_out = silu(f32(conv)).reshape(T, hc, n)
        return {"ple_gate": gate, "ple_gated_value": gated, "ple_conv_out": conv_out,
                "out": f32(x) + (gated + conv_out), "hist": xs[-e.history:]}

    # ------------------------------------------------------------------
    # QSA's selection
    # ------------------------------------------------------------------

    def qsa_keys(self, layer: int, x: np.ndarray) -> np.ndarray:
        """The indexer's raw keys (T, dim) of the layer's mixed input x (T, n): llama.cpp's "indexer_k_raw"."""
        return self.mm(x, f"blk.{layer}.indexer.k_proj.weight")

    def qsa_pool(self, layer: int, k_raw: np.ndarray) -> np.ndarray:
        """The pooled keys (blocks, dim) of a sequence's raw keys from position 0 (its complete blocks)."""
        c = self.cfg
        b = len(k_raw) // c.qsa_block
        r = f32(k_raw)[:b * c.qsa_block].reshape(b, c.qsa_block, -1)
        m = r[:, 0].copy()
        for i in range(1, c.qsa_block):
            m += r[:, i]
        m = rms_norm(m * np.float32(1 / c.qsa_block), self.w(f"blk.{layer}.indexer.k_norm.weight"), c.rms_norm_eps)
        return rope_partial(m[:, None], c.rope_theta(np.arange(b) * c.qsa_block))[:, 0]

    def qsa_query(self, layer: int, x: np.ndarray, pos: np.ndarray) -> np.ndarray:
        """The indexer's queries (T, heads, dim) of x (T, n) at positions pos: llama.cpp's "indexer_q"."""
        c = self.cfg
        q = self.mm(x, f"blk.{layer}.indexer.q_proj.weight").reshape(len(x), c.indexer_heads, c.indexer_dim)
        q = rms_norm(q, self.w(f"blk.{layer}.indexer.q_norm.weight"), c.rms_norm_eps)
        return rope_partial(q, c.rope_theta(pos))

    def qsa_scores(self, q: np.ndarray, pooled: np.ndarray, pos: np.ndarray, blocks: int = 0) -> np.ndarray:
        """(T, blocks) the block scores of queries q (T, heads, dim) at positions pos against pooled keys (B, dim),
        -inf where a query does not see the block (``blocks``: the row's length, B at least): llama.cpp's
        "indexer_score"."""
        qk = np.einsum("thd,bd->thb", f32(q), f32(pooled), dtype=np.float32)
        s = (np.maximum(qk, 0) * np.float32(1 / np.sqrt(np.float32(self.cfg.indexer_dim)))).sum(1, dtype=np.float32)
        out = np.full((len(q), max(blocks, len(pooled))), -np.inf, np.float32)
        out[:, :len(pooled)] = np.where(np.arange(len(pooled)) < visible_blocks(pos, self.cfg.qsa_block)[:, None], s,
                                        -np.inf)
        return out

    def qsa_select(self, scores: np.ndarray) -> np.ndarray:
        """(T, blocks) bool: the blocks a query attends (``top_blocks`` of ``indexer_top / qsa_block``; its tail
        besides)."""
        return top_blocks(scores, self.cfg.indexer_top // self.cfg.qsa_block)
