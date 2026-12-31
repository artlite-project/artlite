"""The host side of an MoE layer's prefill: the routing of a chunk's tokens (the router GEMM's logits -> the top k of
every token and their weights: ``route``) and the experts' chunks dealt to the columns (``Plan``), for the columns'
control streams of the work-list operators (``expert_gemm``, ``gather``: their ``streams``).

The routing is llama.cpp's (``build_moe_ffn``: the top k, the weights renormalized): the k largest logits (ties to the
lower id, as the decode cores' routing: ``decode.route``), w = e^(l - l_max) over the k (softmax gating, qwen35moe) or
sigmoid(l) (flint), normalized; a gated shared expert's gate sigmoid(l_s). With a bias per expert (minicpm5_moe) the k
largest are of sigmoid(l) + bias, the weights still of sigmoid(l), times a scale (``decode.route``'s
``render(bias=True)``).

A chunk is up to ``CHUNK`` of one expert's (token, slot) pairs, in token order (the rows without a pair repeat its
first token, their outputs never read; a model's plan may have chunks of 2 strips: ``Plan.empty``'s ``chunk``). Its rows
are 3 strips of ``STRIP``, a MAC core's each, which computes a k-tile in
bands of ``BAND`` rows, those with a pair (a C tile in halves takes all four from the third on: ``expert_gemm``): a chunk
takes as long as its fullest strip's bands. So up to STRIP pairs go into the first strip, more into all three, their bands
dealt evenly (``strip_rows``), and the ceil(r / CHUNK) chunks of an expert of r pairs share them evenly where that leaves
each strip a band short (else whole chunks and the rest: Inkling 2's NVFP4 experts 1.5% faster with 1024 and 4096 tokens
than with whole chunks always). Two chunks of one expert are dealt as a pair, slot j of an even column and of the next
one, whose weights are read once for both (``expert_gemm``): the pairs of all the experts first, in turn, then the chunks
left over, each column at most one chunk more than another. Column c's chunk k reads its tokens' rows into its slot k of
the gathered inputs (XP) and writes its slot k of H and of Y; the combine finds token t's slot i output at ``pos[t, i]``
(chunk slots of Y, column-major: column c's slots after column c - 1's capacity; a slot's layout:
``ExpertGemmOperator.y_layout``)."""

from dataclasses import dataclass

import numpy as np

from .. import _native
from ..decode.route import column_experts, top_k_bias
from ..operators.design import COLS

CHUNK, STRIP, BAND = 192, 64, 16  # the pairs of a chunk, of its strips (``expert_gemm``'s 3 MAC rows'), a MMUL band's


def strip_rows(sizes: np.ndarray, chunk: int = CHUNK) -> np.ndarray:
    """(..., chunk / STRIP) the pairs in each strip of chunks (up to ``chunk`` pairs) of ``sizes`` pairs (module docstring;
    ``artlite::MoeChunks::run``)."""
    n = np.asarray(sizes)[..., None]
    bands = -(-n // BAND)
    run = np.where(n <= STRIP, STRIP, -(-bands // (chunk // STRIP)) * BAND)
    return np.clip(n - np.arange(chunk // STRIP) * run, 0, run)


def router_offsets(E: int, pitch: int) -> np.ndarray:
    """(E,) int32: each expert's offset in a token's row of the router GEMM's output, column c's E / 8 logits from c
    ``pitch`` on in ``decode.route.column_experts``' order."""
    rows = column_experts(E)
    out = np.empty(E, np.int32)
    out[rows] = pitch * np.arange(COLS)[:, None] + np.arange(rows.shape[1])
    return out


def route(logits: np.ndarray, k: int, *, E: int = 0, per_col: int = 0, pitch: int = 0, gating: str = "softmax",
          bias: np.ndarray | None = None, scale: float = 1.0, offsets: np.ndarray | None = None,
          logit_bias: np.ndarray | None = None,
          out: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(ids (T, k) int32, largest first, ties to the lower id; weights (T, k) float32 that add up to ``scale``) of fp32
    logits: (T, E), or rows of the router GEMM's layout (expert e at (e / per_col) pitch + e % per_col of its row)
    (``_native.moe_route``; ``gating`` "sigmoid": sigmoid(l) over their sum, at least 2^-14: less than ``scale`` where
    the sum is below that). ``bias`` (sigmoid gating: (E,) the experts' selection biases,
    ``decode.route.centred_bias``'s): the k largest of sigmoid(l) + bias, weighted as without it
    (``decode.route.top_k_bias``); its rows may give each expert's place by ``offsets`` (``router_offsets``) instead of
    per_col and pitch, as may those of a routing by ``logit_bias`` ((E,) fp32, added to the logits: gpt-oss's).
    ``out``: the arrays they go into (at least T rows)."""
    assert gating in ("softmax", "sigmoid"), gating
    lg = np.ascontiguousarray(logits, np.float32)
    T, row = lg.shape
    E = E or (row if offsets is None else len(offsets))
    ids, w = (np.empty((T, k), np.int32), np.empty((T, k), np.float32)) if out is None else (a[:T] for a in out)
    if bias is not None:
        assert gating == "sigmoid", gating
        return top_k_bias(lg, k, bias, np.full(E, scale), E=E, per_col=per_col, pitch=pitch, offsets=offsets, clamp=True,
                          out=(ids, w))
    if logit_bias is not None:  # (each token's logits in the experts' order)
        at = (np.arange(E) // (per_col or E) * pitch + np.arange(E) % (per_col or E)) if offsets is None else offsets
        lg, row, per_col, pitch = np.ascontiguousarray(lg[:, at] + np.asarray(logit_bias, np.float32)), E, 0, 0
    else:
        assert offsets is None, "offsets: the biased routings'"
    _native.moe_route(lg.reshape(-1), T, row, per_col or E, pitch, E, ids, w, gating == "sigmoid")
    if scale != 1.0:
        w *= np.float32(scale)
    return ids, w


@dataclass
class Plan:
    """An MoE layer's chunks (of ``chunk`` pairs, CHUNK by default) for T tokens' routing (``ids`` (T, k)), dealt to the
    columns of ``cap`` slots each. Per column c ``counts[c]`` chunks, the first ``shared[c]`` of them halves of pairs; its chunk k: its expert
    ``experts[c, k]``, its pairs ``sizes[c, k]`` (0 past the counts) and their tokens ``rows[c, k]`` (chunk; in rows without
    a pair: the first). ``pos`` (T, k) the row ((c cap + k) chunk + j) of each (token, slot). Every column has a chunk
    (the streams end by its tokens): with fewer chunks than columns (k < COLS, tokens that choose the same experts) the
    others take one row of the first chunk, its output never read. int32."""

    experts: np.ndarray
    counts: np.ndarray
    shared: np.ndarray
    sizes: np.ndarray
    rows: np.ndarray
    pos: np.ndarray

    @classmethod
    def empty(cls, *, cap: int, T: int, K: int, chunk: int = CHUNK) -> "Plan":
        """The arrays of a plan of up to T tokens' K experts in chunks of ``chunk`` pairs, not set."""
        return cls(*(np.empty(s, np.int32) for s in ((COLS, cap), COLS, COLS, (COLS, cap), (COLS, cap, chunk), (T, K))))

    @classmethod
    def of(cls, ids: np.ndarray, *, cap: int, E: int, chunk: int = CHUNK, out: "Plan | None" = None) -> "Plan":
        """The plan of a routing of E experts (``_native.moe_plan``), in the arrays of ``out`` (``empty``: a layer's
        after another's, of its chunks; fresh memory costs as much as the plan)."""
        ids = np.ascontiguousarray(ids, np.int32)
        p = cls.empty(cap=cap, T=ids.shape[0], K=ids.shape[1], chunk=chunk) if out is None else out
        assert p.experts.shape == (COLS, cap)
        p = cls(p.experts, p.counts, p.shared, p.sizes, p.rows, p.pos[:ids.shape[0]])
        _native.moe_plan(ids, E, p.chunks, p.pos)
        return p

    @property
    def chunks(self) -> tuple[np.ndarray, ...]:
        """The chunks' arrays (``_native``'s: artlite::MoeChunks)."""
        return self.experts, self.counts, self.shared, self.sizes, self.rows
