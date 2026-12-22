"""The host side of an MoE layer's prefill: the routing of a chunk's tokens (the router GEMM's logits -> the top k of
every token and their weights: ``route``) and the experts' chunks dealt to the columns (``Plan``), for the columns'
control streams of the work-list operators (``expert_gemm``, ``gather``: their ``streams``).

The routing is llama.cpp's (``build_moe_ffn``: the top k, the weights renormalized): the k largest logits (ties to the
lower id, as the decode cores' routing: ``decode.route``), w = e^(l - l_max) over the k (softmax gating, qwen35moe) or
sigmoid(l) (flint), normalized; a gated shared expert's gate sigmoid(l_s). With a bias per expert (minicpm5_moe) the k
largest are of sigmoid(l) + bias, the weights still of sigmoid(l), times a scale (``decode.route``'s
``render(bias=True)``).

A chunk is up to ``CHUNK`` of one expert's (token, slot) pairs, in token order; an expert of r pairs takes ceil(r /
CHUNK) chunks (its last one partial: the padding rows repeat its first token, their outputs never read). The chunks
go to the columns in turn (expert by expert, each column at most one chunk more than another: every chunk streams one
expert's weights, the work the columns share). Column c's chunk k reads its tokens' rows into its slot k of the
gathered inputs (XP) and writes its slot k of H and of Y; the combine finds token t's slot i output at ``pos[t, i]``
(chunk slots of Y, column-major: column c's slots after column c - 1's capacity; ``ExpertGemmOperator.y_offset``)."""

from dataclasses import dataclass

import numpy as np

from .. import _native
from ..decode.route import column_experts, top_k_bias
from ..operators.design import COLS
from .expert_gemm import CHUNK


def router_offsets(E: int, pitch: int) -> np.ndarray:
    """(E,) int32: each expert's offset in a token's row of the router GEMM's output, column c's E / 8 logits from c
    ``pitch`` on in ``decode.route.column_experts``' order."""
    rows = column_experts(E)
    out = np.empty(E, np.int32)
    out[rows] = pitch * np.arange(COLS)[:, None] + np.arange(rows.shape[1])
    return out


def route(logits: np.ndarray, k: int, *, E: int = 0, per_col: int = 0, pitch: int = 0, gating: str = "softmax",
          bias: np.ndarray | None = None, scale: float = 1.0,
          offsets: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(ids (T, k) int32, largest first, ties to the lower id; weights (T, k) float32 that add up to ``scale``) of fp32
    logits: (T, E), or rows of the router GEMM's layout (expert e at (e / per_col) pitch + e % per_col of its row)
    (``_native.moe_route``; ``gating`` "sigmoid": sigmoid(l) over their sum, at least 2^-14: less than ``scale`` where
    the sum is below that). ``bias`` (sigmoid gating: (E,) the experts' selection biases,
    ``decode.route.centred_bias``'s): the k largest of sigmoid(l) + bias, weighted as without it
    (``decode.route.top_k_bias``); its rows may give each expert's place by ``offsets`` (``router_offsets``) instead of
    per_col and pitch."""
    assert gating in ("softmax", "sigmoid"), gating
    lg = np.ascontiguousarray(logits, np.float32)
    T = lg.shape[0]
    E = E or (lg.shape[1] if offsets is None else len(offsets))
    if bias is not None:
        assert gating == "sigmoid", gating
        ids, w = top_k_bias(lg, k, bias, np.full(E, scale), E=E, per_col=per_col, pitch=pitch, offsets=offsets,
                            clamp=True)
        return ids, w.astype(np.float32)
    assert offsets is None, "offsets: the biased routing's"
    ids, w = np.empty((T, k), np.int32), np.empty((T, k), np.float32)
    _native.moe_route(lg.reshape(-1), T, lg.shape[1], per_col or E, pitch, E, ids, w, gating == "sigmoid")
    if scale != 1.0:
        w *= np.float32(scale)
    return ids, w


@dataclass
class Plan:
    """An MoE layer's chunks for T tokens' routing (``ids`` (T, k)), dealt to the columns of ``cap`` slots each:
    ``experts[c]`` the experts of column c's chunks, ``sizes[c]`` their pairs, ``rows[c]`` (n_c, CHUNK) their tokens
    (padding: the chunk's first), ``pos`` (T, k) the row (c cap CHUNK + k CHUNK + j) of each (token, slot). Every column
    has a chunk (the streams end by its tokens): with fewer chunks than columns (k < COLS, tokens that choose the same
    experts) the others take one row of the first chunk, its output never read."""

    experts: list[np.ndarray]
    sizes: list[np.ndarray]
    rows: list[np.ndarray]
    pos: np.ndarray

    @classmethod
    def of(cls, ids: np.ndarray, *, cap: int, E: int) -> "Plan":
        """(``_native.moe_plan``: E experts)"""
        ids = np.ascontiguousarray(ids, np.int32)
        ex, counts, sizes = np.empty((COLS, cap), np.int32), np.empty(COLS, np.int32), np.empty((COLS, cap), np.int32)
        rows, pos = np.empty((COLS, cap, CHUNK), np.int32), np.empty(ids.shape, np.int64)
        _native.moe_plan(ids, E, CHUNK, ex, counts, sizes, rows, pos)
        idle = counts == 0
        ex[idle, 0], sizes[idle, 0], rows[idle, 0], counts[idle] = ex[0, 0], 1, rows[0, 0, 0], 1
        return cls(*([a[c, :counts[c]] for c in range(COLS)] for a in (ex, sizes, rows)), pos)

    @property
    def counts(self) -> list[int]:
        return [len(e) for e in self.experts]

