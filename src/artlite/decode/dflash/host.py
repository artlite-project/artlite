"""The block drafters' host side (``decode.dflash.overlay`` runs the dispatches): DFlash2's selector (a greedy walk over a
block's logits and gates), DSpine's lattice (the walk through its last write redone per predecessor), and the rotary
angles of a block's or a chunk's positions."""

from collections import OrderedDict
from typing import Any

import numpy as np
from ml_dtypes import bfloat16

from artlite import _native
from artlite.gguf_model import GGUFFile, tensor_f32
from artlite.model_config import DFlashConfig


def angles(cfg: DFlashConfig, positions: np.ndarray) -> np.ndarray:
    """[cos | sin] (n, head_dim) fp32 of the angles of ``positions``."""
    th = cfg.rope_theta(positions).astype(np.float64)
    return np.concatenate([np.cos(th), np.sin(th)], 1).astype(np.float32)


class Selector:
    """DFlash2's selector on the host (llama.cpp's ``build_dflash2_selector`` and its greedy walk): the drafts of a block from its logits and
    gates. Of the candidates' scores only the chosen predecessor's row is needed: per position the rows of its top_k candidates in
    ``selector_successor`` and of the predecessor in ``selector_predecessor``, read for all positions at once (the predecessors': the
    anchor's and every candidate's but the last position's)."""

    TABLES = ("selector_successor.weight", "selector_predecessor.weight")
    SIBLING = 2.0  # a sibling's probability against this times its chain's (``walk``)

    def __init__(self, gguf: GGUFFile, cfg: DFlashConfig):
        self.gguf, self.top_k = gguf, cfg.top_k
        self.sibling: list[int] | None = None
        self.chains: list[float] = []  # (``walk``)

    def resident(self) -> None:
        """The tables' pages read ahead (after the drafter's load released the file's): ~200 scattered rows a round."""
        for name in self.TABLES:
            self.gguf.willneed(name)

    def walk(self, logits: np.ndarray, gates: np.ndarray, anchor: int, ids: np.ndarray, n: int, stop: set[int], *,
             sibling: int = 0) -> list[int]:
        """Up to n drafts after the anchor token (logits (block, vocab): rows of the tokens ``ids``), ending with a token of ``stop``.
        ``sibling`` > 0: also ``self.sibling``, a branch of that many tokens from the first position's second candidate on (its
        walk) when that candidate's probability exceeds ``SIBLING`` times the n drafts' (the probabilities: the lattice's softmax
        over a position's candidates), else None: the drafts that a step gives their slots are the last ones, kept with the
        chain's probability, the branch where the first draft is not (prose: a third of first drafts at 32K, of which the
        second candidate is right in a third to a half). ``self.chains``: per draft its chain's probability (its own and the
        drafts' before it)."""
        self.sibling, self.chains = None, []
        if n <= 0:
            return []
        k = self.top_k
        bits = logits.view(np.uint16) if logits.dtype == bfloat16 else logits  # (the head's bf16 logits: the native code's)
        top = [_native.top_logits(bits[i], k, 0.0, rows=ids) for i in range(1, n + 1)]
        c = np.stack([c for _, c in top])
        succ = self.gguf.rows(self.TABLES[0], c.reshape(-1), prefetch=False).reshape(n, k, -1)
        pred = self.gguf.rows(self.TABLES[1], np.concatenate([[anchor], c[:-1].reshape(-1)]), prefetch=False)
        out: list[int] = []
        j = 0  # (the predecessor's row)
        chain, p2, b = 1.0, 0.0, 0
        for i in range(n):
            sc = succ[i] @ (pred[j] * gates[i + 1]) + top[i][0]
            a = int(np.argmax(sc))
            e = np.exp(sc - sc[a])
            chain /= float(e.sum())
            if sibling and i == 0:
                e[a] = 0.0
                b = int(np.argmax(e))
                p2 = e[b] * chain
            out.append(int(c[i, a]))
            self.chains.append(chain)
            if out[-1] in stop:
                break
            j = 1 + i * k + a
        if sibling and len(out) == n and p2 > self.SIBLING * chain:
            self.sibling, j = [int(c[0, b])], 1 + b
            for i in range(1, sibling):
                a = int(np.argmax(succ[i] @ (pred[j] * gates[i + 1]) + top[i][0]))
                self.sibling.append(int(c[i, a]))
                j = 1 + i * k + a
        return out


class Lattice:
    """DSpine's last-write refinement on the host (Tencent's ``RefinementTail``: the transition table's rows a walk visits):
    per block position t of the walk, from its predecessor's token j (the anchor at t = 1, else the walk's draft at t - 1)
    the last code write redone with j's exact code e_j = sqrt(code) codebook[j]: refined = raw_t + rms_t W (sigmoid(q_t +
    G_p e_j + b) A e_j), the logits of t's top_k candidates (the head's: ``table``'s ids) on the output-normed refined row,
    their best the draft. ``parts``: the block's raw (8, hidden) (the last layer's output before its write, bf16 values),
    rms (8,) and q (8, rank) (G_q of the rows' own codes). The codebook's rows (dequantized from the mapped file) and their
    G_p e, A e stay per token (``LRU`` tokens), the candidates' logits from the model's LM rows (``model``'s head: exact,
    its raw tensor)."""

    SIBLING = Selector.SIBLING
    LRU = 4096

    def __init__(self, gguf: GGUFFile, model: GGUFFile, cfg: Any):
        self.gguf, self.model, self.cfg, self.top_k = gguf, model, cfg, cfg.top_k
        L = cfg.layers - 1
        self.Gp, self.A, self.W = (self._matrix(n) for n in ("dspine_pred_gate.weight", "dspine_prev.weight",
                                                              f"blk.{L}.dspine_write.weight"))
        self.b = tensor_f32(gguf, "dspine_gate.bias").reshape(-1)
        self.w = tensor_f32(gguf, "output_norm.weight").reshape(-1)
        self.sqc = np.float32(np.sqrt(cfg.code))
        self.codes: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self.sibling: list[int] | None = None
        self.chains: list[float] = []
        t = model.tensor("output.weight")
        self._head = (t.qtype, np.asarray(t.raw).reshape(t.rows, -1))

    def _matrix(self, name: str) -> tuple[np.ndarray, np.ndarray | None]:
        """A matrix of the file: its BF16 words and all its row ids (``matvec`` in native code, no BLAS: its threads'
        wake-up after an NPU wait costs ms), or fp32 values and None."""
        t = self.gguf.tensor(name)
        if t.qtype == "BF16":
            return np.asarray(t.raw).reshape(t.rows, t.cols), np.arange(t.rows, dtype=np.int32)
        return tensor_f32(self.gguf, name).reshape(t.rows, t.cols), None

    @staticmethod
    def matvec(m: tuple[np.ndarray, np.ndarray | None], x: np.ndarray) -> np.ndarray:
        """A matrix (``_matrix``) times x (fp32)."""
        w, ids = m
        if ids is None:
            return w @ x
        return _native.screen_exact_half(w, True, ids, np.ascontiguousarray(x, np.float32))

    def resident(self) -> None:
        """The codebook's pages read ahead (rows of the predecessors a round)."""
        self.gguf.willneed("dspine_codebook.weight")

    def code(self, j: int) -> tuple[np.ndarray, np.ndarray]:
        """(G_p e_j, A e_j) (rank,) fp32 of token j."""
        if j in self.codes:
            self.codes.move_to_end(j)
            return self.codes[j]
        e = self.gguf.rows("dspine_codebook.weight", [j], prefetch=False)[0].astype(np.float32) * self.sqc
        out = (self.matvec(self.Gp, e), self.matvec(self.A, e))
        self.codes[j] = out
        if len(self.codes) > self.LRU:
            self.codes.popitem(last=False)
        return out

    def logits(self, ids: np.ndarray, g: np.ndarray) -> np.ndarray:
        """The model's exact logits of tokens ``ids`` on the row g (hidden,) fp32."""
        qtype, raw = self._head
        if qtype == "Q6_K":
            return _native.screen_exact(raw, np.asarray(ids, np.int32), np.ascontiguousarray(g, np.float32))
        return self.model.rows("output.weight", np.asarray(ids, np.int64), prefetch=False).astype(np.float32) @ g

    def row(self, parts: tuple[np.ndarray, np.ndarray, np.ndarray], t: int, j: int, cand: np.ndarray) -> np.ndarray:
        """The logits of position t's candidates ``cand`` after the last write redone with predecessor token j."""
        raw, rms, q = parts
        s, v = self.code(j)
        m = v / (np.float32(1) + np.exp(-(q[t] + s + self.b)))
        refined = raw[t] + rms[t] * self.matvec(self.W, m)
        g = refined * (self.w / np.sqrt(np.mean(refined.astype(np.float64) ** 2) + self.cfg.rms_norm_eps)).astype(np.float32)
        return self.logits(cand, g)

    def walk(self, logits: np.ndarray, parts: tuple[np.ndarray, np.ndarray, np.ndarray], anchor: int, ids: np.ndarray, n: int,
             stop: set[int], *, sibling: int = 0) -> list[int]:
        """Up to n drafts after the anchor token (``Selector.walk``'s contract: logits (block, vocab) rows of the tokens
        ``ids``, ``stop``, ``sibling``, ``chains``; the probabilities the softmax over a position's candidates)."""
        self.sibling, self.chains = None, []
        if n <= 0:
            return []
        k = self.top_k
        bits = logits.view(np.uint16) if logits.dtype == bfloat16 else logits
        cand = [_native.top_logits(bits[i], k, 0.0, rows=ids)[1] for i in range(1, n + 1)]
        out: list[int] = []
        j, chain, p2, b2, sc0 = anchor, 1.0, 0.0, 0, None
        for i in range(n):
            sc = self.row(parts, i + 1, j, cand[i])
            a = int(np.argmax(sc))
            e = np.exp(sc - sc[a])
            chain /= float(e.sum())
            if sibling and i == 0:
                sc0 = e.copy()
                e[a] = 0.0
                b2 = int(np.argmax(e))
                p2 = e[b2] * chain
            j = int(cand[i][a])
            out.append(j)
            self.chains.append(chain)
            if j in stop:
                break
        if sibling and len(out) == n and p2 > self.SIBLING * chain and sc0 is not None:
            self.sibling = [int(cand[0][b2])]
            for i in range(1, sibling):
                sc = self.row(parts, i + 1, self.sibling[-1], cand[i])
                self.sibling.append(int(cand[i][int(np.argmax(sc))]))
        return out
