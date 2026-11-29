"""A DSpine block drafter's reference (Tencent's ``sglang_dspine/models/dspine.py`` and ``dspine_mlx``; Ajay9o9's llama.cpp
fork's ``src/models/dspine.cpp``) in float32 numpy."""

import numpy as np

from artlite.gguf_model import GGUFFile
from artlite.model_config import DSpineConfig

from ..moe.ref import swiglu
from ..np_ops import f32, rms_norm, sigmoid
from . import ref
from .ref import rope_partial


class DSpine:
    """A DSpine drafter (float32) of a model file: ``inject`` the model's taps of rows into its caches (the rows' K and V per
    layer), ``block`` at a position over them, ``lattice`` (the last write redone per predecessor candidate) and ``walk``.
    ``head``: the LM rows its head reads (token ids; None: the whole vocabulary); ``plane``: those rows as a screened head's
    plane. Its tensors load at their first use and stay (``mat``, ``vec``, ``rows``: by the GGUF's names)."""

    def __init__(self, path: str, model: str, capacity: int, *, head: np.ndarray | None = None, plane: bool = False):
        self.gguf, self.model = GGUFFile(path), GGUFFile(model)
        self.cfg = cfg = DSpineConfig.from_gguf(self.gguf)
        self._w: dict[str, np.ndarray] = {}
        self.head = None if head is None else np.asarray(head, np.int64)
        self.plane = plane
        shape = (cfg.layers, capacity, cfg.kv_heads, cfg.head_dim)
        self.K, self.V = np.zeros(shape, np.float32), np.zeros(shape, np.float32)

    def mat(self, name: str) -> np.ndarray:
        if name not in self._w:
            t = self.gguf.tensor(name)
            self._w[name] = f32(t.dequantize()).reshape(t.rows, t.cols)
        return self._w[name]

    def vec(self, name: str) -> np.ndarray:
        if name not in self._w:
            self._w[name] = f32(self.gguf.tensor(name).dequantize()).reshape(-1)
        return self._w[name]

    def rows(self, name: str, ids: np.ndarray) -> np.ndarray:
        """Rows ``ids`` of a matrix of the drafter (the codebook)."""
        return f32(self.gguf.rows(name, np.asarray(ids, np.int64)))

    def inject(self, taps: np.ndarray, pos: np.ndarray) -> np.ndarray:
        """The rows at positions pos: taps (T, len(cfg.taps), H) -> their K, V in the caches; returns the fused rows (T, H)."""
        cfg = self.cfg
        T = taps.shape[0]
        g = rms_norm(f32(taps).reshape(T, -1) @ self.mat("fc.weight").T, self.vec("enc.output_norm.weight"), cfg.rms_norm_eps)
        th = cfg.rope_theta(pos)
        for L in range(cfg.layers):
            b = f"blk.{L}."
            k = (g @ self.mat(b + "attn_k.weight").T).reshape(T, cfg.kv_heads, cfg.head_dim)
            self.K[L, pos] = rope_partial(rms_norm(k, self.vec(b + "attn_k_norm.weight"), cfg.rms_norm_eps), th)
            self.V[L, pos] = (g @ self.mat(b + "attn_v.weight").T).reshape(T, cfg.kv_heads, cfg.head_dim)
        return g

    def attention(self, L: int, q: np.ndarray, k: np.ndarray, v: np.ndarray, p: int) -> np.ndarray:
        """Layer L's attention of a block at p: rows q (T, heads, d), the block's K and V (T, KV heads, d) over the cached
        positions before p: causal, a row at r over the positions r - window + 1 .. r."""
        cfg = self.cfg
        T = q.shape[0]
        ws = max(0, p - cfg.window + 1)
        kc, vc = np.concatenate([self.K[L, ws:p], k]), np.concatenate([self.V[L, ws:p], v])
        P = np.arange(ws, p + T)
        r = (p + np.arange(T))[:, None]
        mask = (P[None, :] <= r - cfg.window) | (P[None, :] > r)
        kv = np.arange(cfg.heads) // (cfg.heads // cfg.kv_heads)
        s = np.einsum("thd,phd->thp", q, kc[:, kv]) * np.float32(1 / np.sqrt(cfg.head_dim))
        s = np.where(mask[:, None, :], -np.inf, s)
        s = s - s.max(-1, keepdims=True)
        a = np.exp(s)
        a /= a.sum(-1, keepdims=True)
        return np.einsum("thp,phd->thd", a, vc[:, kv]).astype(np.float32)

    def code_rows(self, ids: np.ndarray) -> np.ndarray:
        """sqrt(code) times the codebook's rows of tokens ``ids``: a known token's code."""
        return self.rows("dspine_codebook.weight", ids) * np.float32(np.sqrt(self.cfg.code))

    def bridge(self, raw: np.ndarray, L: int, anchor: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """The code write after layer L on the block's rows raw (T, H) (row 0 the anchor's): returns the rows after it and
        its parts (``rms`` (T,), ``codes`` (T, code), ``q``, ``s``, ``v`` (T, rank), ``m`` the messages)."""
        cfg = self.cfg
        eps = cfg.rms_norm_eps
        raw = f32(raw)
        rms = np.sqrt(np.mean(raw.astype(np.float64) ** 2, -1)).astype(np.float32)
        proj = (raw / (rms[:, None] + np.float32(eps))) @ self.mat(f"blk.{L}.dspine_read.weight").T
        codes = np.float32(np.sqrt(cfg.code)) * proj / (np.linalg.norm(proj, axis=-1, keepdims=True) + np.float32(eps))
        codes[0] = self.code_rows([anchor])[0]
        q = codes @ self.mat("dspine_gate.weight").T
        s = codes @ self.mat("dspine_pred_gate.weight").T
        v = codes @ self.mat("dspine_prev.weight").T
        m = np.zeros_like(q)
        m[1:] = sigmoid(q[1:] + s[:-1] + self.vec("dspine_gate.bias")) * v[:-1]
        out = raw + rms[:, None] * (m @ self.mat(f"blk.{L}.dspine_write.weight").T)
        return out, {"rms": rms, "codes": codes, "q": q, "s": s, "v": v, "m": m}

    def block(self, emb: np.ndarray, p: int, anchor: int) -> dict[str, np.ndarray]:
        """The block of rows emb (T, H) (the anchor's and the mask token's embeddings) at p, ``anchor`` the anchor's token:
        its tensors (the layers' as name-L: ``attn_norm``, ``Qcur``, ``Kcur``, ``Vcur``, ``ffn_inp``, ``ffn_out``,
        ``raw`` (the layer's output before the write), ``codes``, ``m``, ``l_out``), the last write's ``rms``, ``q``,
        ``result_norm`` (T, H), ``logits`` (T, the head's rows)."""
        cfg = self.cfg
        eps, T = cfg.rms_norm_eps, emb.shape[0]
        x, out = f32(emb), {}
        th = cfg.rope_theta(np.arange(p, p + T))
        for L in range(cfg.layers):
            b = f"blk.{L}."
            xn = out[f"attn_norm-{L}"] = rms_norm(x, self.vec(b + "attn_norm.weight"), eps)
            q = (xn @ self.mat(b + "attn_q.weight").T).reshape(T, cfg.heads, cfg.head_dim)
            k = (xn @ self.mat(b + "attn_k.weight").T).reshape(T, cfg.kv_heads, cfg.head_dim)
            v = (xn @ self.mat(b + "attn_v.weight").T).reshape(T, cfg.kv_heads, cfg.head_dim)
            q = out[f"Qcur-{L}"] = rope_partial(rms_norm(q, self.vec(b + "attn_q_norm.weight"), eps), th)
            k = out[f"Kcur-{L}"] = rope_partial(rms_norm(k, self.vec(b + "attn_k_norm.weight"), eps), th)
            out[f"Vcur-{L}"] = v
            o = self.attention(L, q, k, v, p).reshape(T, -1) @ self.mat(b + "attn_output.weight").T
            x1 = out[f"ffn_inp-{L}"] = x + o
            yn = rms_norm(x1, self.vec(b + "ffn_norm.weight"), eps)
            y = out[f"ffn_out-{L}"] = swiglu(yn, self.mat(b + "ffn_gate.weight"), self.mat(b + "ffn_up.weight"),
                                             self.mat(b + "ffn_down.weight"))
            raw = out[f"raw-{L}"] = x1 + y
            x, parts = self.bridge(raw, L, anchor)
            out[f"codes-{L}"], out[f"m-{L}"], out[f"l_out-{L}"] = parts["codes"], parts["m"], x
            if L == cfg.layers - 1:
                out["rms"], out["q"] = parts["rms"], parts["q"]
        xh = out["result_norm"] = rms_norm(x, self.vec("output_norm.weight"), eps)
        out["logits"] = xh @ self.lm().T
        return out

    def lm(self) -> np.ndarray:
        """The LM rows of ``head`` (fp32)."""
        if "lm" not in self._w:
            t = self.model.tensor("output.weight")
            ids = np.arange(t.rows) if self.head is None else self.head
            self._w["lm"] = f32(ref.plane_rows(self.model, ids) if self.plane else self.model.rows("output.weight", ids))
        return self._w["lm"]

    def lm_rows(self, ids: np.ndarray) -> np.ndarray:
        """The exact LM rows of tokens ``ids`` (the lattice's candidates)."""
        return f32(self.model.rows("output.weight", np.asarray(ids, np.int64)))

    def lattice(self, out: dict[str, np.ndarray], anchor: int) -> tuple[np.ndarray, np.ndarray]:
        """The last-write refinement: per block position its top_k candidates (T, top_k) (token ids; position 0's are
        none, -1) and their scores (T, top_k, top_k) [predecessor][candidate]: the logits of the candidates after the last
        write redone with the predecessor's exact code (the anchor at position 1: the same row for every predecessor)."""
        cfg = self.cfg
        L, logits, k = cfg.layers - 1, out["logits"], cfg.top_k
        T = logits.shape[0]
        idx = np.argsort(-logits, -1, kind="stable")[:, :k]
        cand = idx if self.head is None else self.head[idx]
        cand[0] = -1
        raw, rms, q = out[f"raw-{L}"], out["rms"], out["q"]
        Gp, A, W = self.mat("dspine_pred_gate.weight"), self.mat("dspine_prev.weight"), self.mat(f"blk.{L}.dspine_write.weight")
        w, b = self.vec("output_norm.weight"), self.vec("dspine_gate.bias")
        score = np.zeros((T, k, k), np.float32)
        for t in range(1, T):
            e = self.code_rows(np.full(k, anchor) if t == 1 else cand[t - 1])
            m = sigmoid(q[t] + e @ Gp.T + b) * (e @ A.T)
            refined = raw[t] + rms[t] * (m @ W.T)
            score[t] = rms_norm(refined, w, cfg.rms_norm_eps) @ self.lm_rows(cand[t]).T
        return cand, score

    @staticmethod
    def walk(cand: np.ndarray, score: np.ndarray, n: int | None = None) -> list[int]:
        """The greedy walk of the lattice from the anchor: the block's drafts (positions 1 .., n of them at most)."""
        out, c = [], 0
        for i in range(1, cand.shape[0] if n is None else min(n + 1, cand.shape[0])):
            c = int(np.argmax(score[i, c]))
            out.append(int(cand[i, c]))
        return out

    @staticmethod
    def top1(logits: np.ndarray, head: np.ndarray | None = None) -> list[int]:
        """The drafts without the refinement (the paper's ablation): each position's best logit."""
        i = np.argmax(logits[1:], -1)
        return [int(x) for x in (i if head is None else head[i])]
