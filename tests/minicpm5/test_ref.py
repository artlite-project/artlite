"""The MiniCPM5 oracles of ``ref.py`` against llama.cpp's own tensors of openbmb's Q4_K_M file (CPU, no NPU): the essay
corpus's first 64 tokens, layers 0 (dense), 1 and 3 (MoE) and the head.

Every block is fed llama.cpp's own input, so what differs is the block: the fp32 ops (norms, RoPE, attention, the output
gate, the router's sigmoid, top 16 and weights) agree to ~1e-6, and the Q4_K / Q6_K matmuls to ~1e-6 with llama.cpp's
Q8_K activations (``ref.mm``), against >= 3e-4 for plain fp32 activations. Chained blocks (two matmuls: the activation
between them rounds differently where a fp32 difference of 1e-7 flips a Q8_K code) agree to ~1e-3.

The routed experts are compared as sets where the margin between the 16th and the 17th p + bias is above ``MARGIN``: the
order of equal values is the sort's choice, and so is the expert that a tie at the 16th place takes.

The dense 1B's and 2B's reference (``llama.cpu``, whose KL gates the NPU in llama/test_npu.py) against llama.cpp's
next-token distributions: its blocks agree with llama.cpp's to ~1e-6 on the same rounded activations, so the KL is that
rounding's.
"""

import numpy as np
import pytest

from artlite.gguf_model import GGUFFile
from artlite.model_config import MiniCPM5Config, minicpm5_gguf

from ..common import essays
from ..goldens.text import Golden, golden
from ..llama.cpu import LlamaCpu
from ..llama_cpp import llama_tokenize
from ..model_files import require
from ..moe import ref as moe_ref
from ..np_ops import f32, rms_norm, silu
from ..numerics import kl_report, rel_max
from . import ref

MODEL = minicpm5_gguf()
TOKENS = 64
DENSE_TOKENS = 256  # (the dense models' runs)
DENSE = 0
MOE = (1, 3)
LAYERS = (DENSE, *MOE)
NAMES = ("attn_norm|Qcur|Kcur|Vcur|Qcur_rope|Kcur_rope|attn_gate_proj|attn_out|attn_gated|attn_o_proj|ffn_inp|ffn_norm|"
         "ffn_up|ffn_gate|ffn_swiglu|ffn_out|ffn_moe_logits|ffn_moe_topk|ffn_moe_weights_scaled|ffn_moe_swiglu|"
         "ffn_moe_out|ffn_shexp|l_out")
HEAD_ROWS = 4  # (the positions whose logits llama.cpp computes: the last ones)
MARGIN = 1e-6


class Run:
    """The essay's golden and the file."""

    def __init__(self) -> None:
        require(MODEL)
        tokens = llama_tokenize(MODEL, essays()[:8 * TOKENS])[:TOKENS]
        assert len(tokens) == TOKENS, "the corpus's first 64 tokens"
        self.tokens = np.asarray(tokens)
        self.T = len(tokens)
        self.pos = np.arange(self.T)
        self.g = GGUFFile(MODEL)
        self.cfg = MiniCPM5Config.from_gguf(self.g)
        self.G: Golden = golden(MODEL, tokens, layers=(*LAYERS, "g"), names=NAMES, logits="none")
        # (the inputs of the layers compared, l_out of the layer before; the last layer's output: the head's input)
        last = self.cfg.num_hidden_layers - 1
        before = tuple(sorted({L - 1 for L in LAYERS if L} - set(LAYERS)))
        self.R: Golden = golden(MODEL, tokens, layers=(*before, last, "g"), names="l_out|result_norm", logits="f32",
                                logits_from=self.T - HEAD_ROWS)

    def __call__(self, name: str, layer: int | None = None) -> np.ndarray:
        return f32(self.G[name] if layer is None else self.G[name, layer])

    def input(self, layer: int) -> np.ndarray:
        """A layer's input (T, H)."""
        if not layer:
            return ref.embeddings(self.g, self.tokens)
        return f32((self.G if layer - 1 in LAYERS else self.R)["l_out", layer - 1])

    def ids(self, layer: int) -> np.ndarray:
        """llama.cpp's routed experts (T, 16)."""
        return np.asarray(self.G["ffn_moe_topk", layer]).astype(int)


@pytest.fixture(scope="module")
def run() -> Run:
    return Run()


@pytest.mark.parametrize("L", LAYERS)
def test_norms(run: Run, L: int) -> None:
    r, b = run, f"blk.{L}."
    for n, x in (("attn_norm", r.input(L)), ("ffn_norm", r("ffn_inp", L))):
        assert rel_max(rms_norm(x, ref.vector(r.g, b + n + ".weight"), r.cfg.rms_norm_eps), r(n, L)) < 1e-6, n


@pytest.mark.parametrize("L", LAYERS)
def test_attention(run: Run, L: int) -> None:
    """The projections (Q8_K activations), NeoX RoPE, the attention, the output gate and the o projection, each from
    llama.cpp's inputs."""
    r, b, cfg = run, f"blk.{L}.", run.cfg
    xn = r("attn_norm", L)
    for n, key in (("q", "Qcur"), ("k", "Kcur"), ("v", "Vcur"), ("gate", "attn_gate_proj")):
        w = ref.weight(r.g, b + f"attn_{n}.weight")
        assert rel_max(ref.mm(xn, w), r(key, L)) < 3e-6, n
        assert rel_max(ref.mm(xn, w, q8=False), r(key, L)) > 3e-4, "llama.cpp rounds its activations"
    q, k, v = (r(n, L).reshape(r.T, -1, cfg.head_dim) for n in ("Qcur", "Kcur", "Vcur"))
    for x, want in ((q, "Qcur_rope"), (k, "Kcur_rope")):
        got = ref.rope(x, cfg=cfg, positions=r.pos)
        assert rel_max(got, r(want, L).reshape(got.shape)) < 3e-6, want
        assert rel_max(x, got) > 0.1, "RoPE turns the heads"
    qr, kr = (r(n, L).reshape(r.T, -1, cfg.head_dim) for n in ("Qcur_rope", "Kcur_rope"))
    gate = r("attn_gate_proj", L)
    gated = ref.gated_attention(q=qr, k=kr, v=v, gate=gate, q_pos=r.pos)
    assert rel_max(gated, r("attn_gated", L).reshape(r.T, -1)) < 3e-6
    assert rel_max(ref.gate_output(r("attn_out", L), gate), r("attn_gated", L).reshape(r.T, -1)) < 1e-6
    assert rel_max(r("attn_out", L).reshape(r.T, -1), r("attn_gated", L).reshape(r.T, -1)) > 0.1, "the gate matters"
    y = ref.mm(r("attn_gated", L).reshape(r.T, -1), ref.weight(r.g, b + "attn_output.weight"))
    assert rel_max(y, r("attn_o_proj", L)) < 3e-6
    assert rel_max(r.input(L) + r("attn_o_proj", L), r("ffn_inp", L)) < 1e-6
    whole = ref.attention_layer(r.g, L, cfg=cfg, xn=xn, positions=r.pos)
    assert rel_max(whole["y"], r("attn_o_proj", L)) < 5e-3


def test_dense_ffn(run: Run) -> None:
    r, L = run, DENSE
    b, fn = f"blk.{L}.", r("ffn_norm", L)
    gate, up, down = (ref.weight(r.g, b + f"ffn_{n}.weight") for n in ("gate", "up", "down"))
    assert rel_max(ref.mm(fn, up), r("ffn_up", L)) < 3e-6
    assert rel_max(ref.mm(fn, gate), r("ffn_gate", L)) < 3e-6
    assert rel_max(silu(r("ffn_gate", L)) * r("ffn_up", L), r("ffn_swiglu", L)) < 1e-6
    assert rel_max(ref.mm(r("ffn_swiglu", L), down), r("ffn_out", L)) < 3e-6
    assert rel_max(ref.dense_ffn(r.g, L, fn), r("ffn_out", L)) < 5e-3
    assert rel_max(r("ffn_inp", L) + r("ffn_out", L), r("l_out", L)) < 1e-6


@pytest.mark.parametrize("L", MOE)
def test_route(run: Run, L: int) -> None:
    """The router's logits and, from llama.cpp's logits, the 16 experts and their weights."""
    r, cfg = run, run.cfg
    want_lg = r("ffn_moe_logits", L)
    assert rel_max(ref.router_logits(r.g, L, r("ffn_norm", L)), want_lg) < 1e-6
    bias = ref.router_bias(r.g, L)
    ids, w = ref.route(want_lg, bias, cfg=cfg)
    want_ids = r.ids(L)
    order, want_order = np.argsort(ids, -1), np.argsort(want_ids, -1)
    clear = ref.rank_margin(want_lg, bias, k=cfg.n_experts_used) > MARGIN
    assert clear.sum() > 0.9 * r.T, clear.sum()
    assert np.array_equal(np.take_along_axis(ids, order, -1)[clear], np.take_along_axis(want_ids, want_order, -1)[clear])
    want_w = r("ffn_moe_weights_scaled", L).reshape(r.T, -1)
    assert rel_max(np.take_along_axis(w, order, -1)[clear], np.take_along_axis(want_w, want_order, -1)[clear]) < 1e-6
    assert np.allclose(w.sum(-1), cfg.expert_scale, rtol=1e-6)
    unbiased = moe_ref.moe_route(want_lg, cfg.n_experts_used, "sigmoid")[0]
    assert not np.array_equal(np.sort(unbiased, -1), np.sort(ids, -1)), "the bias changes the selection"


def test_route_rules(run: Run) -> None:
    """What the essay's rows do not reach: equal p + bias at the 16th place, also of p less than the sum's fp32 step
    apart (the lower id), and a sum of the 16 below the clamp 2^-14."""
    k, E = run.cfg.n_experts_used, run.cfg.n_experts
    bias = np.full(E, 255, np.float32)
    logits = np.full((3, E), -20, np.float32)
    logits[1, 100] = 0
    logits[2, :k + 1] = 0
    logits[2, k] = 1e-5
    ids, w = ref.route(logits, bias, cfg=run.cfg)
    assert np.array_equal(ids, [np.arange(k), [100, *range(k - 1)], np.arange(k)])
    p = 1 / (1 + np.exp(20.0))
    assert np.allclose(w[0], p * 2 ** 14 * run.cfg.expert_scale, rtol=1e-6)
    assert np.allclose(w[1], np.array([0.5] + [p] * (k - 1)) / (0.5 + (k - 1) * p) * run.cfg.expert_scale, rtol=1e-6)
    assert np.allclose(w[2], run.cfg.expert_scale / k, rtol=1e-6)


@pytest.mark.parametrize("L", MOE)
def test_experts(run: Run, L: int) -> None:
    """The routed experts and the shared expert from llama.cpp's input, routing and weights; the down matrices from its
    own SwiGLU activations."""
    r = run
    fn, ids = r("ffn_norm", L), r.ids(L)
    w = r("ffn_moe_weights_scaled", L).reshape(r.T, -1)
    get = ref.experts(r.g, L)
    want = r("ffn_moe_swiglu", L)  # (T, 16, F)
    got, y = np.empty_like(want), np.zeros_like(fn)
    for e in np.unique(ids):
        t, i = np.nonzero(ids == e)
        gate, up, down = get(int(e))
        got[t, i] = silu(ref.mm(fn[t], gate)) * ref.mm(fn[t], up)
        np.add.at(y, t, w[t, i][:, None] * ref.mm(want[t, i], down))
    assert rel_max(got, want) < 3e-6
    assert rel_max(y, r("ffn_moe_out", L)) < 3e-6
    shexp = ref.shared_expert(r.g, L, fn)
    assert rel_max(shexp, r("ffn_shexp", L)) < 5e-3
    assert rel_max(r("ffn_moe_out", L) + r("ffn_shexp", L), r("ffn_out", L)) < 1e-6
    assert rel_max(r("ffn_inp", L) + r("ffn_out", L), r("l_out", L)) < 1e-6


@pytest.mark.parametrize("L", MOE)
def test_moe_block(run: Run, L: int) -> None:
    r, cfg = run, run.cfg
    fn = r("ffn_norm", L)
    got = ref.moe_block(r.g, L, fn, cfg=cfg)
    assert rel_max(got["moe"], r("ffn_moe_out", L)) < 5e-3
    assert rel_max(got["out"], r("ffn_out", L)) < 5e-3
    exact = ref.moe_block(r.g, L, fn, cfg=cfg, q8=False)
    assert rel_max(exact["moe"], r("ffn_moe_out", L)) > 3e-4


@pytest.mark.parametrize("L", LAYERS)
def test_layer(run: Run, L: int) -> None:
    """A whole layer from llama.cpp's input rows."""
    r = run
    out = ref.layer(r.g, L, r.input(L), cfg=r.cfg, positions=r.pos)
    assert rel_max(out["attn_norm"], r("attn_norm", L)) < 1e-6
    assert rel_max(out["l_out"], r("l_out", L)) < 5e-3


def test_head(run: Run) -> None:
    """The final norm and the LM head's last rows from the last layer's output (llama.cpp computes that layer's FFN and
    the head for those rows only)."""
    r = run
    # (tensors of those rows alone have no token axis in the dump: leading axes of 1)
    h = f32(r.R["l_out", r.cfg.num_hidden_layers - 1]).reshape(-1, r.cfg.hidden_size)
    assert len(h) == HEAD_ROWS
    hn, logits = ref.head_logits(r.g, h, cfg=r.cfg)
    assert rel_max(hn, f32(r.R["result_norm"]).reshape(hn.shape)) < 1e-6
    want = f32(r.R.logits)
    assert np.array_equal(logits.argmax(-1), want.argmax(-1))
    assert rel_max(logits, want) < 3e-6
    rows = np.argsort(-want[-1], kind="stable")[:8]
    assert rel_max(ref.head_logits(r.g, h, cfg=r.cfg, rows=rows)[1], logits[:, rows]) < 1e-6


@pytest.mark.parametrize("size", ["1B", "2B"])
def test_dense_model(size: str) -> None:
    path = minicpm5_gguf(size=size)
    require(path)
    tokens = llama_tokenize(path, essays()[:8 * DENSE_TOKENS])[:DENSE_TOKENS]
    kl, agree = kl_report(size, f32(golden(path, tokens, logits="f32").logits),
                          LlamaCpu(GGUFFile(path)).logits(tokens, slice(None)))
    assert kl < 0.01 and agree > 0.9
