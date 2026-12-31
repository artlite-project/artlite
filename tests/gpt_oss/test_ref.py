"""The gpt-oss oracles of ``ref.py`` against llama.cpp's own tensors of unsloth's Q4_K_M file (CPU, no NPU): the essay
corpus's first 192 tokens, more than the sliding window's 128, layers 0 (sliding window, a Q8_0 v), 3 (full, a Q5_0 v)
and the last, and the head.

Every block is fed llama.cpp's own input, so what differs is the block: the fp32 ops (norms, RoPE, attention, the
router, the expert's activation) and a matmul with llama.cpp's Q8_0 / Q8_K activations (``ref.mm``). Chained blocks
(matmuls in a row: the activation between them rounds differently where a fp32 difference of 1e-7 flips a code) agree
to ~1e-3. The routed experts are compared where the margin between the 4th and the 5th biased logit is above
``MARGIN``.
"""

import numpy as np
import pytest

from artlite.gguf_model import GGUFFile
from artlite.model_config import GptOssConfig, gpt_oss_gguf

from ..common import essays
from ..goldens.text import Golden, golden
from ..llama_cpp import llama_tokenize
from ..model_files import require
from ..np_ops import f32, rms_norm
from ..numerics import rel_max
from . import ref

MODEL = gpt_oss_gguf()
TOKENS = 192
LAYERS = (0, 3, 23)
NAMES = ("attn_norm|Qcur|Kcur|Vcur|kqv_out|attn_out|ffn_inp|attn_post_norm|ffn_moe_logits|ffn_moe_logits_biased|"
         "ffn_moe_probs|ffn_moe_topk|ffn_moe_weights_softmax|ffn_moe_up|ffn_moe_up_biased|ffn_moe_gate|"
         "ffn_moe_gate_biased|ffn_moe_swiglu_oai|ffn_moe_down|ffn_moe_down_biased|ffn_moe_out|l_out|result_norm")
MARGIN = 1e-6


class Run:
    """The essay's golden and the file."""

    def __init__(self) -> None:
        require(MODEL)
        tokens = llama_tokenize(MODEL, essays()[:8 * TOKENS])[:TOKENS]
        assert len(tokens) == TOKENS, "the corpus's first 192 tokens"
        self.tokens = np.asarray(tokens)
        self.T = len(tokens)
        self.pos = np.arange(self.T)
        self.g = GGUFFile(MODEL)
        self.cfg = GptOssConfig.from_gguf(self.g)
        # (every row's logits: llama.cpp then runs the last layer on every row)
        self.G: Golden = golden(MODEL, tokens, layers=(*LAYERS, "g"), names=NAMES, logits="f32")
        before = tuple(L - 1 for L in LAYERS if L)  # (the inputs of the layers compared: l_out of the layer before)
        self.R: Golden = golden(MODEL, tokens, layers=before, names="l_out", logits="none")

    def __call__(self, name: str, layer: int | None = None) -> np.ndarray:
        return f32(self.G[name] if layer is None else self.G[name, layer])

    def input(self, layer: int) -> np.ndarray:
        """A layer's input (T, H)."""
        return f32(self.R["l_out", layer - 1]) if layer else ref.embeddings(self.g, self.tokens)

    def heads(self, name: str, layer: int) -> np.ndarray:
        """A tensor of the heads as (T, heads, d)."""
        return self(name, layer).reshape(self.T, -1, self.cfg.head_dim)

    def ids(self, layer: int) -> np.ndarray:
        """llama.cpp's routed experts (T, 4)."""
        return np.asarray(self.G["ffn_moe_topk", layer]).astype(int)

    def biased(self, layer: int) -> np.ndarray:
        """llama.cpp's biased router logits (T, E): the graph renames them where the router's weights are the logits."""
        return self("ffn_moe_probs" if ("ffn_moe_probs", layer) in self.G else "ffn_moe_logits_biased", layer)


@pytest.fixture(scope="module")
def run() -> Run:
    return Run()


@pytest.mark.parametrize("L", LAYERS)
def test_norms(run: Run, L: int) -> None:
    r, b = run, f"blk.{L}."
    for n, x, key in (("attn_norm", r.input(L), "attn_norm"),
                      ("post_attention_norm", r("ffn_inp", L), "attn_post_norm")):
        assert rel_max(rms_norm(x, ref.vector(r.g, b + n + ".weight"), r.cfg.rms_norm_eps), r(key, L)) < 1e-6, n


@pytest.mark.parametrize("L", LAYERS)
def test_attention(run: Run, L: int) -> None:
    """The biased projections, RoPE with YaRN, the attention with its sinks and window, and the o projection, each from
    llama.cpp's inputs. (Each of q and k is dumped four times: the matmul, the bias, the reshape, the rotation.)"""
    r, b, cfg = run, f"blk.{L}.", run.cfg
    xn = r("attn_norm", L)
    for n, key in (("q", "Qcur"), ("k", "Kcur"), ("v", "Vcur")):
        got = ref.projection(r.g, b + f"attn_{n}", xn)
        assert rel_max(got, r(key + ".1", L).reshape(got.shape)) < 3e-6, n
        assert rel_max(ref.projection(r.g, b + f"attn_{n}", xn, q8=False), got) > 3e-4, "llama.cpp rounds"
    q, k, v = (r.heads(n, L) for n in ("Qcur.1", "Kcur.1", "Vcur.1"))
    for x, want in ((q, "Qcur.3"), (k, "Kcur.3")):
        assert rel_max(ref.rope(x, cfg=cfg, positions=r.pos), r.heads(want, L)) < 1e-5, want
    sinks = ref.vector(r.g, b + "attn_sinks.weight")
    window = cfg.sliding_window if cfg.kinds[L] == "swa" else None
    qr, kr = r.heads("Qcur.3", L), r.heads("Kcur.3", L)
    o = r("kqv_out", L).reshape(r.T, -1)
    got = ref.attention(qr, kr, v, sinks, window=window, q_pos=r.pos).reshape(r.T, -1)
    assert rel_max(got, o) < 1e-5
    other = None if window else cfg.sliding_window
    wrong = ref.attention(qr, kr, v, sinks, window=other, q_pos=r.pos).reshape(r.T, -1)
    assert rel_max(wrong, o) > 1e-4, "the window matters on this prompt"
    assert rel_max(ref.projection(r.g, b + "attn_output", o), r("attn_out", L)) < 3e-6
    assert rel_max(r.input(L) + r("attn_out", L), r("ffn_inp", L)) < 1e-6
    whole = ref.attention_layer(r.g, L, cfg=cfg, xn=xn, positions=r.pos)
    assert rel_max(whole["y"], r("attn_out", L)) < 5e-3


@pytest.mark.parametrize("L", LAYERS)
def test_attention_cache(run: Run, L: int) -> None:
    """A prompt in two pieces, the second past the window attending the first's K and V, is the prompt in one (the heads'
    output: the o projection's rounding of it flips codes on the pieces' last bits)."""
    r, cfg, split = run, run.cfg, TOKENS - 20
    xn = r("attn_norm", L)
    whole = ref.attention_layer(r.g, L, cfg=cfg, xn=xn, positions=r.pos)
    a = ref.attention_layer(r.g, L, cfg=cfg, xn=xn[:split], positions=r.pos[:split])
    b = ref.attention_layer(r.g, L, cfg=cfg, xn=xn[split:], positions=r.pos[split:], cache=(a["kr"], a["v"]))
    assert rel_max(np.concatenate([a["o"], b["o"]]), whole["o"]) < 1e-5


@pytest.mark.parametrize("L", LAYERS)
def test_route(run: Run, L: int) -> None:
    """The router's logits and, from llama.cpp's logits, the 4 experts and their weights."""
    r, cfg = run, run.cfg
    want_lg = r("ffn_moe_logits", L)
    assert rel_max(ref.router_logits(r.g, L, r("attn_post_norm", L)), want_lg) < 1e-6
    biased = r.biased(L)
    assert rel_max(want_lg + ref.router_bias(r.g, L), biased) < 1e-6
    ids, w = ref.route(biased, k=cfg.n_experts_used)
    clear = ref.rank_margin(biased, k=cfg.n_experts_used) > MARGIN
    assert clear.sum() > 0.9 * r.T, clear.sum()
    order, want_order = np.argsort(ids, -1), np.argsort(r.ids(L), -1)
    assert np.array_equal(np.take_along_axis(ids, order, -1)[clear],
                          np.take_along_axis(r.ids(L), want_order, -1)[clear])
    want_w = r("ffn_moe_weights_softmax", L).reshape(r.T, -1)
    assert rel_max(np.take_along_axis(w, order, -1)[clear], np.take_along_axis(want_w, want_order, -1)[clear]) < 1e-6


@pytest.mark.parametrize("L", LAYERS)
def test_experts(run: Run, L: int) -> None:
    """The routed experts from llama.cpp's input, routing and weights; the activation and the down matrices from its own
    gates and ups."""
    r = run
    fn, ids = r("attn_post_norm", L), r.ids(L)
    w = r("ffn_moe_weights_softmax", L).reshape(r.T, -1)
    gate, up = r("ffn_moe_gate_biased", L), r("ffn_moe_up_biased", L)  # (T, 4, F)
    act = r("ffn_moe_swiglu_oai", L)
    assert rel_max(ref.swiglu(gate, up), act) < 1e-6
    get = ref.experts(r.g, L)
    y = np.zeros_like(fn)
    for e in np.unique(ids):
        t, i = np.nonzero(ids == e)
        g_w, u_w, d_w, g_b, u_b, d_b = get(int(e))
        assert rel_max(ref.mm(fn[t], g_w) + g_b, gate[t, i]) < 3e-6, "gate"
        assert rel_max(ref.mm(fn[t], u_w) + u_b, up[t, i]) < 3e-6, "up"
        np.add.at(y, t, w[t, i][:, None] * (ref.mm(act[t, i], d_w) + d_b))
    assert rel_max(y, r("ffn_moe_out", L)) < 3e-6
    assert rel_max(r("ffn_inp", L) + r("ffn_moe_out", L), r("l_out", L)) < 1e-6


@pytest.mark.parametrize("L", LAYERS)
def test_layer(run: Run, L: int) -> None:
    """A whole layer from llama.cpp's input rows (to the activations' int8 rounding, which last bits of a chain's sums
    move: each matmul alone is within 3e-6, ``test_experts``)."""
    r = run
    out = ref.layer(r.g, L, r.input(L), cfg=r.cfg, positions=r.pos)
    assert rel_max(out["attn_norm"], r("attn_norm", L)) < 1e-6
    assert rel_max(out["ffn_out"], r("ffn_moe_out", L)) < 3e-2
    assert rel_max(out["l_out"], r("l_out", L)) < 3e-2


def test_head(run: Run) -> None:
    """The final norm and the LM head's last rows from the last layer's output."""
    r, rows = run, 4
    h = r("l_out", r.cfg.num_hidden_layers - 1).reshape(-1, r.cfg.hidden_size)[-rows:]
    hn, logits = ref.head_logits(r.g, h, cfg=r.cfg)
    assert rel_max(hn, r("result_norm").reshape(-1, r.cfg.hidden_size)[-rows:]) < 1e-6
    want = f32(r.G.logits[-rows:])
    assert np.array_equal(logits.argmax(-1), want.argmax(-1))
    assert rel_max(logits, want) < 3e-6
    top = np.argsort(-want[-1], kind="stable")[:8]
    assert rel_max(ref.head_logits(r.g, h, cfg=r.cfg, rows=top)[1], logits[:, top]) < 1e-6
