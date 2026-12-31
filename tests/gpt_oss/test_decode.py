"""The gpt-oss decode overlay (models/gpt_oss: ``GptOssOverlay``) on the NPU:

- slices of layers with a truncated vocabulary against the numpy reference (``ref.layer``, fp32 weights) in steps of 1
  .. 4 tokens: a sliding-window and a full layer, and three layers over positions past the window, with K cached as hi +
  lo and as single blocks: the logits, the residual after the last layer's attention;
- an MoE layer's routing in steps of 1 .. 4 tokens: the router's logits, the experts and weights the cores choose, their
  control packets, the layer's output;
- the sliding-window caches as rings give the logits of linear ones, bit for bit, past the wrap;
- steps of several slots give each slot the logits of a step of one, bit for bit, also where a step continues from fewer
  slots than the last one ran (rejected drafts);
- several sequences on one device, alternated and in joint steps: every slot the logits of its sequence alone, bit for
  bit.
"""

import itertools

import numpy as np
import pytest

from artlite.decode import route as MR
from artlite.decode.protocol import ITEM_WORDS, M_NITEM, M_NT, META, XB, XPAY, items_at
from artlite.decode.step import Part
from artlite.gguf_model import GGUFFile
from artlite.model_config import GptOssConfig, gpt_oss_gguf
from artlite.operators.design import COLS
from models.gpt_oss.image import EXPERT_PARTS
from models.gpt_oss.overlay import GptOssOverlay
from models.tokenizer import BpeTokenizer

from .. import np_ops
from ..common import essay
from ..decode import route_ref
from ..model_files import require
from ..moe import ref as moe_ref
from ..numerics import rel
from . import ref

VOCAB = 1024
STEPS = (1, 2, 4, 3, 1, 4, 4, 2, 3)  # (step sizes, repeated: every alignment to the records and their pairs)
TOL = 0.015  # (a layer's relative rms error: bfp16 x panels, bf16 sums, the caches' blocks)
# The logits' errors against those of llama.cpp's activations (``ref``'s ``q8``: Q8_0 and Q8_K blocks), both to the fp32
# reference, at the median and the 95th percentile, by the caches' K: a single bfp16 block per 8 dims makes the attention's
# error 3-4 times as large, and swaps experts of near-equal rank (the 4th and 5th)
OF_Q8 = {"hilo": (0.6, 1.2), "single": (2, 5)}
ROUTER = 1e-5  # (a router logit's error over |w| |x|: the hi + lo bfp16 planes)


@pytest.fixture(scope="module")
def model() -> tuple[GGUFFile, GptOssConfig]:
    path = gpt_oss_gguf()
    require(path)
    g = GGUFFile(path)
    return g, GptOssConfig.from_gguf(g)


def _embeddings(g: GGUFFile, n: int) -> np.ndarray:
    """The embeddings of an essay's first n tokens."""
    return ref.embeddings(g, np.asarray(BpeTokenizer(g).encode(essay("apple.txt"))[:n])).astype(np.float32)


def _run(ov: GptOssOverlay, x: np.ndarray, steps: tuple[int, ...]) -> np.ndarray:
    """The logits (fp32) of every position of x, in steps of the given sizes (repeated) from position 0."""
    out = np.zeros((x.shape[0], ov.vocab), np.float32)
    p, i = 0, 0
    while p < x.shape[0]:
        n = min(steps[i % len(steps)], x.shape[0] - p)
        i += 1
        out[p:p + n] = np.asarray(ov.step(x[p:p + n], p), np.float32)
        p += n
    return out


def _reference(g: GGUFFile, cfg: GptOssConfig, layers: list[int], x: np.ndarray, *,
               q8: bool) -> tuple[np.ndarray, np.ndarray]:
    """(the logits, the residual after the last layer's attention) of the slice on x at positions 0 .. (``ref``)."""
    h = x
    for L in layers:
        out = ref.layer(g, L, h, cfg=cfg, positions=np.arange(len(x)), q8=q8)
        h = out["l_out"]
    return ref.head_logits(g, h, cfg=cfg, rows=np.arange(VOCAB), q8=q8)[1], out["ffn_inp"]


def _errors(got: np.ndarray, want: np.ndarray) -> np.ndarray:
    return np.array([rel(a, b) for a, b in zip(got, want, strict=True)])


@pytest.mark.parametrize(("layers", "n", "kv_k"), [([0], 40, "hilo"), ([1], 40, "hilo"), ([1], 40, "single"),
                                                       ([0, 1, 2], 300, "hilo")],
                         ids=["swa", "full", "full-single", "three"])
def test_gpt_oss_overlay_layers(model: tuple[GGUFFile, GptOssConfig], layers: list[int], n: int, kv_k: str) -> None:
    g, cfg = model
    x = _embeddings(g, n)
    want, ffn_in = _reference(g, cfg, layers, x, q8=False)
    ov = GptOssOverlay(g, layers=layers, vocab=VOCAB, max_positions=1024, kv_k=kv_k)
    ov.load()
    got = _run(ov, x, STEPS)
    errs, q8 = _errors(got, want), _errors(_reference(g, cfg, layers, x, q8=True)[0], want)
    ffn = rel(ov.ffn_in(layers[-1], ov.last_s - 1)[:cfg.hidden_size], ffn_in[n - 1])
    pct = {p: (float(np.percentile(errs, p)), float(np.percentile(q8, p))) for p in (50, 95, 100)}
    print(f"ffn_in {ffn:.4f}, logits' errors (and with llama.cpp's activations) at percentiles",
          {p: f"{a:.4f} ({b:.4f})" for p, (a, b) in pct.items()})
    assert ffn < TOL * len(layers), ffn
    assert all(pct[p][0] < f * pct[p][1] for p, f in zip((50, 95), OF_Q8[kv_k], strict=True)), pct


@pytest.mark.parametrize("L", [0, 5])
def test_gpt_oss_routing(model: tuple[GGUFFile, GptOssConfig], L: int) -> None:
    """An MoE layer after a step's attention: the logits in the route object (its quads of experts in id order, without
    their biases, which the object starts with), the items of every column with their weights (the softmax of the top 4's
    biased logits) and control packets as the host's routing of these logits deals them, the layer's output against the
    fp32 reference's from the same input. An essay's tokens, then random inputs (steps of up to 16 experts)."""
    g, cfg = model
    b = f"blk.{L}."
    ov = GptOssOverlay(g, layers=[L], vocab=VOCAB, max_positions=512)
    ov.load()
    E, K, bias = cfg.n_experts, cfg.n_experts_used, ref.router_bias(g, L)
    norm = ref.vector(g, b + "post_attention_norm.weight")
    wn = np.linalg.norm(ref.weight(g, b + "ffn_gate_inp.weight").w, axis=1)
    rng = np.random.default_rng(0)
    x = np.concatenate([_embeddings(g, 40), 300 * rng.standard_normal((40, cfg.hidden_size)).astype(np.float32)])
    p, unions, outs = 0, set(), []
    gu = ov.image.region(L, "exp_gu")
    per = sum(r.n_rt * r.n_kc for part in EXPERT_PARTS for r in (ov.image.region(L, n) for n in part))
    base, cpb = ov.dev.address("W", gu.offset), ov.moe_steps.cpb
    assert ov.moe_steps.chains == 1
    for S in itertools.cycle(STEPS):
        S = min(S, len(x) - p)
        if not S:
            break
        ov.step(x[p:p + S], p, logits=False)
        ov.dev.fetch("ACT")
        act = ov.dev.view("ACT")
        xin = np.stack([ov.ffn_in(L, s)[:cfg.hidden_size] for s in range(S)])
        xn = np_ops.rms_norm(xin, norm, cfg.rms_norm_eps)
        pay = act[ov.xch[L] + 4 * META:][:XPAY].view(np.float32)
        assert np.array_equal(pay[:E], bias)
        lg = pay[E:][:E * S].reshape(S, E)
        err = np.abs(lg - ref.router_logits(g, L, xn)) / (np.linalg.norm(xn, axis=1)[:, None] * wn)
        assert err.max() < ROUTER, (p, err.max())
        ids, w = ref.route(lg + bias, k=K)
        union = sorted({int(e) for e in ids.reshape(-1)})
        unions.add(len(union))
        for c, items in enumerate(route_ref.deal(union, COLS, items=MR.max_items(1))):
            cp = act[ov.cp[L] + c * (cpb + XB):][:cpb + XB].view(np.uint32)
            words = route_ref.packet_words(items, base=base, stride=gu.col_stride, chains=1)
            assert np.array_equal(cp[:len(words)], words), (p, c)
            em = cp[MR.rbuf_meta(1):].view(np.int32)  # (the expert object: its metadata, its items)
            assert (em[M_NITEM], em[M_NT]) == (len(items), per * sum(h1 - h0 + 1 for _, h0, h1 in items)), (p, c)
            for i, (e, h0, h1) in enumerate(items):
                it = em[items_at(1) + ITEM_WORDS * i:][:ITEM_WORDS]
                assert it[0] == e | h0 << 8 | h1 << 9, (p, c, i)
                assert np.abs(it[1:1 + S].view(np.float32) - route_ref.item_weights(ids, w, e)).max() < 1e-5, (p, c, i)
        out = xin + moe_ref.moe_ffn(xn, ids, w, ref.experts(g, L), lambda v, *m: ref.expert(v, *m, q8=False))
        outs += [rel(ov.hidden(-1, slot=s)[:cfg.hidden_size], out[s]) for s in range(S)]
        p += S
    print(f"unions {sorted(unions)}, outputs median {np.median(outs):.4f}, max {np.max(outs):.4f}")
    assert min(unions) == K and max(unions) > 11 and np.max(outs) < TOL, (unions, outs)


def test_gpt_oss_overlay_ring(model: tuple[GGUFFile, GptOssConfig]) -> None:
    """The sliding-window layers' caches as rings of 3 groups (384 positions): the logits of linear ones, past the wrap."""
    g, _ = model
    x = _embeddings(g, 900)
    out = []
    for wrap in (0, 3):
        ov = GptOssOverlay(g, layers=[0, 1], vocab=VOCAB, max_positions=1024, wrap=wrap)
        assert ov.wraps == bool(wrap)
        ov.load()
        out.append(_run(ov, x, STEPS))
    assert np.array_equal(*out)


def test_gpt_oss_overlay_steps(model: tuple[GGUFFile, GptOssConfig]) -> None:
    """Steps of 2 .. 4 slots give the logits of steps of one, bit for bit; so do steps that continue from fewer slots than
    the last one ran (a generation's rejected drafts: the others held other tokens), and steps after a hardware context
    was created (the array has lost the code pages: ``csrc/artlite/turn.h``)."""
    g, cfg = model
    x = _embeddings(g, 80)
    ov = GptOssOverlay(g, layers=[0, 1], vocab=VOCAB, max_positions=512)
    ov.load()
    one = _run(ov, x, (1,))
    ov.reset()
    assert np.array_equal(_run(ov, x, STEPS), one)
    ov.reset()
    rng = np.random.default_rng(0)
    p = 0
    while p < len(x):
        n = min(int(rng.integers(1, 5)), len(x) - p)
        acc = int(rng.integers(1, n + 1))
        xs = x[p:p + n].copy()
        xs[acc:] = ref.embeddings(g, rng.integers(0, cfg.vocab_size, n - acc))
        got = np.asarray(ov.step(xs, p), np.float32)
        assert np.array_equal(got[:acc], one[p:p + acc]), p
        p += acc
    ov.reset()
    contexts = []
    for p in range(8):
        if p % 4 == 2:
            contexts.append(ov.dev.device.create_context(np.frombuffer(ov.op.program.build.pdi(), np.uint8)))
        assert np.array_equal(np.asarray(ov.step(x[p:p + 1], p), np.float32), one[p:p + 1]), p


def test_gpt_oss_overlay_sequences(model: tuple[GGUFFile, GptOssConfig]) -> None:
    """Three sequences on one device (separate texts at separate positions) give, slot by slot, the logits of each
    sequence alone in steps of one, bit for bit: alternated (``select``) and in joint steps, a slot of each (``step``'s
    parts; an MoE layer runs the union of the slots' experts)."""
    g, _ = model
    nseq, n = 3, 40
    xs = _embeddings(g, nseq * n).reshape(nseq, n, -1)
    ov = GptOssOverlay(g, layers=[0, 1], vocab=VOCAB, max_positions=512, sequences=nseq)
    ov.load()
    want = []
    for s in range(nseq):  # (alone, in steps of one, as sequence 0)
        ov.select(0)
        ov.reset()
        want.append(_run(ov, xs[s], (1,)))
    assert not np.array_equal(want[0], want[1]), "the sequences' texts differ"
    for s in range(nseq):
        ov.select(s)
        ov.reset()
    for p in range(0, n // 2, 2):  # (alternated)
        for s in range(nseq):
            ov.select(s)
            assert np.array_equal(np.asarray(ov.step(xs[s][p:p + 2], p), np.float32), want[s][p:p + 2]), (s, p)
    for p in range(n // 2, n):  # (joint)
        got = np.asarray(ov.step(xs[:, p], tuple(Part(s, p, 1) for s in range(nseq))), np.float32)
        assert np.array_equal(got, np.stack([w[p] for w in want])), p
