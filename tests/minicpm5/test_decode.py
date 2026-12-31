"""The MiniCPM5 decode overlay (models/minicpm5: ``MiniCPM5Overlay``) on the NPU:

- slices of layers with a truncated vocabulary against the numpy reference (``ref.layer``, fp32 weights) in steps of 1
  .. 4 tokens: layer 0 (dense), 1 and 3 (MoE, the experts' downs Q6_K and Q4_K) over 600 positions with K cached as hi
  + lo blocks, and an MoE layer with single K blocks: the logits, the residual after the last layer's attention;
- a layer whose attention scores pass 2^14 (log2 units), over all columns of the chain: the residual after the
  attention;
- an MoE layer whose experts' gates / ups and downs have two formats, one resident and one a code page (random weights):
  the layer's output;
- an MoE layer's routing in steps of 1 .. 4 tokens: the router's logits, the experts and weights the cores choose,
  their control packets, the layer's output;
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
from artlite.model_config import MiniCPM5Config, minicpm5_gguf
from artlite.operators.design import COLS
from models.minicpm5.overlay import MiniCPM5Overlay
from models.tokenizer import BpeTokenizer

from .. import np_ops
from ..common import essay
from ..decode import route_ref
from ..model_files import require
from ..moe import ref as moe_ref
from ..numerics import rel
from ..random_model import random_gguf
from . import ref

VOCAB = 1024
STEPS = (1, 2, 4, 3, 1, 4, 4, 2, 3)  # (step sizes, repeated: every alignment to the records and their pairs)
TOL = 0.015  # (a layer's relative rms error: bfp16 x panels, bf16 sums, the caches' blocks)
# The logits' errors after MoE layers against those of llama.cpp's activations (``ref``'s ``q8``: Q8_K blocks), both to
# the fp32 reference: a small error of a router's input swaps experts of near-equal rank (the 16th and 17th), each of ~1
# / 16 of the weight, so an absolute bound says little (200 positions: medians 0.020 here, 0.070 for llama.cpp's; the
# same experts in both MoE layers in 57% and 26% of them)
OF_Q8 = {50: 0.6, 95: 0.8}  # (by percentile; the tail is the swapped experts, whose size both share)
ROUTER = 5e-6  # (a router logit's error over |w| |x|: the hi + lo bfp16 planes of each are within 2.5e-6 of it)


@pytest.fixture(scope="module")
def minicpm5() -> tuple[GGUFFile, MiniCPM5Config]:
    path = minicpm5_gguf()
    require(path)
    g = GGUFFile(path)
    return g, MiniCPM5Config.from_gguf(g)


def _embeddings(g: GGUFFile, n: int) -> np.ndarray:
    """The embeddings of an essay's first n tokens."""
    return ref.embeddings(g, np.asarray(BpeTokenizer(g).encode(essay("apple.txt"))[:n])).astype(np.float32)


def _run(ov: MiniCPM5Overlay, x: np.ndarray, steps: tuple[int, ...]) -> np.ndarray:
    """The logits (fp32) of every position of x, in steps of the given sizes (repeated) from position 0."""
    out = np.zeros((x.shape[0], ov.vocab), np.float32)
    p, i = 0, 0
    while p < x.shape[0]:
        n = min(steps[i % len(steps)], x.shape[0] - p)
        i += 1
        out[p:p + n] = np.asarray(ov.step(x[p:p + n], p), np.float32)
        p += n
    return out


@pytest.mark.parametrize(("layers", "n", "kv_k"), [([0], 40, "single"), ([1], 40, "hilo"), ([0, 1, 3], 600, "single")],
                         ids=["dense", "moe-hilo", "three"])
def test_minicpm5_overlay_layers(minicpm5: tuple[GGUFFile, MiniCPM5Config], layers: list[int], n: int, kv_k: str) -> None:
    g, cfg = minicpm5
    x = _embeddings(g, n)
    want, ffn_in = _reference(g, cfg, layers, x, q8=False)
    ov = MiniCPM5Overlay(g, layers=layers, vocab=VOCAB, max_positions=1024, kv_k=kv_k)
    ov.load()
    assert ov.SLOTS == 4
    got = _run(ov, x, STEPS)
    errs = _errors(got, want)
    agree = float(np.mean(got.argmax(1) == want.argmax(1)))
    ffn = rel(ov.ffn_in(layers[-1], ov.last_s - 1), ffn_in[n - 1])
    q8 = _errors(_reference(g, cfg, layers, x, q8=True)[0], want)
    print(f"logits median {np.median(errs):.4f}, p95 {np.percentile(errs, 95):.4f}, max {errs.max():.4f} (llama.cpp's "
          f"activations {np.median(q8):.4f}, {np.percentile(q8, 95):.4f}, {q8.max():.4f}), argmax {agree:.3f}, "
          f"ffn_in {ffn:.4f}")
    assert all(np.percentile(errs, p) < f * np.percentile(q8, p) for p, f in OF_Q8.items()), (errs, q8)
    assert ffn < TOL * len(layers) and agree > 0.95, (agree, ffn)


def test_minicpm5_large_scores(minicpm5: tuple[GGUFFile, MiniCPM5Config]) -> None:
    """The last layer after a first token whose residual lies in one dim, as BOS's almost does there (q and k have no
    norms): its key's scores reach 1e5 (log2 units), where the steps of a bf16 are wider than the softmax's range, while
    the other columns of the chain see scores of 1e2 - 1e4. The residual after the attention: closer to the fp32
    reference's than with llama.cpp's activations (such scores enlarge every rounding of q's and k's input)."""
    g, cfg = minicpm5
    L, n = cfg.num_hidden_layers - 1, 200
    x = _embeddings(g, n)
    x[0] = np.where(np.arange(cfg.hidden_size) == 305, -137.0, 0.0)
    xn = np_ops.rms_norm(x, ref.vector(g, f"blk.{L}.attn_norm.weight"), cfg.rms_norm_eps)
    f32, q8 = (ref.attention_layer(g, L, cfg=cfg, xn=xn, positions=np.arange(n), q8=q) for q in (False, True))
    q, k = (f32[key].reshape(n, cfg.num_key_value_heads, -1, cfg.head_dim) for key in ("qr", "kr"))
    top = np.log2(np.e) * np.einsum("nhqd,hd->nhq", q, k[0, :, 0]).max() / np.sqrt(cfg.head_dim)
    ov = MiniCPM5Overlay(g, layers=[L], vocab=VOCAB, max_positions=512)
    ov.load()
    got, p = [], 0
    for S in itertools.cycle(STEPS):
        S = min(S, n - p)
        if not S:
            break
        ov.step(x[p:p + S], p, logits=False)
        got += [ov.ffn_in(L, s).copy() for s in range(S)]
        p += S
    errs, base = _errors(np.array(got), x + f32["y"]), _errors(x + q8["y"], x + f32["y"])
    pct = {p: (float(np.percentile(errs, p)), float(np.percentile(base, p))) for p in (50, 95, 100)}
    print(f"scores to {top:.3g}, ffn_in (and with llama.cpp's activations) at percentiles",
          {p: f"{a:.4f} ({b:.4f})" for p, (a, b) in pct.items()})
    assert top > 2 ** 16 and all(a < b for a, b in pct.values()), (top, pct)


@pytest.mark.parametrize(("types", "resident"), [
    ({r"_(gate|up)_(sh)?exps?\.|attn_[qo]": "Q4_1"}, "Q4_1"),
    ({r"_down_exps\.|_shexp\.|attn_[qo]": "Q8_0", r"attn_v\.": "Q5_K"}, "Q8_0"),
    ({r"_up_exps\.": "Q5_K"}, ""), ({r"_gate_exps\.": "IQ3_S", r"_up_exps\.": "IQ4_XS"}, ""),
    ({r"_up_exps\.|_shexp\.": "Q8_0", r"_gate_exps\.": "Q5_K"}, ""),
    ({r"_(gate|down)_exps\.": "IQ3_XXS", r"_up_exps\.": "IQ2_S", r"_up_shexp\.": "Q6_K"}, ""),
    ({r"_down_(sh)?exps?\.": "Q4_1", r"_(gate|up)_exps\.": "Q5_1"}, ""),
    ({r"_down_(sh)?exps?\.": "Q5_1", r"_(gate|up)_exps\.": "Q4_0"}, "")],
    ids=["gate-up", "down", "Q4_K+Q5_K", "IQ3_S+IQ4_XS", "Q5_K+Q8_0", "IQ3_XXS+IQ2_S-shared", "Q4_1-downs", "Q5_1-downs"])
def test_minicpm5_expert_formats(types: dict[str, str], resident: str) -> None:
    """A layer's FFN with the experts in several formats: one's kernels stay in program memory (``resident``: which, with
    Q4_K's, 16-row tiles, a code page that the slot still holds at its tiles), the others' are code pages; gate and up in
    two formats too (the experts', the shared expert's). Random weights; the attention's and the router's are zeros: x is
    the FFN's input, and the bias picks the experts, the same for every token."""
    path = random_gguf(minicpm5_gguf(), experts=(32, 32), fill=r"^blk\.1\.(ffn_(norm|.*_exps|.*_shexp)|exp_probs_b)\.",
                       types={**types, r"^output\.": "Q8_0", r"^blk\..*(attn_(q|k|v|gate|output)|ffn_(gate|up|down)"
                              r"(_exps|_shexp)?)\.": "Q4_K"})
    g = GGUFFile(path)
    cfg, n = MiniCPM5Config.from_gguf(g), 24
    x = np.random.default_rng(1).standard_normal((n, cfg.hidden_size)).astype(np.float32)
    want = ref.layer(g, 1, x, cfg=cfg, positions=np.arange(n), q8=False)["l_out"]
    ov = MiniCPM5Overlay(g, layers=[1], vocab=VOCAB, max_positions=512)
    ov.load()
    assert not resident or (set(ov.op.rows) - set(ov.op.paged) == {resident} and "Q4_K" in ov.op.paged)
    got = []
    for S in STEPS:
        ov.step(x[len(got):len(got) + S], len(got), logits=False)
        got += [ov.hidden(slot=s).copy() for s in range(S)]
    errs = _errors(np.array(got), want)
    print(f"tiles {ov.image.gate_up_tiles()}, paged {ov.op.paged}: the layer's output: median {np.median(errs):.4f}, "
          f"max {errs.max():.4f}")
    assert errs.max() < TOL, errs


def _reference(g: GGUFFile, cfg: MiniCPM5Config, layers: list[int], x: np.ndarray, *,
               q8: bool) -> tuple[np.ndarray, np.ndarray]:
    """(the logits, the residual after the last layer's attention) of the slice on x at positions 0 .. (``ref``)."""
    h = x
    for L in layers:
        out = ref.layer(g, L, h, cfg=cfg, positions=np.arange(len(x)), q8=q8)
        h = out["l_out"]
    return ref.head_logits(g, h, cfg=cfg, rows=np.arange(VOCAB), q8=q8)[1], out["ffn_inp"]


def _errors(got: np.ndarray, want: np.ndarray) -> np.ndarray:
    return np.array([rel(a, b) for a, b in zip(got, want, strict=True)])


def _routed(router: np.ndarray, n: int, k: int = 16) -> np.ndarray:
    """n (a multiple of 4) normed inputs of a router (E, H), long enough that an attention's output does not turn them:
    the same positive logit for k random experts, its negative for the others; four in a row share no expert."""
    rng = np.random.default_rng(0)
    logits = np.full((n, len(router)), -1, np.float32)
    for i in range(0, n, 4):
        logits[np.repeat(np.arange(i, i + 4), k), rng.permutation(len(router))[:4 * k]] = 1
    return 1000 * logits @ np.linalg.pinv(router).T


@pytest.mark.parametrize("L", [1, 3], ids=["Q6_K", "Q4_K"])
def test_minicpm5_routing(minicpm5: tuple[GGUFFile, MiniCPM5Config], L: int) -> None:
    """An MoE layer (its experts' downs Q6_K, Q4_K) after a step's attention: the logits in the route object (its quads
    of experts in id order), the items of every column with their weights and control packets as the host's routing of
    these logits deals them, the layer's output against the fp32 reference's from the same input. An essay's tokens,
    then inputs that route to 16 random experts each, no two of four in a row to the same (up to 64 in a step)."""
    g, cfg = minicpm5
    b = f"blk.{L}."
    ov = MiniCPM5Overlay(g, layers=[L], vocab=VOCAB, max_positions=512)
    ov.load()
    bias, scale = MR.centred_bias(ref.router_bias(g, L)), np.full(cfg.n_experts, cfg.expert_scale)
    norm = ref.vector(g, b + "ffn_norm.weight")
    router = ref.weight(g, b + "ffn_gate_inp.weight").w
    wn = np.linalg.norm(router, axis=1)
    x, p, unions, outs = np.concatenate([_embeddings(g, 40), _routed(router, 40) / norm]), 0, set(), []
    gu, dn = ov.image.region(L, "exp_gu"), ov.image.region(L, "exp_down")
    base, per, cpb = ov.dev.address("W", gu.offset), gu.n_rt * gu.n_kc + dn.n_rt * dn.n_kc, ov.moe_steps.cpb
    assert ov.moe_steps.chains == 2
    for S in itertools.cycle(STEPS):
        S = min(S, len(x) - p)
        if not S:
            break
        ov.step(x[p:p + S], p, logits=False)
        ov.dev.fetch("ACT")
        act = ov.dev.view("ACT")
        xin = np.stack([ov.ffn_in(L, s) for s in range(S)])
        xn = np_ops.rms_norm(xin, norm, cfg.rms_norm_eps)
        pay = act[ov.xch[L] + 4 * META:][:XPAY].view(np.float32)
        assert np.array_equal(pay[:cfg.n_experts], bias)
        lg = pay[cfg.n_experts:][:cfg.n_experts * S].reshape(-1, S, 32).swapaxes(0, 1).reshape(S, -1)
        err = np.abs(lg - ref.router_logits(g, L, xn, q8=False)) / (np.linalg.norm(xn, axis=1)[:, None] * wn)
        assert err.max() < ROUTER, (p, err.max())
        ids, w = MR.top_k_bias(lg, cfg.n_experts_used, bias, scale)
        union = sorted({int(e) for e in ids.reshape(-1)})
        unions.add(len(union))
        for c, items in enumerate(route_ref.deal(union, COLS, items=MR.max_items(2))):
            cp = act[ov.cp[L] + c * (cpb + XB):][:cpb + XB].view(np.uint32)
            words = route_ref.packet_words(items, base=base, stride=gu.col_stride,
                                           chains=MR.step_chains(cfg.n_experts, cfg.n_experts_used, S))
            assert np.array_equal(cp[:len(words)], words), (p, c)
            em = cp[MR.rbuf_meta(2):].view(np.int32)  # (the expert object: its metadata, its items)
            assert (em[M_NITEM], em[M_NT]) == (len(items), per * sum(h1 - h0 + 1 for _, h0, h1 in items)), (p, c)
            for i, (e, h0, h1) in enumerate(items):
                it = em[items_at(2) + ITEM_WORDS * i:][:ITEM_WORDS]
                assert it[0] == e | h0 << 8 | h1 << 9, (p, c, i)
                assert np.abs(it[1:1 + S].view(np.float32) - route_ref.item_weights(ids, w, e)).max() < 1e-5, (p, c, i)
        moe = moe_ref.moe_ffn(xn, ids, w, ref.experts(g, L), lambda v, *m: ref.ffn(v, *m, q8=False))
        out = xin + moe + ref.shared_expert(g, L, xn, q8=False)
        outs += [rel(ov.hidden(-1, slot=s), out[s]) for s in range(S)]
        p += S
    print(f"unions {sorted(unions)}, outputs median {np.median(outs):.4f}, max {np.max(outs):.4f}")
    assert 16 in unions and max(unions) > 56 and np.max(outs) < TOL, (unions, outs)


def test_minicpm5_overlay_steps(minicpm5: tuple[GGUFFile, MiniCPM5Config]) -> None:
    """Steps of 2 .. 4 slots give the logits of steps of one, bit for bit (a dense and an MoE layer); so do steps that
    continue from fewer slots than the last one ran (a generation's rejected drafts: the others held other tokens), and
    steps after a hardware context was created (the array has lost the code pages: ``csrc/artlite/turn.h``)."""
    g, cfg = minicpm5
    x = _embeddings(g, 80)
    ov = MiniCPM5Overlay(g, layers=[0, 1], vocab=VOCAB, max_positions=512)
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


def test_minicpm5_overlay_sequences(minicpm5: tuple[GGUFFile, MiniCPM5Config]) -> None:
    """Four sequences on one device (separate texts at separate positions) give, slot by slot, the logits of each
    sequence alone in steps of one, bit for bit: alternated (``select``) and in joint steps of 2 .. 4 of the sequences,
    a slot each (``step``'s parts; an MoE layer runs the union of the slots' experts)."""
    g, _ = minicpm5
    nseq, n = 4, 72
    xs = _embeddings(g, nseq * n).reshape(nseq, n, -1)
    ov = MiniCPM5Overlay(g, layers=[0, 1], vocab=VOCAB, max_positions=512, sequences=nseq)
    ov.load()
    want = []
    for s in range(nseq):  # (alone, in steps of one, as sequence 0)
        ov.select(0)
        ov.reset()
        want.append(_run(ov, xs[s], (1,)))
    assert not np.array_equal(want[0][:32], want[1][:32]), "the sequences' texts differ"

    def check(got: np.ndarray, at: list[tuple[int, int]], what: str) -> None:
        bad = [(s, p) for row, (s, p) in zip(np.asarray(got, np.float32), at, strict=True)
               if not np.array_equal(row, want[s][p])]
        assert not bad, f"{what}: (sequence, position) {bad[:8]} differ from the sequence alone"

    def fresh() -> None:
        for s in range(nseq):
            ov.select(s)
            ov.reset()

    fresh()  # alternated: a step of one sequence, then of the next
    pos, i = [0] * nseq, 0
    while min(pos) < n:
        s = i % nseq
        m = min(STEPS[(i // nseq + s) % len(STEPS)], n - pos[s])
        i += 1
        if m:
            ov.select(s)
            check(ov.step(xs[s][pos[s]:pos[s] + m], pos[s]), [(s, pos[s] + k) for k in range(m)], "alternated")
            pos[s] += m

    fresh()  # joint steps: a slot of each
    rng = np.random.default_rng(0)
    pos = [0] * nseq
    while min(pos) < n:
        left = [s for s in range(nseq) if pos[s] < n]
        take = sorted(rng.choice(left, min(int(rng.integers(2, 5)), len(left)), replace=False).tolist())
        got = ov.step(np.concatenate([xs[s][pos[s]:pos[s] + 1] for s in take]), tuple(Part(s, pos[s], 1) for s in take))
        check(got, [(s, pos[s]) for s in take], "joint")
        for s in take:
            pos[s] += 1
