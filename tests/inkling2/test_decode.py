"""Inkling 2's decode overlay on the NPU, piece by piece (``models/inkling2/overlay.py``): the model's design on
slices of its visits (a visit's attention, its ring, the attention cores, o, the FFN, the prelude, a pass, the loop)
against the reference's (``ref.Model``) from the same fp32 states."""

from pathlib import Path

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16

from artlite.decode.protocol import META, SLOTS, XB
from artlite.gguf_model import GGUFFile
from artlite.model_config import InklingConfig, Visit, inkling_gguf
from models.inkling2.overlay import InklingOverlay, psums
from models.tokenizer import BpeTokenizer

from ..decode.attn_ink_ref import InkAttentionRef
from ..model_files import reencoded, require
from ..numerics import rel
from .ref import Model, VisitCache, rms


@pytest.fixture(scope="module")
def ink() -> tuple[GGUFFile, InklingConfig]:
    path = inkling_gguf()
    require(path)
    g = GGUFFile(path)
    return g, InklingConfig.from_gguf(g)


def _rms(x: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + eps).astype(np.float32)


def _attention_ref(ref: "Model", v: Visit, x: torch.Tensor, rows: int) -> torch.Tensor:
    """The reference's attention output (the gated o before W_o) of visit v for inputs x (T, H) at positions 0 .. T - 1
    (the visit's three inputs alike: one state; ``ref.Model.visit``'s steps), the last ``rows`` positions'."""
    c, b, L = ref.cfg, f"blk.{v.layer}.", v.layer
    T, eps, hd = x.shape[0], c.rms_norm_eps, c.head_dim
    swa = v.kind == "swa"
    norm = (lambda n: ref.vec(b + "attn_norm.weight")) if swa else (lambda n: ref.vec(b + f"attn_{n}_inp_norm.weight"))
    xq, xk, xv = (rms(x, eps) * norm(n) for n in "qkv")
    q, kraw, vraw = ref.mm(xq, b + "attn_q.weight"), ref.mm(xk, b + "attn_k.weight"), ref.mm(xv, b + "attn_v.weight")
    kdyn = None if swa else ref.mm(xk, b + "attn_k_conv_proj.weight")
    vdyn = None if swa else ref.mm(xv, b + "attn_v_conv_proj.weight")
    k, _ = ref.conv(kraw, ref.w(b + "attn_k_conv.weight"), None, kdyn)
    vv, _ = ref.conv(vraw, ref.w(b + "attn_v_conv.weight"), None, vdyn)
    r = ref.mm(xq, b + "attn_rel.weight")
    nh, kvh = c.num_attention_heads, c.num_key_value_heads
    q = ref.clip(q.reshape(T, nh, hd), ref.w(b + "attn_q_clip.weight"), c.qk_clip)
    k = ref.clip(k.reshape(T, kvh, hd), None, c.qk_clip)
    vv = rms(vv.reshape(T, kvh, hd), eps)
    r = ref.clip(r.reshape(T, nh, c.rel_length), ref.w(b + "attn_rel_clip.weight"), c.rel_clip)
    if not swa:
        tau = torch.from_numpy(c.tau(range(T)))[:, None, None]
        q, r = q * tau, r * tau
    o = ref.attention(L, q, k, vv, r, ref.mm(xq, b + "attn_sink_proj.weight"), 0)
    o = o * torch.sigmoid(ref.mm(xq, b + "attn_gate.weight"))
    return o[T - rows:]


@pytest.mark.parametrize(("v", "kv_k"), [(0, "single"), (5, "single"), (5, "hilo")])
def test_attention(ink: tuple[GGUFFile, InklingConfig], v: int, kv_k: str) -> None:
    """A visit's q, k, v phases and its attention (``Attn(ink=True)``) over 80 steps of one token, then two of 4 and
    one of 3 (crossing groups and records): o (gated) of every step against the reference's attention from the same
    inputs (fp32 activations; a sliding-window visit and a full one: tau, the taps' deltas; the caches' K as one block
    per 8 dims and as hi + lo, whose cores hold other loops: ``Attn.room``)."""
    g, cfg = ink
    ov = InklingOverlay(g, visits=[v], max_positions=1024, kv_k=kv_k)
    ov.load()
    ref = Model(g, cfg, q8=False)
    rng = np.random.default_rng(3)
    toks = rng.integers(0, cfg.vocab_size, 91)
    tn = torch.from_numpy(np.asarray(g.tensor("token_embd_norm.weight").dequantize(), np.float32).reshape(-1))
    x = rms(torch.from_numpy(g.rows("token_embd.weight", toks)), cfg.rms_norm_eps) * tn
    vis = cfg.visits[v]
    with torch.no_grad():
        want = _attention_ref(ref, vis, x, 91).numpy()
    errs, gots = [], []
    p = 0
    for S in [1] * 80 + [4, 4, 3]:
        ov.step(np.stack([x[p:p + S].numpy()] * (ov.n0 + 1)), p)  # (a mix of equal states: x / rms(x))
        got = ov.attn_out(v, S)
        errs.append(rel(got, want[p:p + S]))
        gots.append(got)
        p += S
    print(f"visit {v} ({cfg.visits[v].kind}): o's relative RMS error {rel(np.concatenate(gots), want):.2e}")
    assert max(errs) < 2e-2, (np.argmax(errs), max(errs), np.median(errs))


@pytest.mark.parametrize("v", [0, 5])
def test_attention_offsets(ink: tuple[GGUFFile, InklingConfig], v: int) -> None:
    """A visit's attention in steps of 2, 3 and 4 slots at every position across two borders of cache groups (every offset
    within a pair of records of 16 positions and within a group; a step across a border of pairs is one pass over the
    cache, one across a border of groups two): every slot's o is that of a step of one, bit for bit. Each step continues
    one position after the previous one's (its other slots rejected)."""
    g, cfg = ink
    ov = InklingOverlay(g, visits=[v], max_positions=1024)
    ov.load()
    N = 2 * ov.pg + 24
    toks = np.random.default_rng(7).integers(0, cfg.vocab_size, N)
    tn = torch.from_numpy(np.asarray(g.tensor("token_embd_norm.weight").dequantize(), np.float32).reshape(-1))
    x = (rms(torch.from_numpy(g.rows("token_embd.weight", toks)), cfg.rms_norm_eps) * tn).numpy()
    assert [ov.passes(p, 4) for p in (13, 14, 15, ov.pg - 4, ov.pg - 3, ov.pg - 1)] == [1, 1, 1, 1, 2, 2]

    def step(p: int, n: int) -> np.ndarray:
        ov.step(np.stack([x[p:p + n]] * (ov.n0 + 1)), p)
        return np.array(ov.attn_out(v, n), copy=True)

    want = [step(p, 1)[0] for p in range(N)]
    for S in (2, 3, 4):
        ov.reset()
        bad = [(p, s) for p in range(N) for s, got in enumerate(step(p, min(S, N - p)))
               if not np.array_equal(got, want[p + s])]
        assert not bad, f"steps of {S}: (position, slot) {bad[:8]} of {len(bad)} differ"


def test_ring(ink: tuple[GGUFFile, InklingConfig]) -> None:
    """A sliding-window visit's cache as a ring of 18 groups (``CacheKind.wrap``: 1152 positions, the window's 17 groups
    and one) over 2600 positions, past its window and across two turns of the ring: o of every step against the
    reference's attention; a snapshot after the first turn, 6 steps, a restore and the same steps again: bit for bit (the
    ring's window back with the raw rings)."""
    g, cfg = ink
    v = 0
    assert cfg.visits[v].kind == "swa"
    ov = InklingOverlay(g, visits=[v], max_positions=4096, wrap=18)
    ov.load()
    ref = Model(g, cfg, q8=False)
    T = 2600
    toks = np.random.default_rng(5).integers(0, cfg.vocab_size, T)
    tn = torch.from_numpy(np.asarray(g.tensor("token_embd_norm.weight").dequantize(), np.float32).reshape(-1))
    x = rms(torch.from_numpy(g.rows("token_embd.weight", toks)), cfg.rms_norm_eps) * tn
    with torch.no_grad():
        want = _attention_ref(ref, cfg.visits[v], x, T).numpy()
    xs = x.numpy()

    def step(p: int, S: int) -> np.ndarray:
        ov.step(np.stack([xs[p:p + S]] * (ov.n0 + 1)), p)
        return ov.attn_out(v, S)

    errs, p, snap, again = [], 0, None, []
    sizes = [4] * 287 + [3, 1] + [4] * 4 + [2, 2] + [4] * 1000
    for S in sizes:
        if p + S > T:
            break
        if p == 1300:  # (past the first turn: positions 1152 .. on in slots 0 ..)
            snap = ov.snapshot(p)
        got = step(p, S)
        if snap is not None and len(again) < 6:
            again.append((p, S, got.copy()))
        errs.append(rel(got, want[p:p + S]))
        p += S
    assert p > 2 * 18 * ov.pg, p
    print(f"{len(errs)} steps to position {p}: rel max {max(errs):.2e}, median {np.median(errs):.2e}")
    assert max(errs) < 2e-2, (int(np.argmax(errs)), max(errs), np.median(errs))
    ov.restore(snap)
    for q, S, got in again:
        assert np.array_equal(step(q, S), got), q


@pytest.mark.parametrize(("v", "wrap", "T", "kv_k"), [(0, 18, 1400, "single"), (0, 18, 1400, "hilo"),
                                                       (5, 0, 160, "single")])
def test_attn_core(ink: tuple[GGUFFile, InklingConfig], v: int, wrap: int, T: int, kv_k: str) -> None:
    """The attention cores alone against their host model (``decode.attn_ink_ref``) from the q and raw K / V objects the
    q, k, v phases wrote: a sliding-window visit over 1400 positions (past its window; its cache a ring of 18 groups,
    across a turn; its K as one block per 8 dims and as hi + lo) and a full one (tau, the taps' deltas), steps of 1 to
    4: o of every step and KV head within 4e-3 of the host model's (relative RMS; it leaves out what ``attn_ref``
    does)."""
    g, cfg = ink
    ov = InklingOverlay(g, visits=[v], max_positions=2048, wrap=wrap, kv_k=kv_k)
    ov.load()
    P, hd, nq = ov.layer(v), ov.hd, ov.q_heads
    full = cfg.kinds[P] == "full"
    b = f"blk.{P}."
    qc = np.asarray(g.tensor(b + "attn_q_clip.weight").dequantize(), np.float32).reshape(-1, hd)
    rc = np.asarray(g.tensor(b + "attn_rel_clip.weight").dequantize(), np.float32).reshape(-1, cfg.rel_length)
    kt = np.asarray(g.tensor(b + "attn_k_conv.weight").dequantize(), np.float32).reshape(-1, cfg.conv_taps).T
    vt = np.asarray(g.tensor(b + "attn_v_conv.weight").dequantize(), np.float32).reshape(-1, cfg.conv_taps).T
    E = np.asarray(g.tensor(b + "attn_rel_bias.weight").dequantize(), np.float32).reshape(-1, cfg.rel_length).T
    heads = [InkAttentionRef(qc=qc[nq * c:nq * (c + 1)], rc=rc[nq * c:nq * (c + 1)], E=E, eps=cfg.rms_norm_eps,
                             taps=np.concatenate([kt[:, hd * c:hd * (c + 1)], vt[:, hd * c:hd * (c + 1)]]),
                             window=0 if full else cfg.sliding_window, kp=ov.kp) for c in range(ov.kv_heads)]
    toks = np.random.default_rng(7).integers(0, cfg.vocab_size, T)
    tn = np.asarray(g.tensor("token_embd_norm.weight").dequantize(), np.float32).reshape(-1)
    x = _rms(g.rows("token_embd.weight", toks), cfg.rms_norm_eps) * tn
    act = ov.dev.view("ACT")
    got, want = [], []
    p, sizes = 0, [1, 4, 3, 2, 4, 4]
    while p < T:
        S = min(sizes[len(got) % len(sizes)], T - p)
        ov.step(np.stack([x[p:p + S]] * (ov.n0 + 1)), p)
        o = ov.attn_out(v, S).reshape(S, ov.kv_heads, nq, hd)
        tau = cfg.tau(range(p, p + S)) if full else np.ones(S, np.float32)
        for c, ref in enumerate(heads):
            base = ov.att_reg[(v, c)]
            ov.dev.fetch("ACT", base, 2 * SLOTS * XB)
            for a in range(S):
                qo = act[base + a * XB + 4 * META:][:2 * 822].view(bfloat16).astype(np.float32)
                ro = act[base + (SLOTS + a) * XB + 4 * META:][:4 * 292].view(np.float32)
                ref.store(ro[:128], ro[160:288], ro[128:132] if full else None, ro[288:292] if full else None)
                sink = act[base + a * XB + 4 * META + 2 * 816:][:12].view(np.float32)
                want.append(ref.attend(qo[:384].reshape(nq, hd), qo[384:768].reshape(nq, hd),
                                       qo[768:816].reshape(nq, -1), sink, float(tau[a])))
                got.append(o[a, c])
        p += S
    err = rel(np.stack(got), np.stack(want))
    print(f"visit {v} ({'full' if full else 'swa'}, ring {wrap}): o against the host model, relative RMS {err:.2e}")
    assert err < 4e-3, err


@pytest.mark.parametrize("v", [0, 5])
def test_o(ink: tuple[GGUFFile, InklingConfig], v: int) -> None:
    """A visit's o phase with the residual stream's step (F_INK) over steps of 1, then 4, 4, 3 slots: W_o's rows, the
    post conv over the visit's history window, cur (visit 0: a block visit, its output a new state; visit 5: added to cur,
    the states x and 2 x) as the partial sums of the FFN's mix of the states and cur, the history window, against the
    reference (the visit's output after its FFN: ``test_ffn``)."""
    g, cfg = ink
    ov = InklingOverlay(g, visits=[v], max_positions=1024)
    ov.load()
    ref = Model(g, cfg, q8=False)
    rng = np.random.default_rng(5)
    T = 31
    toks = rng.integers(0, cfg.vocab_size, T)
    tn = torch.from_numpy(np.asarray(g.tensor("token_embd_norm.weight").dequantize(), np.float32).reshape(-1))
    x = rms(torch.from_numpy(g.rows("token_embd.weight", toks)), cfg.rms_norm_eps) * tn
    vis, L = cfg.visits[v], cfg.visits[v].layer
    b = f"blk.{L}."
    with torch.no_grad():
        y = ref.mm(_attention_ref(ref, vis, x, T), b + "attn_output.weight")
        out, _ = ref.conv(y, ref.w(b + "attn_post_conv.weight"), None)
    states = np.stack([x.numpy(), 2 * x.numpy()])[:ov.n0 + 1]  # (T, H) each
    cur = out.numpy() if vis.block else states[-1] + out.numpy()
    qf = np.asarray(g.tensor(b + "ffn_res_query.weight").dequantize(), np.float32).reshape(1, -1)
    n1 = ov.n0 + int(vis.block)
    perr = []
    p = 0
    for S in [1] * 20 + [4, 4, 3]:
        ov.step(states[:, p:p + S], p)
        mixed = np.concatenate([states[:n1, p:p + S], cur[None, p:p + S]])  # (states 0 .. n1 - 1, cur)
        want = psums(mixed, qf)
        perr.append(rel(ov.psums(v, "f")[:, :S], want[:, :S]))
        p += S
    assert max(perr) < 2e-2, (np.argmax(perr), max(perr), np.median(perr))
    hist = ov.history(v, 0, 3 + 3)  # (positions p - 3 .. p + 2 of the last step at p = T - 3)
    assert rel(hist, y[T - 6:].numpy()) < 1.5e-2  # (K one block per 8 dims: 1.1e-2, hi + lo 0.75e-2)


@pytest.mark.parametrize(("quant", "v"), [("UD-Q4_K_XL", 0), ("UD-Q4_K_XL", 5), ("UD-Q4_K_M", 44), ("+Q5_1", 0),
                                          ("+Q5_0", 0), ("Q4_0+Q4_0", 0)], ids=str)
def test_ffn(ink: tuple[GGUFFile, InklingConfig], quant: str, v: int, tmp_path: Path) -> None:
    """A whole visit with its FFN (the MoE: the router on the FFN's mix, the routing by sigmoid + bias, the units' situ
    and downs, the combine and its residual step) over steps of 1, then 4, 4, 3 slots: the visit's output (cur) and the
    next visit's attention-mix partial sums against the reference's ``visit`` from the same states (fp32; the NPU's
    activations bf16), but where the routing's 8th and 9th keys tie within 5e-3 (a near-tie may choose the other
    expert). UD-Q4_K_M's visit 44 (layer 20): Q5_K gate / up, 3 windows a tail group. "<gate / up>+<down>": UD-Q4_K_XL
    with the layer's experts encoded again (most published files with Q5_K gate / ups hold Q5_1 downs)."""
    g, cfg = ink
    if "+" in quant:
        types = zip(("gate_up", "down"), quant.split("+"))
        g = reencoded(g.path, {f"blk.{cfg.visits[v].layer}.ffn_{n}_exps.weight": t for n, t in types if t}, tmp_path)
    elif quant != "UD-Q4_K_XL":
        path = inkling_gguf(quant)
        require(path)
        g = GGUFFile(path)
        cfg = InklingConfig.from_gguf(g)
    ov = InklingOverlay(g, visits=[v], max_positions=1024)
    ov.load()
    ref = Model(g, cfg, q8=False)
    ref.record = {"ffn_moe_logits"}
    rng = np.random.default_rng(7)
    T = 31
    toks = rng.integers(0, cfg.vocab_size, T)
    tn = torch.from_numpy(np.asarray(g.tensor("token_embd_norm.weight").dequantize(), np.float32).reshape(-1))
    x = rms(torch.from_numpy(g.rows("token_embd.weight", toks)), cfg.rms_norm_eps) * tn
    vis = cfg.visits[v]
    more = [rms(torch.from_numpy(g.rows("token_embd.weight", rng.integers(0, cfg.vocab_size, T))), cfg.rms_norm_eps) * tn
            for _ in range(max(1, ov.n0))]
    # (distinct states: the mixes' coefficients matter)
    states = np.stack([x.numpy()] + [(3 + i) * m.numpy() for i, m in enumerate(more)])[:ov.n0 + 1]
    blocks = [torch.from_numpy(b) for b in states[:-1]]
    with torch.no_grad():
        want = ref.visit(vis, torch.from_numpy(states[-1]), blocks, VisitCache(), 0).numpy()
    n1 = ov.n0 + int(vis.block)
    La, nq = ov.queries_after(v)
    qn = np.asarray(g.tensor(f"blk.{La}.attn_res_query.weight").dequantize(), np.float32).reshape(nq, -1)
    # (the routing's keys: where the 8th and 9th are within 5e-3, the logits' ~0.3% from the attention's bf16 outputs may
    # pick the other expert)
    bias = np.asarray(g.tensor(f"blk.{vis.layer}.exp_probs_b.bias").dequantize(), np.float32).reshape(-1)
    keys = np.sort(1 / (1 + np.exp(-ref.out["ffn_moe_logits", vis.slot].numpy().astype(np.float64))) + bias, 1)[:, ::-1]
    tie = keys[:, cfg.n_experts_used - 1] - keys[:, cfg.n_experts_used] < 5e-3
    errs, perr = np.zeros(T), np.zeros(T)
    p = 0
    for S in [1] * 20 + [4, 4, 3]:
        ov.step(states[:, p:p + S], p)
        got = ov.state(n1, S)
        errs[p:p + S] = [rel(got[i], want[p + i]) for i in range(S)]
        mixed = np.concatenate([states[:n1, p:p + S], want[None, p:p + S]])
        ps, pw = ov.psums(v + 1, "a"), psums(mixed, qn)
        perr[p:p + S] = [rel(ps[:, i], pw[:, i]) for i in range(S)]
        p += S
    assert errs[~tie].max() < 3e-2 and np.median(errs) < 1e-2, (np.argmax(errs * ~tie), errs[~tie].max(), np.median(errs))
    assert perr[~tie].max() < 4e-2 and np.median(perr) < 2e-2, (perr[~tie].max(), np.median(perr))


def test_prelude(ink: tuple[GGUFFile, InklingConfig]) -> None:
    """The prelude's six visits in one step (the states, the mixes' partial sums, the block state of visit 0 chained on
    the NPU) over steps of 1, then 4, 3 slots: the prelude's output and the next visit's attention-mix partial sums
    against the reference's visits, but where a visit's routing ties (as ``test_ffn``)."""
    g, cfg = ink
    ov = InklingOverlay(g, visits=list(range(6)), max_positions=1024)
    ov.load()
    ref = Model(g, cfg, q8=False)
    ref.record = {"ffn_moe_logits"}
    rng = np.random.default_rng(11)
    T = 15
    toks = rng.integers(0, cfg.vocab_size, T)
    tn = torch.from_numpy(np.asarray(g.tensor("token_embd_norm.weight").dequantize(), np.float32).reshape(-1))
    x = rms(torch.from_numpy(g.rows("token_embd.weight", toks)), cfg.rms_norm_eps) * tn
    cur, blocks = x, []
    tie = np.zeros(T, bool)
    with torch.no_grad():
        for v in range(6):
            vis = cfg.visits[v]
            cur = ref.visit(vis, cur, blocks, VisitCache(), 0)
            bias = np.asarray(g.tensor(f"blk.{vis.layer}.exp_probs_b.bias").dequantize(), np.float32).reshape(-1)
            lg = ref.out["ffn_moe_logits", vis.slot].numpy().astype(np.float64)
            keys = np.sort(1 / (1 + np.exp(-lg)) + bias, 1)[:, ::-1]
            tie |= keys[:, cfg.n_experts_used - 1] - keys[:, cfg.n_experts_used] < 5e-3
    want = cur.numpy()
    qn = np.asarray(g.tensor("blk.6.attn_res_query.weight").dequantize(), np.float32).reshape(1, -1)
    errs, perr, outs = np.zeros(T), np.zeros(T), []
    p = 0
    for S in [1] * 8 + [4, 3]:
        ov.step(x.numpy()[None, p:p + S], p)
        got = ov.state(1, S)
        errs[p:p + S] = [rel(got[i], want[p + i]) for i in range(S)]
        mixed = np.stack([x.numpy()[p:p + S], want[p:p + S]])
        ps, pw = ov.psums(6, "a"), psums(mixed, qn)
        perr[p:p + S] = [rel(ps[:, i], pw[:, i]) for i in range(S)]
        outs.append(got)
        p += S
    print(f"visits 0 .. 5: relative RMS error {rel(np.concatenate(outs)[~tie], want[~tie]):.2e} over {int((~tie).sum())} "
          f"of {T} tokens")
    assert errs[~tie].max() < 3e-2 and np.median(errs) < 1.5e-2, (errs, tie)
    assert perr[~tie].max() < 4e-2, (perr, tie)


def test_pass(ink: tuple[GGUFFile, InklingConfig]) -> None:
    """The prelude and the loop's first pass, visits 0 .. 17 in one step (every phase kind of a visit without messages:
    the block states, the depth mixes' partial sums, the pass's bank copies, sliding-window and full visits) over steps
    of 1, then 4: visit 17's output against the reference's visits (fp32 activations), within the error of the same
    reference with llama.cpp's Q8 activations (``ref.Model(q8=True)``). (Over 18 visits every token has a near-tied
    expert somewhere, ~1e-3 apart: either side's rounding takes the other one, and the error is that of the routing, ~4e-2
    for both; a single visit's error is ~6e-3: ``test_attention``, ``test_loop``.)"""
    g, cfg = ink
    vs = list(range(18))
    assert not any(cfg.visits[v].messages for v in vs)
    ov = InklingOverlay(g, visits=vs, max_positions=1024)
    ov.load()
    T = 24
    toks = np.random.default_rng(17).integers(0, cfg.vocab_size, T)
    tn = torch.from_numpy(np.asarray(g.tensor("token_embd_norm.weight").dequantize(), np.float32).reshape(-1))
    x = rms(torch.from_numpy(g.rows("token_embd.weight", toks)), cfg.rms_norm_eps) * tn
    refs = []
    with torch.no_grad():
        for q8 in (False, True):
            ref, cur, blocks = Model(g, cfg, q8=q8), x, []
            for v in vs:
                cur = ref.visit(cfg.visits[v], cur, blocks, VisitCache(), 0)
            refs.append(cur.numpy())
    want, q8 = refs
    n1 = ov.nst[vs[-1]] + int(cfg.visits[vs[-1]].block)
    got = np.zeros_like(want)
    p = 0
    for S in [1] * 8 + [4] * 4:
        ov.step(x.numpy()[None, p:p + S], p)
        got[p:p + S] = ov.state(n1, S)
        p += S
    err, floor = rel(got, want), rel(q8, want)
    print(f"visits 0 .. 17: relative RMS error {err:.2e} (Q8 activations: {floor:.2e}) over {T} tokens")
    assert err < floor, (err, floor)


@pytest.mark.parametrize("v", [18, 23])
def test_loop(ink: tuple[GGUFFile, InklingConfig], v: int) -> None:
    """A loop visit after the first pass (its streams' controllers: the down's halves over the mix and the bank's
    message, the blends; visit 23 also copies its output into its pass's bank) from distinct states and a bank, over steps
    of 1, then 4, 3 slots: its output against the reference's ``visit`` with the messages, but where the routing ties."""
    g, cfg = ink
    ov = InklingOverlay(g, visits=[v], max_positions=1024)
    ov.load()
    ref = Model(g, cfg, q8=False)
    ref.record = {"ffn_moe_logits"}
    rng = np.random.default_rng(13)
    T = 15
    tn = torch.from_numpy(np.asarray(g.tensor("token_embd_norm.weight").dequantize(), np.float32).reshape(-1))

    def emb(scale: float) -> np.ndarray:
        x = rms(torch.from_numpy(g.rows("token_embd.weight", rng.integers(0, cfg.vocab_size, T))), cfg.rms_norm_eps)
        return (x * tn).numpy() * scale

    states = np.stack([emb(1.0), emb(3.0), emb(2.0), emb(5.0)])[:ov.n0 + 1]
    bank = np.stack([emb(4.0), emb(7.0)])
    vis = cfg.visits[v]
    blocks = [torch.from_numpy(b) for b in states[:-1]]
    with torch.no_grad():
        msgs = ref.mix([torch.from_numpy(bank[0])], torch.from_numpy(bank[1]), ref.msg_queries(vis.layer))
        want = ref.visit(vis, torch.from_numpy(states[-1]), blocks, VisitCache(), 0, msgs).numpy()
    bias = np.asarray(g.tensor(f"blk.{vis.layer}.exp_probs_b.bias").dequantize(), np.float32).reshape(-1)
    keys = np.sort(1 / (1 + np.exp(-ref.out["ffn_moe_logits", vis.slot].numpy().astype(np.float64))) + bias, 1)[:, ::-1]
    tie = keys[:, cfg.n_experts_used - 1] - keys[:, cfg.n_experts_used] < 5e-3
    n1 = ov.n0 + int(vis.block)
    errs, outs = np.zeros(T), []
    p = 0
    for S in [1] * 8 + [4, 3]:
        ov.step(states[:, p:p + S], p, bank[:, p:p + S])
        got = ov.state(n1, S)
        errs[p:p + S] = [rel(got[i], want[p + i]) for i in range(S)]
        outs.append(got)
        p += S
    print(f"visit {v}: relative RMS error {rel(np.concatenate(outs)[~tie], want[~tie]):.2e} over {int((~tie).sum())} "
          f"of {T} tokens")
    assert errs[~tie].max() < 3e-2 and np.median(errs) < 1e-2, (errs, tie)


def test_logits_of(ink: tuple[GGUFFile, InklingConfig]) -> None:
    """The output's mix, its norm and the LM head alone (``logits_of``, a prompt's last token after its chunk) on the
    states that a step leaves (the last visit's slice): the step's top logits, bit for bit where the host computes them
    (the screened head's), after a step of 3 slots (another layout of the state array); the step again after it: the same
    logits."""
    g, cfg = ink
    ov = InklingOverlay(g, visits=[len(cfg.visits) - 1], max_positions=1024)
    ov.load()
    rng = np.random.default_rng(19)
    tn = torch.from_numpy(np.asarray(g.tensor("token_embd_norm.weight").dequantize(), np.float32).reshape(-1))

    def emb(scale: float) -> np.ndarray:
        x = rms(torch.from_numpy(g.rows("token_embd.weight", rng.integers(0, cfg.vocab_size, 3))), cfg.rms_norm_eps)
        return (x * tn).numpy() * scale

    states = np.stack([emb(float(i + 1)) for i in range(ov.n0 + 1)])
    n = ov.n0 + 1 + int(cfg.visits[-1].block)

    def step(S: int) -> tuple[np.ndarray, np.ndarray]:
        row = ov.step(states[:, :S], 0, logits=True)[0]
        vals, ids = row.top(20)
        return np.asarray(ids), np.asarray(vals)

    ids, vals = step(1)
    x = ov.states(n, 1)[:, 0].copy()
    step(3)
    got_v, got_i = ov.logits_of(x).top(20)
    assert np.array_equal(got_i, ids) and np.array_equal(got_v, vals), (got_v - vals, got_i, ids)
    again_i, again_v = step(1)
    assert np.array_equal(again_i, ids) and np.array_equal(again_v, vals)


@pytest.mark.slow
def test_model(ink: tuple[GGUFFile, InklingConfig]) -> None:
    """The whole model's decode, a token per step (the 48 visits, the output's mix and norm, the screened head),
    teacher-forced over a short text: each step's exact top token and the reference's top 5 logits (softcapped) against
    the reference model's."""
    g, cfg = ink
    ids = BpeTokenizer(g).encode("The quick brown fox jumps over the lazy dog. The capital of France is")
    T = len(ids)
    ov = InklingOverlay(g, max_positions=1024)
    ov.load()
    ref = Model(g, cfg, q8=False)
    with torch.no_grad():
        want = ref.forward(ids).numpy()
    tn = np.asarray(g.tensor("token_embd_norm.weight").dequantize(), np.float32).reshape(-1)
    x = _rms(g.rows("token_embd.weight", np.asarray(ids)), cfg.rms_norm_eps) * tn
    cap = cfg.softcap
    agree, diffs = 0, []
    for p in range(T):
        row = ov.step(x[None, p:p + 1], p, logits=True)[0]
        top = np.argsort(-want[p])[:5]
        got = np.tanh(row.at(top) / cap) * cap
        diffs.append(float(np.abs(got - want[p, top]).max()))
        agree += int(row.top(1)[1][0] == top[0])
    assert agree >= T - 1 and np.median(diffs) < 0.5, (agree, T, diffs)
