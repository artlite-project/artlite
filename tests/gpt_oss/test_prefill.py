"""The gpt-oss prefill (models/gpt_oss/prefill.py: ``GptOssPrefill``; its dense GEMMs: prefill/test_gemm.py) on the NPU:

- one layer's chunk stage by stage on the buffers it leaves: the projections with their biases, the cache records, the
  attention with sinks, the hi + lo normed panels, the router, the gathered rows, every expert part's activation and the
  experts' weighted sum, the residual, each against fp64 on the NPU's own inputs of the stage;
- a slice of four layers (both attention kinds, V in Q8_0 and in Q5_0) against the decode path on the same tokens: a prompt
  from position 0 and after decode steps or a first prompt's chunks, past the window of 128, K hi + lo and single, chunks of
  up to 8192: the caches and the last token's logits;
- the slice's output rows against the numpy reference (``ref.layer``, fp32 weights).

The two paths round differently, and a position whose routing has two near-tied experts can take either: the errors per
position are held in their median and 95th percentile."""

import numpy as np
import pytest

from artlite.gguf_model import GGUFFile
from artlite.model_config import GptOssConfig, gpt_oss_gguf
from artlite.moe import gemm as MG
from artlite.operators import bfp16
from artlite.operators.design import COLS
from models.gpt_oss.image import EXPERT_PARTS, KC, VK
from models.gpt_oss.overlay import GptOssOverlay
from models.gpt_oss.prefill import GptOssPrefill
from models.tokenizer import BpeTokenizer

from ..common import check_param_ranges, essays, run_prompt, run_steps, sized, spoil_kv
from ..flint.ref import attention
from ..model_files import require
from ..np_ops import rms_norm
from ..numerics import bf16_round, from_bf16_bits, rel, row_errors
from . import ref

VOCAB = 1024
LAYERS = [1, 2, 3, 4]
SIZES = (128, 256, 512)  # (the tests' library: fewer designs to compile)
BIG = (128, 2048, 8192)  # (chunks of 2048 and 8192: the attention in parts of 2048)
# (a first prompt's tokens through the prefill, then steps (their sizes), then the prompt's tokens, K, sizes)
CASES = [(0, (), 300, "hilo", SIZES), (0, (4,) * 31 + (1, 3), 700, "hilo", SIZES),
         (128, (2,) + (4,) * 31 + (2,), 500, "single", SIZES), (192, (4,) * 16, 8300, "hilo", BIG)]
# (the steps end at a whole cache group: a chunk starts there)
assert all((f + sum(s)) % 128 == 0 for f, s, *_ in CASES)


@pytest.fixture(scope="module")
def model() -> tuple[GGUFFile, GptOssConfig]:
    path = gpt_oss_gguf()
    require(path)
    g = GGUFFile(path)
    return g, GptOssConfig.from_gguf(g)


def _x(g: GGUFFile, n: int) -> np.ndarray:
    """The embeddings of the essays' first n tokens."""
    ids = BpeTokenizer(g).encode(essays()[:16 * n])[:n]
    assert len(ids) == n
    return ref.embeddings(g, np.asarray(ids)).astype(np.float32)


# The errors of a chunk's stages on the NPU's own inputs (relative rms), at most ("o": with the residual's bf16 rounding)
STAGES = {"qkv": 2.3e-2, "K": 5e-5, "V": 7.5e-3, "attention": 1.1e-2, "o": 2e-2, "norm": 2.5e-3, "router": 7e-6, "rows": 8.5e-3,
          "h": 2e-2, "delta": 8.5e-3}


@pytest.mark.parametrize("L", [0, 3], ids=["swa-v8", "full-v5"])
def test_gpt_oss_prefill_stages(model: tuple[GGUFFile, GptOssConfig], L: int) -> None:
    """A chunk of 256 tokens through one layer: ``STAGES``."""
    g, cfg = model
    T, H, E, K, hd = 256, cfg.hidden_size, cfg.n_experts, cfg.n_experts_used, cfg.head_dim
    x = _x(g, T)
    ov = GptOssOverlay(g, layers=[L], vocab=VOCAB, max_positions=1024)
    ov.load()
    pf = sized(GptOssPrefill, (T,))(ov).compile().bind()
    pf.run(x, 0, T)
    dev, moe, b = ov.dev, pf.moe, f"blk.{L}."
    errs, floor = {}, {}  # (floor: what the formats of a stage's operands alone cost)

    def b9(v: np.ndarray) -> np.ndarray:
        return bfp16.values(np.asarray(v, np.float32)).astype(np.float64)

    def buf(name: str, dtype: type = np.uint8) -> np.ndarray:
        dev.fetch(name, 0, dev.view(name).nbytes)
        return dev.view(name).copy().view(dtype)

    def vec(name: str) -> np.ndarray:
        return np.asarray(g.tensor(b + name).dequantize(), np.float64).reshape(-1)

    def bf16(raw: np.ndarray) -> np.ndarray:
        return from_bf16_bits(raw.view(np.uint16)).astype(np.float64)

    # the projections of the normed input
    xb = bf16_round(x).astype(np.float64)
    xn = np.ones((T, VK))
    xn[:, :H] = rms_norm(bf16_round(x), vec("attn_norm.weight").astype(np.float32), cfg.rms_norm_eps)
    xq = b9(xn)[:, :H]
    plan = pf.sz[T].plans[(L, "qkv")]
    G = bf16(buf("G"))[:T * COLS * plan.layout.pitch].reshape(T, COLS, plan.layout.pitch)
    q, k, v = (G[:, :, plan.layout.off[n]:][:, :, :n_h * hd].reshape(T, -1, hd) for n, n_h in (("q", 8), ("k", 1), ("v", 1)))
    for n, got in (("q", q), ("k", k), ("v", v)):
        w = np.asarray(g.tensor(b + f"attn_{n}.weight").dequantize(), np.float64)
        bias = vec(f"attn_{n}.bias")
        errs[f"qkv.{n}"] = rel(got.reshape(T, -1), xq @ w.T + bias)
        floor[f"qkv.{n}"] = rel(xq @ w.T + bias, xn[:, :H] @ w.T + bias)
    # the cache records (K rotated without YaRN's attention factor), the attention
    pos = np.arange(T)
    kr = ref.rope(k.astype(np.float32), cfg=cfg, positions=pos)
    kc, vc = ov.read_kv(L, range(T))
    errs["K"] = rel(kc, kr.transpose(1, 0, 2) / cfg.rope_scale)
    errs["V"] = rel(vc, v.transpose(1, 0, 2))
    A = bfp16.from_panels(buf("A")[:T * COLS * 8 * hd * 9 // 8], T, COLS * 8 * hd)
    qr = ref.rope(q.astype(np.float32), cfg=cfg, positions=pos)

    def attn(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        return attention(q, kr, v, vec("attn_sinks.weight"), window=cfg.sliding_window if cfg.kinds[L] == "swa" else None,
                         q_pos=pos).reshape(T, -1)

    want = attn(qr, v)
    qh = b9(qr)
    errs["attention"], floor["attention"] = rel(A, want), rel(b9(attn(qh + b9(qr - qh), b9(v))), want)
    # the output projection as the residual took it (the output less the experts' sum: to that residual's bf16 rounding),
    # the residual's hi + lo normed panels (ones past the hidden size)
    DL = bf16(buf("DL"))[:T * VK].reshape(T, VK)
    assert not DL[:, H:].any()
    x1 = pf.hidden(0, T)[:, :H].astype(np.float64) - DL[:, :H]
    y = A.astype(np.float64) @ np.asarray(g.tensor(b + "attn_output.weight").dequantize(), np.float64).T
    errs["o"] = rel(x1 - xb, y + vec("attn_output.bias"))
    pan = bfp16.from_panels(buf("PXM")[:T * 2 * VK * 9 // 8], T, 2 * VK).astype(np.float64)
    hi, lo = pan[:, :VK], pan[:, VK:]
    assert (hi[:, H:] == 1).all() and not lo[:, H:].any()
    wn = vec("post_attention_norm.weight")
    xm = rms_norm(x1.astype(np.float32), wn.astype(np.float32), cfg.rms_norm_eps)
    xh = (hi + lo)[:, :H]
    errs["norm"] = rel(xh, xm)
    # the router, the routing's rows of the gathered norm, the experts
    lg = buf("LG", np.float32)[:T * moe.rows()["LG"] // 4].reshape(T, COLS, MG.router_pitch(ov.image.region(L, "moe_in")))
    order = moe.offsets if moe.offsets is not None else np.arange(E)
    logits = lg.reshape(T, -1)[:, order].astype(np.float64)
    errs["router"] = rel(logits, (hi + lo)[:, :H] @ ref.weight(g, b + "ffn_gate_inp.weight").w.astype(np.float64).T)
    plan_of, wts = moe._routed[2:4]
    ids, w = ref.route(logits + ref.router_bias(g, L), k=K)
    assert (np.sort(ids, 1) == np.sort(moe._routing[0][:T], 1)).all()
    assert rel(np.sort(wts, 1), np.sort(w, 1)) < 1e-6
    cap, chunk = moe.cap, moe.chunk
    xp = buf("XP", np.uint16).reshape(COLS, cap, moe.gnorm.slot)
    h_all = buf("H", np.uint16).reshape(len(EXPERT_PARTS), -1)
    ex, F = ref.experts(g, L), cfg.expert_ffn // len(EXPERT_PARTS)
    e_rows, f_rows, e_h, out = [], [], [], np.zeros((T, H))
    pair = np.zeros(T, np.int64)
    for e in np.unique(ids):
        wg, wu, wd, bg, bu, bd = ex(int(e))
        t, _ = np.nonzero(ids == e)
        at = np.array([plan_of.pos[i, list(moe._routing[0][i]).index(e)] for i in t])  # (their places: slot, row)
        rows, hs = np.empty((t.size, H)), np.empty((t.size, cfg.expert_ffn))
        for s in np.unique(at // chunk):
            sel = at // chunk == s
            c, k_ = divmod(int(s), cap)
            rows[sel] = bfp16.from_panels(xp[c, k_], chunk, VK)[at[sel] % chunk][:, :H]
            for p in range(len(EXPERT_PARTS)):
                slot = h_all[p, :COLS * cap * moe.gu[L].c_slot].reshape(COLS, cap, -1)[c, k_]
                got = bfp16.from_panels(slot, chunk, KC)[at[sel] % chunk]
                assert (got[:, F:] == 1).all(), "H's columns past the outputs"
                # (a part's outputs: a half's 480 from 480 p of its 1440 on, two halves)
                hs[np.ix_(np.nonzero(sel)[0], np.concatenate([1440 * half + 480 * p + np.arange(480) for half in (0, 1)]))] \
                    = got[:, :F]
        e_rows.append(rel(rows, xh[t]))
        f_rows.append(rel(b9(xh)[t], xh[t]))
        act = ref.swiglu(rows @ wg.w.T + bg, rows @ wu.w.T + bu).astype(np.float64)
        e_h.append(rel(hs, act))
        out[t] += w[t, np.argmax(ids[t] == e, 1)][:, None] * (hs @ wd.w.astype(np.float64).T + bd)
        pair[t] += 1
    assert (pair == K).all()
    errs["rows"], floor["rows"], errs["h"] = max(e_rows), max(f_rows), max(e_h)
    errs["delta"] = rel(DL[:, :H], out)
    print(f"layer {L}:", {k: f"{v:.2e}" + (f" (floor {floor[k]:.2e})" if k in floor else "") for k, v in errs.items()})
    assert all(v < STAGES[k.split('.')[0]] for k, v in errs.items()), errs
    assert errs["attention"] < 1.2 * floor["attention"] and errs["rows"] < 1.1 * floor["rows"], (errs, floor)


@pytest.mark.parametrize(("first", "steps", "n", "kv_k", "sizes"), CASES,
                         ids=[f"{f}-after{f + sum(s)}-n{n}-{k}-T{max(z)}" for f, s, n, k, z in CASES])
def test_gpt_oss_prefill_layers(model: tuple[GGUFFile, GptOssConfig], first: int, steps: tuple[int, ...], n: int,
                                kv_k: str, sizes: tuple[int, ...]) -> None:
    """The caches the prefill leaves against the decode path's (steps of 4) for the same essay tokens, per position; the
    last token's logits."""
    g, _ = model
    p0 = first + sum(steps)
    x = _x(g, p0 + n)
    ov = GptOssOverlay(g, layers=LAYERS, vocab=VOCAB, max_positions=-(-(p0 + n) // 1024) * 1024 + 1024, kv_k=kv_k)
    ov.load()
    p = 0
    while p < x.shape[0]:
        S = min(4, x.shape[0] - p)
        want_l = np.asarray(ov.step(x[p:p + S], p), np.float32)[-1]
        p += S
    pos = range(x.shape[0])
    want = {L: ov.read_kv(L, pos) for L in LAYERS}
    spoil_kv(ov)
    pf = sized(GptOssPrefill, sizes)(ov).compile().bind()
    check_param_ranges(pf)
    if first:
        run_prompt(ov, pf, x[:first], 0)
    got_l = run_prompt(ov, pf, x, run_steps(ov, x, first, steps))
    worst = {"logits": (rel(got_l, want_l),) * 2}
    for L in LAYERS:
        k, v = ov.read_kv(L, pos)
        for name, a, b in (("K", k, want[L][0]), ("V", v, want[L][1])):
            e = row_errors(a, b)
            worst[f"{name}.{L}"] = (float(np.median(e)), float(np.percentile(e, 95)))
    print({k: tuple(round(x, 4) for x in v) for k, v in worst.items()})
    assert worst.pop("logits")[0] < 0.05, worst
    limit = {"K": (0.02, 0.04), "V": (0.06, 0.18)}  # (median, 95th percentile)
    assert all(e < m for k, es in worst.items() for e, m in zip(es, limit[k[0]], strict=True)), worst


def test_gpt_oss_prefill_ref(model: tuple[GGUFFile, GptOssConfig]) -> None:
    """The slice's output rows (the residual after its last layer) of a prompt from position 0 against the numpy
    reference: per row within 3.5% (median) and 12% (95th percentile: the rows where rounding flips a near-tied expert)."""
    g, cfg = model
    n = 2048
    x = _x(g, n)
    h, pos = x.copy(), np.arange(n)
    for L in LAYERS:
        h = ref.layer(g, L, h, cfg=cfg, positions=pos, q8=False)["l_out"]
    ov = GptOssOverlay(g, layers=LAYERS, vocab=VOCAB, max_positions=10240)
    ov.load()
    pf = sized(GptOssPrefill, BIG)(ov).compile().bind()
    p, rows = 0, []
    for T in pf.plan(0, n, steps=False):
        m = min(T, n - p)
        pf.run(x[p:p + m], p, T)
        rows.append(pf.hidden(0, m)[:, :cfg.hidden_size])
        p += m
    assert p == n
    e = row_errors(np.concatenate(rows), h)
    print(f"rows: median {np.median(e):.4f}, p95 {np.percentile(e, 95):.4f}, max {e.max():.4f}")
    assert np.median(e) < 0.035 and np.percentile(e, 95) < 0.12
