"""``GroupAttnOperator`` and the ``PrepOperator`` that feeds it (artlite/prefill/attn/), K hi + lo and single, on the NPU,
on random operands, against their fp64 models: the attention on a cache the host filled (its Q units and gates as
operands), of the shapes of Llama 3.1 8B, 3.2 3B (a head a pass) and 1B (64 dims a head), of Qwen3 (hi + lo Q, two and
four query heads a KV head), of MiniCPM5 (two KV heads: the MoE model's 4 query heads a column and a gate per value, the
dense ones' 2 heads, objects with padding), of LFM3 (four KV heads, a gate per head) and of Flint (a sink per head), also
of chunks short of a pass's token groups; the prep's Q units, gates and K / V records. Both also in a library as the prefills build them (``t_param``, the attention
``periodic``: sizes of T on one device, a second part directly after the first), bit for bit as the standalone operators;
on the host, which queries the cores of a pass take, that sizes of T share a device and which shapes are refused."""

import numpy as np
import pytest
from ml_dtypes import bfloat16

import artlite
from artlite.decode import kv as KV
from artlite.operators import FusedOperator, bfp16
from artlite.operators.design import COLS, ROWS
from artlite.operators.fused import Library
from artlite.operators.fused.design import without_sequences
from artlite.prefill import attn as PA
from artlite.prefill.attn.groups import SLOT, SLOTS, Turns
from artlite.prefill.chunks import heads_ref
from artlite.prefill.gemm import Layout

from ..decode import kv_ref
from ..numerics import rel, to_panels

SHAPES = {f"{name}{suffix}": PA.Shape(kp=kp, **kw) for name, kw in {
    "8b": {"hd": 128, "qh": 4, "a_bytes": 9216}, "3b": {"hd": 128, "qh": 3, "a_bytes": 9216},
    "1b": {"hd": 64, "qh": 4, "a_bytes": 9216}, "moe": {"hd": 128, "qh": 4, "a_bytes": 9216, "per": 4, "gp": 1},
    "two": {"hd": 128, "qh": 2, "a_bytes": 9280, "per": 4},
    "lfm": {"hd": 128, "qh": 2, "a_bytes": 9216, "per": 2, "gate": True},
    "flint": {"hd": 128, "qh": 4, "a_bytes": 9216, "per": 2, "sink": True}}.items() for suffix, kp in (("", 1), ("-hilo", 2))}
SHAPES |= {f"qwen{qh}": PA.Shape(hd=128, qh=qh, kp=2, qp=2, a_bytes=9216) for qh in (2, 4)}
# (a column's rows: its heads' q, with gates their logits, its part of a KV head's K and V)
LAYOUTS = {"8b": Layout(768, {"q": 0, "k": 512, "v": 640}), "3b": Layout(640, {"q": 0, "k": 384, "v": 512}),
           "1b": Layout(384, {"q": 0, "k": 256, "v": 320}), "moe": Layout(1152, {"q": 0, "g": 512, "k": 1024, "v": 1088}),
           "two": Layout(384, {"q": 0, "k": 256, "v": 320}), "lfm": Layout(448, {"q": 0, "k": 256, "v": 320, "g": 384}),
           "flint": Layout(640, {"q": 0, "k": 512, "v": 576}), "qwen2": Layout(512, {"q": 0, "k": 256, "v": 384}),
           "qwen4": Layout(768, {"q": 0, "k": 512, "v": 640})}
# (kind of scores, T, p0, bound on the output's error; the exact output rounded to bfp16: ~7.1e-3)
CASES = [("rand", 256, 0, 1.3e-2), ("rand", 256, 512, 1.3e-2), ("rand", 128, 7936, 1.35e-2),
         ("rand16", 256, 512, 8.5e-3), ("bos", 256, 512, 8.5e-3), ("neg", 256, 512, 8.5e-3),
         ("ramp", 256, 512, 1.2e-2)]
all_shapes = pytest.mark.parametrize("k", list(SHAPES))


def _heads(k: str) -> int:
    """The query heads of a shape (all KV heads')."""
    return 8 * SHAPES[k].qh


def _layout(k: str) -> Layout:
    return LAYOUTS[k.split("-")[0]]


def _operands(kind: str, T: int, p0: int, *, k: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Q (scaled), gates (T, heads, hd; a gate per head: 1), K, V (p0 + T, KV heads, hd) of a shape. rand16: peaky; bos:
    the first key's scores up to 2^17 (log2 units), a factor per row; neg: every score far below 0; ramp: scores that grow
    with the position (a row's reference raised again and again)."""
    r = np.random.default_rng(0)
    n, s, heads = p0 + T, SHAPES[k], _heads(k)
    HD = s.hd
    k, v = (r.standard_normal((n, s.kvh, HD), np.float32) for _ in range(2))
    q = r.standard_normal((T, heads, HD), np.float32) * s.scale
    g = 1 / (1 + np.exp(-r.standard_normal((T, heads, HD), np.float32) * 2))
    if s.gate:
        g = g[..., :1].astype(bfloat16).astype(np.float32)
    if kind == "rand16":
        q *= 16
    if kind in ("bos", "neg", "ramp"):
        d = r.standard_normal(HD, np.float32)
        d /= np.linalg.norm(d)
    if kind == "bos":
        s = np.exp2(r.uniform(0, 17, (T, heads)).astype(np.float32))
        k[0] = d * 300
        q += (s / 300)[..., None] * d
    if kind == "neg":
        s = -np.exp2(r.uniform(0, 14, (T, heads)).astype(np.float32))
        k += d * 100
        q += (s / 100)[..., None] * d
    if kind == "ramp":
        k -= (k @ d)[..., None] * d
        k += (np.arange(n, dtype=np.float32) / 8)[:, None, None] * d
        s = r.uniform(0, 24, (T, heads)).astype(np.float32)
        q -= (q @ d)[..., None] * d
        q += s[..., None] * d
    return q, g, k, v


def _sinks(k: str) -> np.ndarray | None:
    """A layer's sinks (natural log units: some far below the scores, some above) of a shape that has them."""
    return np.random.default_rng(3).uniform(-4, 6, _heads(k)).astype(np.float32) if SHAPES[k].sink else None


def attention_ref(q: np.ndarray, g: np.ndarray, k: np.ndarray, v: np.ndarray, *, p0: int, sinks: np.ndarray | None = None
                  ) -> np.ndarray:
    """fp64: the causal attention (scores in log2 units) of q (T, heads, hd) at p0 .. on k, v (p0 + T, KV heads, hd), the
    query heads in turn on each KV head, times the gates g (T, heads, hd or 1); ``sinks``: per query head a score (e's
    exponent) with no value."""
    T, heads = q.shape[:2]
    out = np.empty(q.shape)
    masked = np.arange(p0 + T)[None] > np.arange(p0, p0 + T)[:, None]
    for h in range(heads):
        kvh = h // (heads // k.shape[1])
        s = q[:, h].astype(np.float64) @ k[:, kvh].astype(np.float64).T
        s[masked] = -np.inf
        m = s.max(-1, keepdims=True)
        p = np.exp2(s - m)
        sink = 0.0 if sinks is None else np.exp2(np.float64(sinks[h]) / np.log(2) - m)
        out[:, h] = p @ v[:, kvh].astype(np.float64) / (p.sum(-1, keepdims=True) + sink) * g[:, h]
    return out


def prep_ref(G: np.ndarray, cs: np.ndarray, k: str) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """fp64: the qkv rows G (T, 8 columns' of a shape's layout) at the positions of cs (T, hd) [cos | sin] -> Q rotated
    and scaled, the gates (T, heads, hd or 1; None: a layout without), K rotated, V (T, KV heads, hd)."""
    T, lay, sh = len(G), _layout(k), SHAPES[k]
    HD, KVH, qh = sh.hd, sh.kvh, sh.qh
    x = G.astype(np.float64).reshape(T, 8, lay.pitch)
    c, s = cs.astype(np.float64).reshape(T, 1, 2, HD // 2).transpose(2, 0, 1, 3)

    def rope(y: np.ndarray) -> np.ndarray:
        a, b = y[..., :HD // 2], y[..., HD // 2:]
        return np.concatenate([a * c - b * s, a * s + b * c], -1)

    def part(name: str, width: int, heads: int) -> np.ndarray:
        return x[..., lay.off[name]:lay.off[name] + width].reshape(T, heads, HD)

    q = part("q", qh * HD, 8 * qh)
    gw = HD if sh.gp else 1  # (a gate per value of a head, or per head)
    g = 1 / (1 + np.exp(-x[..., lay.off["g"]:lay.off["g"] + qh * gw].reshape(T, 8 * qh, gw))) if "g" in lay.off else None
    return rope(q) * sh.scale, g, rope(part("k", HD // sh.per, KVH)), part("v", HD // sh.per, KVH)


def _planes(k: str, q: np.ndarray) -> list[np.ndarray]:
    """What a shape's Q panels hold, each rounded to bfp16 once: q, hi + lo: also what its rounding leaves."""
    return [q] if SHAPES[k].qp == 1 else [q, q - bfp16.values(q)]


def _qs(k: str, q: np.ndarray, g: np.ndarray, *, tokens: int = 0) -> np.ndarray:
    """Q and the gates (T, heads, hd; a gate per head: 1) -> QS's bytes: per 8 tokens the panels of the heads' Q (a head's
    hi, then its lo), then of their gates (per head: per column [token][head] bf16); to ``tokens`` tokens, noise behind the
    T (the padding of a chunk short of a pass's token groups: never read)."""
    T, s = len(q), SHAPES[k]
    planes = [to_panels(x.reshape(T, -1)).view(np.uint8).reshape(T // 8, _heads(k), -1) for x in _planes(k, q)]
    parts = [np.stack(planes, 2).reshape(T // 8, -1)]
    if s.gp:
        parts.append(to_panels(g.reshape(T, -1)).view(np.uint8).reshape(T // 8, -1))
    if s.gate:
        by_column = g.reshape(T // 8, 8, COLS, s.qh).transpose(0, 2, 1, 3).astype(bfloat16)
        parts.append(np.ascontiguousarray(by_column).view(np.uint8).reshape(T // 8, -1))
    p = np.concatenate(parts, 1)
    pad = np.random.default_rng(1).integers(0, 256, (max(tokens - T, 0) // 8, p.shape[1]), np.uint8)
    return np.concatenate([p, pad]).reshape(-1)


def _from_qs(qs: np.ndarray, T: int, k: str) -> tuple[np.ndarray, np.ndarray | None]:
    """``_qs``'s inverse: Q, the gates (None: a shape without)."""
    s, heads = SHAPES[k], _heads(k)
    x = qs.reshape(T // 8, -1)
    n = heads * s.qunit

    def panels(b: np.ndarray) -> np.ndarray:
        v = bfp16.block_values(np.ascontiguousarray(b).reshape(T // 8, heads, -1, s.nd, 8, 9)).sum(2)  # ([plane][d-block]
        return v.transpose(0, 3, 1, 2, 4).reshape(T, heads, s.hd)                                     # [query][8 dims])

    if s.gate:
        g = np.ascontiguousarray(x[:, n:]).view(bfloat16).astype(np.float32).reshape(T // 8, COLS, 8, s.qh)
        return panels(x[:, :n]), g.transpose(0, 2, 1, 3).reshape(T, heads, 1)
    return panels(x[:, :n]), panels(x[:, n:]) if s.gp else None


def _attn(k: str, T: int, cap: int, **options: object) -> PA.GroupAttnOperator:
    return PA.GroupAttnOperator(T=T, shape=SHAPES[k], kv_bytes=cap // SHAPES[k].pg * SHAPES[k].group, **options)


def _prep(k: str, T: int, cap: int, **options: object) -> PA.PrepOperator:
    return PA.PrepOperator(T=T, shape=SHAPES[k], layout=_layout(k), kv_bytes=cap // SHAPES[k].pg * SHAPES[k].group,
                           cs_positions=cap, plain=True, **options)


def _cache(s: PA.Shape, k: np.ndarray, v: np.ndarray, cap: int) -> np.ndarray:
    """The KV argument's bytes (KV heads, cap / pg groups, kp + 1, a_bytes) holding k, v (whole groups), zeros behind."""
    kv = np.zeros((s.kvh, cap // s.pg, s.objects, s.a_bytes), np.uint8)
    for h in range(s.kvh):
        kv[h, :len(k) // s.pg] = kv_ref.kv_groups(k[:, h], v[:, h], s.a_bytes, s.kp)
    return kv


def _attend(fused: FusedOperator, op: PA.GroupAttnOperator, p0: int, *, qs: np.ndarray, kv: np.ndarray,
            sinks: np.ndarray | None = None) -> np.ndarray:
    """A's bytes of the standalone attention."""
    fused.get_buffer("QS").view(np.uint8)[:qs.size] = qs
    if sinks is not None:
        fused.get_buffer("SK").view(np.uint8)[:2 * op.n_sk] = op.sinks(sinks)
    fused.get_buffer("KV").view(np.uint8)[:kv.size] = kv.reshape(-1)
    fused.sync_inputs()
    fused.set_params(op.params(p0))
    fused()
    fused.sync_outputs()
    return fused.get_buffer("A")[:op.n_a].view(np.uint8).copy()


def _attn_fused(op: PA.GroupAttnOperator) -> FusedOperator:
    sk = ["SK"] if op.shape.sink else []
    return FusedOperator(name="t_group_attn", input_args=["QS", *sk], output_args=["A"],
                         runlist=[(op, "QS", "KV", "A", *sk)]).compile()


@all_shapes
@pytest.mark.parametrize(("kind", "T", "p0", "bound"), CASES, ids=[f"{a}-T{b}-p{c}" for a, b, c, _ in CASES])
def test_attn(kind: str, T: int, p0: int, bound: float, k: str) -> None:
    cap = max(1024, p0 + T)
    op = _attn(k, T, cap)
    fused = _attn_fused(op)
    s, heads = SHAPES[k], _heads(k)
    q, g, K, V = _operands(kind, T, p0, k=k)
    kv = _cache(s, K, V, cap)
    sinks = _sinks(k)
    A = _attend(fused, op, p0, qs=_qs(k, q, g, tokens=op.tokens), kv=kv, sinks=sinks)
    K, V = (np.stack(x, 1) for x in zip(*(KV.kv_from_groups(kv[h, :(p0 + T) // s.pg], s.hd) for h in range(s.kvh))))
    want = attention_ref(sum(map(bfp16.values, _planes(k, q))), bfp16.values(g) if s.gp else g if s.gate else np.ones_like(g), K, V, p0=p0,
                         sinks=sinks)
    used = T * heads * s.hd * 9 // 8
    got = bfp16.from_panels(A[:used], T, heads * s.hd).reshape(T, heads, s.hd)
    err = rel(got, want)
    # (a sink far above a row's scores: the output 0, the operator's up to 1e-7 of a value; the other rows' norms: ~1)
    rows = np.linalg.norm(got - want, axis=-1) / np.maximum(np.linalg.norm(want, axis=-1), 1e-4)
    print(f"{kind} T {T} p0 {p0}: {err:.2e} (the exact output rounded to bfp16 "
          f"{rel(bfp16.values(want.astype(np.float32)), want):.2e}), the worst row {rows.max():.2e}")
    if sinks is not None:  # (the rows whose scores the sink leaves nothing of are the peaky ones: the others' error)
        bound = max(bound, CASES[0][3])
    assert err < bound and rows.max() < 0.06, (err, rows.max())
    assert not bfp16.block_values(A[used:].reshape(-1, 9)).any(), "the padding's rows"


@all_shapes
@pytest.mark.parametrize(("T", "p0"), [(128, 0), (128, 384), (256, 0), (256, 512)])
def test_prep(T: int, p0: int, k: str) -> None:
    cap = 1024
    op = _prep(k, T, cap)
    lay = op.layout
    fused = FusedOperator(name="t_group_prep", input_args=["G", "CS"], output_args=["QS"],
                          runlist=[(op, "G", "CS", "QS", "KV")]).compile()  # (KV: scratch, flushed with the inputs)
    G = (np.random.default_rng(T + p0).standard_normal((T, lay.N), np.float32) * 2).astype(bfloat16)
    s = op.shape
    HD, KVH = s.hd, s.kvh
    cs = PA.cs_table(5e6 ** (-np.arange(0, HD, 2) / HD), cap)
    fused.get_buffer("G")[:] = G.reshape(-1)
    fused.get_buffer("CS").view(np.uint8)[:] = cs.view(np.uint8).reshape(-1)
    kv = fused.get_buffer("KV").view(np.uint8)[:KVH * op.kv_bytes].reshape(KVH, cap // s.pg, s.objects, s.a_bytes)
    kv[:] = 0
    fused.sync_inputs()
    fused.set_params(op.params(p0))
    fused()
    fused.sync_outputs()
    fused.sync_scratch_from_device()
    q, g, k_, v = prep_ref(G.astype(np.float32), cs[p0:p0 + T], k)
    got = _from_qs(np.ascontiguousarray(fused.get_buffer("QS").view(np.uint8)[:2 * op.n_qs]), T, k)
    errs = {"Q": rel(got[0], q)} | ({"gates": rel(got[1], g)} if g is not None else {})
    n = (p0 + T) // s.pg
    for h in range(KVH):
        K, V = KV.kv_from_groups(kv[h, :n], HD)
        errs[f"K{h}"], errs[f"V{h}"] = rel(K[p0:], k_[:, h]), rel(V[p0:], v[:, h])
    print(f"T {T} p0 {p0}: " + ", ".join(f"{a} {b:.2e}" for a, b in errs.items()))
    bounds = {"Q": 1e-4 if op.shape.qp == 2 else 8e-3, "gates": 6.5e-3, "K": 1e-4 if op.shape.kp == 2 else 8e-3, "V": 9e-3}
    assert all(e < bounds[a.rstrip("01234567")] for a, e in errs.items()), errs
    assert not kv[:, :p0 // s.pg].any() and not kv[:, n:].any(), "records outside the chunk's groups"


def _program(lib: Library, runlist: list[tuple], bufs: dict[str, np.ndarray], params: dict[str, int]
             ) -> dict[str, np.ndarray]:
    """A program of ``runlist`` on device copies of ``bufs`` (bytes): the buffers after it."""
    dev = artlite.Device()
    dbuf = {name: artlite.from_numpy(np.ascontiguousarray(b).reshape(-1).view(bfloat16), dev)
            for name, b in bufs.items()}
    raw = {name: t._raw for name, t in dbuf.items()}
    lib.set_params(params)
    lib.run(lib.items(runlist, raw), bufs=list(raw.values()))
    for t in dbuf.values():
        t.sync_from_device()
    return {name: t.numpy().view(np.uint8).copy() for name, t in dbuf.items()}


def _at(name: str, start: int, nbytes: int) -> str:
    return f"{name}[{start}:{start + nbytes}]"


@all_shapes
def test_library_attn(k: str) -> None:
    """A chunk of 128 tokens, then one of 512 in two parts of 256, on one library's designs."""
    cap, p0, t = 1024, 256, "pa_t"
    small = _attn(k, 128, cap, t_param=t, periodic=True)
    parts = [_attn(k, 256, cap, part=j, t_param=t, periodic=True) for j in range(2)]
    lib = Library("t_group_attn_lib", [small, *parts]).compile().load()
    for ops in ([small], parts):
        T = ops[0].T
        alone = _attn(k, T, cap)
        fused = _attn_fused(alone)
        q, g, K, V = _operands("rand16", len(ops) * T, p0, k=k)
        qs = [_qs(k, *(x[j * T:(j + 1) * T] for x in (q, g)), tokens=alone.tokens) for j in range(len(ops))]
        sk = {} if (sinks := _sinks(k)) is None else {"SK": alone.sinks(sinks)}
        kv, nq, na = _cache(SHAPES[k], K, V, cap), 2 * alone.n_qs, 2 * alone.n_a
        out = _program(lib, [(op, _at("QS", j * nq, nq), "KV", _at("A", j * na, na), *sk) for j, op in enumerate(ops)],
                       {"QS": np.concatenate(qs), "KV": kv, "A": np.zeros(len(ops) * na, np.uint8), **sk},
                       {key: x for j, op in enumerate(ops)
                        for key, x in (op.params(p0 + j * T) | op.item_params()).items()})
        for j in range(len(ops)):
            want = _attend(fused, alone, p0 + j * T, qs=qs[j], kv=kv, sinks=sinks)
            assert np.array_equal(out["A"][j * na:(j + 1) * na], want), (T, j)


@pytest.mark.parametrize("k", ["8b", "1b", "qwen2", "moe", "two", "lfm"])
def test_library_prep(k: str) -> None:
    """Two blocks of 128 tokens in one program, then one of 256, on one library's design."""
    cap, p0, HD, KVH = 1024, 256, SHAPES[k].hd, SHAPES[k].kvh
    ops = {T: _prep(k, T, cap, t_param="pp_t") for T in (128, 256)}
    lay = ops[128].layout
    lib = Library("t_group_prep_lib", list(ops.values())).compile().load()
    cs = PA.cs_table(5e6 ** (-np.arange(0, HD, 2) / HD), cap).view(np.uint8)
    rb_g, rb_cs, pitch = 2 * lay.N, 4 * HD, ops[128].kv_bytes  # (bytes per token; per KV head)
    for T, blocks in ((128, 2), (256, 1)):
        op = ops[T]
        rb_qs = 2 * op.n_qs // T
        G = (np.random.default_rng(T).standard_normal((blocks * T, lay.N), np.float32) * 2).astype(bfloat16)
        bufs = {"G": G.view(np.uint8), "CS": cs, "QS": np.zeros(blocks * T * rb_qs, np.uint8),
                "KV": np.zeros(KVH * pitch, np.uint8)}
        out = _program(lib, [(op, _at("G", b * T * rb_g, T * rb_g), f"CS[{b * T * rb_cs}:{cs.size}]",
                              _at("QS", b * T * rb_qs, T * rb_qs),
                              heads_ref("KV", b * T // op.shape.pg * op.shape.group, heads=KVH, pitch=pitch))
                             for b in range(blocks)], bufs, op.params(p0) | op.item_params())
        alone = _prep(k, T, cap)
        fused = FusedOperator(name="t_group_prep", input_args=["G", "CS"], output_args=["QS"],
                              runlist=[(alone, "G", "CS", "QS", "KV")]).compile()
        fused.get_buffer("CS").view(np.uint8)[:] = cs.reshape(-1)
        kv = fused.get_buffer("KV").view(np.uint8)[:KVH * pitch]
        kv[:] = 0
        for b in range(blocks):  # (into one cache: a block's records behind the previous block's)
            fused.get_buffer("G")[:] = G[b * T:(b + 1) * T].reshape(-1)
            fused.sync_inputs()
            fused.set_params(alone.params(p0 + b * T))
            fused()
            fused.sync_outputs()
            fused.sync_scratch_from_device()
            want = fused.get_buffer("QS").view(np.uint8)[:T * rb_qs]
            assert np.array_equal(out["QS"][b * T * rb_qs:(b + 1) * T * rb_qs], want), (T, b)
        assert np.array_equal(out["KV"], kv), T


@all_shapes
def test_shared_devices(k: str) -> None:
    """With ``t_param``, the sizes of T share one device (the designs differ in their runtime sequences alone)."""
    for ops in ([_attn(k, T, 4096, t_param="pa_t", periodic=True) for T in (128, 256, 2048)],
                [_attn(k, T, 4096, part=1, t_param="pa_t", periodic=True) for T in (256, 2048)],
                [_prep(k, T, 4096, t_param="pp_t") for T in (128, 256, 1024)]):
        assert len({without_sequences(op.design_text()) for op in ops}) == 1, ops[0]._ctor


@pytest.mark.parametrize(("per", "n_h"), [(1, 2), (1, 3), (1, 4), (2, 4), (2, 8), (2, 12), (4, 8), (4, 16), (4, 24)])
def test_turns(per: int, n_h: int) -> None:
    """Over a block's turns the cores take every query head's token groups once, a slot's heads those of its KV head."""
    t = Turns(per, n_h)
    seen = []
    for u in range(t.turns):
        for k in range(SLOTS):
            h, first, group = t.turn(k, u)
            for c in range(SLOT // ROWS):  # (a column's cores)
                head, g, along = t.column(c)
                cores = [(first + head + r, group + g) if along else (first + head, group + g + r) for r in range(ROWS)]
                own = [t.core(ROWS * c + r) for r in range(ROWS)]
                assert cores == [(first + head, group + g) for head, g in own]
                assert all(a // n_h == h for a, _ in cores)
                seen += cores
    assert sorted(seen) == [(a, g) for a in range(COLS // per * n_h) for g in range(t.groups)]


def test_refused_shapes() -> None:
    for k, T in (("moe", 96), ("1b", 64), ("moe", 4160)):  # (not whole cache groups; more than 64 blocks)
        with pytest.raises(AssertionError):
            _attn(k, T, 8192)
    llama = {"hd": 128, "qh": 4, "kp": 1, "a_bytes": 9216}
    for change in ({"qp": 2}, {"qp": 2, "kp": 2, "gp": 1}, {"pp": 2}, {"sink": True}, {"qh": 2, "gate": True},
                   {"hd": 64, "per": 2}, {"hd": 64, "per": 2, "qh": 2, "gate": True}, {"a_bytes": 13824}):
        with pytest.raises(AssertionError):
            PA.GroupAttnOperator(T=128, shape=PA.Shape(**llama | change), kv_bytes=1 << 21)
    with pytest.raises(AssertionError):
        _attn("moe", 64, 4096).params(32)  # (not a group's start)
    with pytest.raises(AssertionError):
        _prep("moe", 96, 4096)
    with pytest.raises(AssertionError):  # (four columns a KV head in the columns' order)
        PA.PrepOperator(T=64, shape=SHAPES["moe"], layout=LAYOUTS["moe"], kv_bytes=1 << 21, cs_positions=4096)
