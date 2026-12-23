"""``GroupAttnOperator`` and ``PrepOperator`` with four columns per KV head (artlite/prefill/attn/: MiniCPM5's shapes, K
hi + lo and single: the MoE models' 4 query heads a column and a gate per value, the dense ones' 2 heads, objects with
padding) on the NPU, on random operands, against their fp64 models: the attention on a cache the host filled (its Q
units and gates as operands), the prep's Q units, gates and K / V records. Both also in a library as
``prefill.flash_moe`` builds them (``t_param``, the attention ``periodic``: sizes of T on one device, a second part
directly after the first), bit for bit as the standalone operators; on the host, that sizes of T share a device and
which shapes are refused."""

import numpy as np
import pytest
from ml_dtypes import bfloat16

import artlite
from artlite.decode import kv as KV
from artlite.operators import FusedOperator, bfp16
from artlite.operators.fused import Library
from artlite.operators.fused.design import without_sequences
from artlite.prefill import attn as PA
from artlite.prefill.chunks import heads_ref
from artlite.prefill.gemm import Layout

from ..decode import kv_ref
from ..numerics import rel, to_panels

SHAPES = {k: PA.Shape(hd=128, qh=4, kp=kp, a_bytes=9216, per=4, gp=1) for k, kp in (("hilo", 2), ("single", 1))} | \
    {f"{k}-2": PA.Shape(hd=128, qh=2, kp=kp, a_bytes=9280, per=4) for k, kp in (("hilo", 2), ("single", 1))}
SHAPE = SHAPES["hilo"]  # (its score constant, its V: every shape's)
HD, KVH = 128, 2
# (a column's rows by its query heads: with their gates' logits or without, its 32 dims of a KV head's K and V)
LAYOUTS = {4: Layout(1152, {"q": 0, "g": 512, "k": 1024, "v": 1088}), 2: Layout(384, {"q": 0, "k": 256, "v": 320})}
# (kind of scores, T, p0, bound on the output's error; the exact output rounded to bfp16: ~7.1e-3)
CASES = [("rand", 256, 0, 1.3e-2), ("rand", 256, 512, 1.3e-2), ("rand", 64, 7936, 1.35e-2),
         ("rand16", 256, 512, 8.5e-3), ("bos", 256, 512, 8.5e-3), ("neg", 256, 512, 8.5e-3),
         ("ramp", 256, 512, 1.2e-2)]
both_k = pytest.mark.parametrize("k", list(SHAPES))


def _heads(k: str) -> int:
    """The query heads of a shape (both KV heads')."""
    return 8 * SHAPES[k].qh


def _operands(kind: str, T: int, p0: int, *, heads: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Q (scaled), gates (T, heads, hd), K, V (p0 + T, 2, hd). rand16: peaky; bos: the first key's scores up to 2^17
    (log2 units), a factor per row; neg: every score far below 0; ramp: scores that grow with the position (a row's
    reference raised again and again)."""
    r = np.random.default_rng(0)
    n = p0 + T
    k, v = (r.standard_normal((n, KVH, HD), np.float32) for _ in range(2))
    q = r.standard_normal((T, heads, HD), np.float32) * SHAPE.scale
    g = 1 / (1 + np.exp(-r.standard_normal((T, heads, HD), np.float32) * 2))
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


def attention_ref(q: np.ndarray, g: np.ndarray, k: np.ndarray, v: np.ndarray, *, p0: int) -> np.ndarray:
    """fp64: the causal attention (scores in log2 units) of q (T, heads, hd) at p0 .. on k, v (p0 + T, 2, hd), a half of
    the query heads on each KV head, times the gates g (T, heads, hd)."""
    T, heads = q.shape[:2]
    out = np.empty((T, heads, HD))
    masked = np.arange(p0 + T)[None] > np.arange(p0, p0 + T)[:, None]
    for h in range(heads):
        kvh = h // (heads // KVH)
        s = q[:, h].astype(np.float64) @ k[:, kvh].astype(np.float64).T
        s[masked] = -np.inf
        p = np.exp2(s - s.max(-1, keepdims=True))
        out[:, h] = p @ v[:, kvh].astype(np.float64) / p.sum(-1, keepdims=True) * g[:, h]
    return out


def prep_ref(G: np.ndarray, cs: np.ndarray,
             lay: Layout) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """fp64: the qkv rows G (T, 8 columns' of ``lay``) at the positions of cs (T, hd) [cos | sin] -> Q rotated and
    scaled, the gates (T, heads, hd; None: a layout without), K rotated, V (T, 2, hd)."""
    T = len(G)
    x = G.astype(np.float64).reshape(T, 8, lay.pitch)
    c, s = cs.astype(np.float64).reshape(T, 1, 2, HD // 2).transpose(2, 0, 1, 3)

    def rope(y: np.ndarray) -> np.ndarray:
        a, b = y[..., :HD // 2], y[..., HD // 2:]
        return np.concatenate([a * c - b * s, a * s + b * c], -1)

    def part(name: str, width: int, heads: int) -> np.ndarray:
        return x[..., lay.off[name]:lay.off[name] + width].reshape(T, heads, HD)

    qh = next(n for n, a in LAYOUTS.items() if a is lay)
    q = part("q", qh * HD, 8 * qh)
    g = 1 / (1 + np.exp(-part("g", qh * HD, 8 * qh))) if "g" in lay.off else None
    return rope(q) * SHAPE.scale, g, rope(part("k", 32, KVH)), part("v", 32, KVH)


def _qs(*parts: np.ndarray) -> np.ndarray:
    """Q (and the gates) (T, 8 qh, hd) -> QS's bytes: [pass of 128 / qh][column 8][Q | gates][half of the heads 2]
    [token group 16 / qh][head qh / 2][d-block 16][72]."""
    T, qh = len(parts[0]), parts[0].shape[1] // 8
    og = 16 // qh
    p = [to_panels(x.reshape(T, -1)).view(np.uint8).reshape(T // (8 * og), og, 8, 2, qh // 2, 16, 72) for x in parts]
    return np.stack([x.transpose(0, 2, 3, 1, 4, 5, 6) for x in p], 2).reshape(-1)


def _from_qs(qs: np.ndarray, T: int, k: str) -> np.ndarray:
    """``_qs``'s inverse: (1 or 2 (Q, gates), T, 8 qh, hd) the values its panels hold."""
    qh = SHAPES[k].qh
    og, n = 16 // qh, 1 + SHAPES[k].gp
    v = bfp16.block_values(qs.reshape(T // (8 * og), 8, n, 2, og, qh // 2, 16, 8, 9))  # (.., [d-block][query][8 dims])
    return v.transpose(2, 0, 4, 7, 1, 3, 5, 6, 8).reshape(n, T, 8 * qh, HD)


def _with_gates(k: str, q: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, ...]:
    """The operands in QS of a shape."""
    return (q, g) if SHAPES[k].gp else (q,)


def _attn(k: str, T: int, cap: int, **options: object) -> PA.GroupAttnOperator:
    return PA.GroupAttnOperator(T=T, shape=SHAPES[k], kv_bytes=cap // 64 * SHAPES[k].group, **options)


def _prep(k: str, T: int, cap: int, **options: object) -> PA.PrepOperator:
    return PA.PrepOperator(T=T, shape=SHAPES[k], layout=LAYOUTS[SHAPES[k].qh], kv_bytes=cap // 64 * SHAPES[k].group,
                           cs_positions=cap, **options)


def _cache(s: PA.Shape, k: np.ndarray, v: np.ndarray, cap: int) -> np.ndarray:
    """The KV argument's bytes (2, cap / 64 groups, kp + 1, a_bytes) holding k, v (whole groups), zeros behind them."""
    kv = np.zeros((KVH, cap // 64, s.objects, s.a_bytes), np.uint8)
    for h in range(KVH):
        kv[h, :len(k) // 64] = kv_ref.kv_groups(k[:, h], v[:, h], s.a_bytes, s.kp)
    return kv


def _attend(fused: FusedOperator, op: PA.GroupAttnOperator, p0: int, *, qs: np.ndarray, kv: np.ndarray) -> np.ndarray:
    """A's bytes of the standalone attention."""
    fused.get_buffer("QS").view(np.uint8)[:qs.size] = qs
    fused.get_buffer("KV").view(np.uint8)[:kv.size] = kv.reshape(-1)
    fused.sync_inputs()
    fused.set_params(op.params(p0))
    fused()
    fused.sync_outputs()
    return fused.get_buffer("A")[:op.n_a].view(np.uint8).copy()


def _attn_fused(op: PA.GroupAttnOperator) -> FusedOperator:
    return FusedOperator(name="t_group_attn", input_args=["QS"], output_args=["A"],
                         runlist=[(op, "QS", "KV", "A")]).compile()


@both_k
@pytest.mark.parametrize(("kind", "T", "p0", "bound"), CASES, ids=[f"{a}-T{b}-p{c}" for a, b, c, _ in CASES])
def test_attn(kind: str, T: int, p0: int, bound: float, k: str) -> None:
    cap = max(1024, p0 + T)
    op = _attn(k, T, cap)
    fused = _attn_fused(op)
    heads = _heads(k)
    q, g, K, V = _operands(kind, T, p0, heads=heads)
    kv = _cache(SHAPES[k], K, V, cap)
    A = _attend(fused, op, p0, qs=_qs(*_with_gates(k, q, g)), kv=kv)
    K, V = (np.stack(x, 1) for x in zip(*(KV.kv_from_groups(kv[h, :(p0 + T) // 64], HD) for h in range(KVH))))
    want = attention_ref(bfp16.values(q), bfp16.values(g) if SHAPES[k].gp else np.ones_like(g), K, V, p0=p0)
    got = bfp16.from_panels(A, T, heads * HD).reshape(T, heads, HD)
    err = rel(got, want)
    rows = np.linalg.norm(got - want, axis=-1) / np.linalg.norm(want, axis=-1)
    print(f"{kind} T {T} p0 {p0}: {err:.2e} (the exact output rounded to bfp16 "
          f"{rel(bfp16.values(want.astype(np.float32)), want):.2e}), the worst row {rows.max():.2e}")
    assert err < bound and rows.max() < 0.1, (err, rows.max())


@both_k
@pytest.mark.parametrize(("T", "p0"), [(64, 0), (64, 448), (256, 0), (256, 512)])
def test_prep(T: int, p0: int, k: str) -> None:
    cap = 1024
    op = _prep(k, T, cap)
    lay = op.layout
    fused = FusedOperator(name="t_group_prep", input_args=["G", "CS"], output_args=["QS"],
                          runlist=[(op, "G", "CS", "QS", "KV")]).compile()  # (KV: scratch, flushed with the inputs)
    G = (np.random.default_rng(T + p0).standard_normal((T, lay.N), np.float32) * 2).astype(bfloat16)
    cs = PA.cs_table(5e6 ** (-np.arange(0, HD, 2) / HD), cap)
    fused.get_buffer("G")[:] = G.reshape(-1)
    fused.get_buffer("CS").view(np.uint8)[:] = cs.view(np.uint8).reshape(-1)
    s = op.shape
    kv = fused.get_buffer("KV").view(np.uint8)[:KVH * op.kv_bytes].reshape(KVH, cap // 64, s.objects, s.a_bytes)
    kv[:] = 0
    fused.sync_inputs()
    fused.set_params(op.params(p0))
    fused()
    fused.sync_outputs()
    fused.sync_scratch_from_device()
    q, g, k_, v = prep_ref(G.astype(np.float32), cs[p0:p0 + T], lay)
    got = _from_qs(np.ascontiguousarray(fused.get_buffer("QS").view(np.uint8)[:2 * op.n_qs]), T, k)
    errs = {"Q": rel(got[0], q)} | ({"gates": rel(got[1], g)} if g is not None else {})
    n = (p0 + T) // 64
    for h in range(KVH):
        K, V = KV.kv_from_groups(kv[h, :n], HD)
        errs[f"K{h}"], errs[f"V{h}"] = rel(K[p0:], k_[:, h]), rel(V[p0:], v[:, h])
    print(f"T {T} p0 {p0}: " + ", ".join(f"{a} {b:.2e}" for a, b in errs.items()))
    bounds = {"Q": 8e-3, "gates": 6.5e-3, "K": 1e-4 if op.shape.kp == 2 else 8e-3, "V": 9e-3}
    assert all(e < bounds[a.rstrip("01")] for a, e in errs.items()), errs
    assert not kv[:, :p0 // 64].any() and not kv[:, n:].any(), "records outside the chunk's groups"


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


@both_k
def test_library_attn(k: str) -> None:
    """A chunk of 128 tokens, then one of 512 in two parts of 256, on one library's designs."""
    cap, p0, t = 1024, 192, "pa_t"
    small = _attn(k, 128, cap, t_param=t, periodic=True)
    parts = [_attn(k, 256, cap, part=j, t_param=t, periodic=True) for j in range(2)]
    lib = Library("t_group_attn_lib", [small, *parts]).compile().load()
    for ops in ([small], parts):
        T = ops[0].T
        alone = _attn(k, T, cap)
        fused = _attn_fused(alone)
        q, g, K, V = _operands("rand16", len(ops) * T, p0, heads=_heads(k))
        qs, kv = _qs(*_with_gates(k, q, g)), _cache(SHAPES[k], K, V, cap)
        nq, na = 2 * alone.n_qs, 2 * alone.n_a
        out = _program(lib, [(op, _at("QS", j * nq, nq), "KV", _at("A", j * na, na)) for j, op in enumerate(ops)],
                       {"QS": qs, "KV": kv, "A": np.zeros(len(ops) * na, np.uint8)},
                       {key: x for j, op in enumerate(ops)
                        for key, x in (op.params(p0 + j * T) | op.item_params()).items()})
        for j in range(len(ops)):
            want = _attend(fused, alone, p0 + j * T, qs=qs[j * nq:(j + 1) * nq], kv=kv)
            assert np.array_equal(out["A"][j * na:(j + 1) * na], want), (T, j)


@pytest.mark.parametrize("k", ["single", "single-2"])
def test_library_prep(k: str) -> None:
    """Two blocks of 64 tokens in one program, then one of 256, on one library's design."""
    cap, p0 = 1024, 192
    ops = {T: _prep(k, T, cap, t_param="pp_t") for T in (64, 256)}
    lay = ops[64].layout
    lib = Library("t_group_prep_lib", list(ops.values())).compile().load()
    cs = PA.cs_table(5e6 ** (-np.arange(0, HD, 2) / HD), cap).view(np.uint8)
    rb_g, rb_cs, pitch = 2 * lay.N, 4 * HD, ops[64].kv_bytes  # (bytes per token; per KV head)
    for T, blocks in ((64, 2), (256, 1)):
        op = ops[T]
        rb_qs = 2 * op.n_qs // T
        G = (np.random.default_rng(T).standard_normal((blocks * T, lay.N), np.float32) * 2).astype(bfloat16)
        bufs = {"G": G.view(np.uint8), "CS": cs, "QS": np.zeros(blocks * T * rb_qs, np.uint8),
                "KV": np.zeros(KVH * pitch, np.uint8)}
        out = _program(lib, [(op, _at("G", b * T * rb_g, T * rb_g), f"CS[{b * T * rb_cs}:{cs.size}]",
                              _at("QS", b * T * rb_qs, T * rb_qs),
                              heads_ref("KV", b * T // 64 * op.shape.group, heads=KVH, pitch=pitch))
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


@both_k
def test_shared_devices(k: str) -> None:
    """With ``t_param``, the sizes of T share one device (the designs differ in their runtime sequences alone)."""
    for ops in ([_attn(k, T, 4096, t_param="pa_t", periodic=True) for T in (64, 256, 2048)],
                [_attn(k, T, 4096, part=1, t_param="pa_t", periodic=True) for T in (256, 2048)],
                [_prep(k, T, 4096, t_param="pp_t") for T in (64, 256, 1024)]):
        assert len({without_sequences(op.mlir_text()) for op in ops}) == 1, ops[0]._ctor


def test_refused_shapes() -> None:
    for k, T in (("hilo", 96), ("hilo", 2112), ("hilo-2", 4160)):  # (not whole cache groups; more than 64 passes)
        with pytest.raises(AssertionError):
            _attn(k, T, 8192)
    for change in ({"per": 2}, {"qp": 2}, {"gp": 0, "gate": True}):
        shape = PA.Shape(**{"hd": 128, "qh": 4, "kp": 2, "a_bytes": 9216, "per": 4, "gp": 1} | change)
        with pytest.raises(AssertionError):
            PA.GroupAttnOperator(T=64, shape=shape, kv_bytes=64 * SHAPE.group)
    with pytest.raises(AssertionError):
        _attn("hilo", 64, 4096).params(32)  # (not a group's start)
    with pytest.raises(AssertionError):
        _prep("hilo", 96, 4096)
    with pytest.raises(AssertionError):
        PA.PrepOperator(T=64, shape=PA.Shape(hd=128, qh=2, kp=2, a_bytes=9216, per=4, gp=1), layout=LAYOUTS[4],
                        kv_bytes=64 * SHAPE.group, cs_positions=4096)  # (a gate per value: 4 heads a column)
