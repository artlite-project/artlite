"""Qwen4's Engram block in a prefill (``artlite.prefill.hc.engram``): the sums and the combine of each stream pair over
the sub-chunks of a chunk (calls of T tokens chaining their rings through EWH's slots, the last ones partly or wholly
padding) on random x, keys, values, weights and history, against fp64 of the same operands: x' within 1.1 x the bf16
rounding of the exact values plus SiLU's input rounding (bf16(conv): the table's), the ring after the last valid token
(fp32) within ``RING_TOL``; also with ``t_param`` (the loops and the combine's last token from ``SUB_T``), whose sizes
share one device (``test_shared_devices``); the decode ring's layout (``ring_rows``, ``to_ring``) on the host."""

import numpy as np
import pytest
from ml_dtypes import bfloat16

import artlite
from artlite.decode.hc import RING_ROWS
from artlite.operators.design import COLS
from artlite.operators.fused import Library
from artlite.operators.fused.design import without_sequences
from artlite.prefill.chunks import SUB_T
from artlite.prefill.hc import engram as E
from artlite.prefill.hc.engram import CH, HIST, OBJ, SLOT, TAPS

from ..numerics import rel

H, HC, EPS = 2048, 4, 1e-6
RING_TOL = 2e-5  # (measured: 7e-6)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1 + np.exp(-x))


def _engram(x: np.ndarray, key: np.ndarray, value: np.ndarray, gq: np.ndarray, taps: np.ndarray, gc: np.ndarray,
            hist: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """fp64 of x (n, hc, H), key (n, hc, H), value (n, H), gq (hc, H), taps (hc, H, TAPS), gc (hc, H) after the history
    rows hist (HIST, hc, H): (the residual's delta without the conv, the conv, the normed rows from the history's
    on)."""
    x, key, value = (np.asarray(v, np.float64) for v in (x, key, value))
    dot = (key * x * gq).sum(-1)
    kk, xx, vv = (key ** 2).sum(-1), (x ** 2).sum(-1), (value ** 2).sum(-1)[:, None]
    s = dot / np.sqrt(kk / H + EPS) / np.sqrt(xx / H + EPS) / np.sqrt(H)
    g = 1 / (1 + np.exp(-np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6))))
    ng = g / np.sqrt(g * g * vv / H + EPS)
    nrm = np.concatenate([hist, value[:, None, :] * ng[..., None] * gc])
    n = len(x)
    conv = sum(taps[..., k] * nrm[HIST - 3 * (TAPS - 1 - k):HIST - 3 * (TAPS - 1 - k) + n] for k in range(TAPS))
    return value[:, None, :] * g[..., None], conv, nrm


def _pad(a: np.ndarray, k: int) -> np.ndarray:
    """a's bytes, then k zeros (room for a stream pair's shifted slice)."""
    return np.concatenate([np.ascontiguousarray(a).reshape(-1).view(np.uint8), np.zeros(k, np.uint8)])


def _sl(b: str, off: int, op: object, a: int) -> str:
    """Buffer b's slice from byte off as long as the operator's argument a."""
    return f"{b}[{off}:{off + op.get_arg_spec()[a].nbytes}]"


def _blocks(x: np.ndarray) -> np.ndarray:
    """(T, hc, H) -> HX's [group 8][stream][token 8][H]."""
    T = len(x)
    return np.ascontiguousarray(x.reshape(T // 8, 8, HC, H).transpose(0, 2, 1, 3))


@pytest.mark.parametrize("T, n, history, shared", [(64, 84, True, False), (64, 84, False, False),
                                                    (128, 128, True, False), (64, 84, True, True)],
                         ids=["t64-hist", "t64-p0", "t128-full", "t64-hist-shared"])
def test_engram(T: int, n: int, history: bool, shared: bool) -> None:
    S = 3 if n < 2 * T else 1  # (n = 84 of 3 calls of 64: the second partly padding, the third wholly)
    e_pitch, key_off, val_off = 5 * CH + 64, 0, HC * CH
    t_param = SUB_T if shared else ""
    sums = E.EngramSumsOperator(T=T, e_pitch=e_pitch, key_off=key_off, val_off=val_off, H=H, hc=HC, t_param=t_param)
    comb = E.EngramCombineOperator(T=T, e_pitch=e_pitch, val_off=val_off, H=H, hc=HC, eps=EPS, t_param=t_param)
    lib = Library(f"t_engram{'_s' if shared else ''}", [sums, comb]).compile().load()
    if shared:
        lib.set_params(sums.item_params() | comb.item_params())
    dev = artlite.Device()
    rng = np.random.default_rng(T + n + history)
    N = S * T
    x = (rng.standard_normal((N, HC, H)) * np.exp2(rng.integers(-2, 3, (N, HC, 1)))).astype(bfloat16)
    key = (rng.standard_normal((N, HC, H)) + 0.3 * np.asarray(x, np.float32)).astype(bfloat16)  # (gates of both signs)
    value = rng.standard_normal((N, H)).astype(bfloat16)
    gq = (rng.random((HC, H)) + 0.5).astype(np.float32)
    taps = (rng.standard_normal((HC, H, TAPS)) * 0.5).astype(np.float32)
    gc = (rng.random((HC, H)) + 0.5).astype(np.float32)
    hist = (rng.standard_normal((HIST, HC, H)) if history else np.zeros((HIST, HC, H))).astype(np.float32)

    ekv = np.full((N, COLS, e_pitch), np.nan, bfloat16)  # (the pitch's padding: garbage)
    ekv[:, :, key_off:key_off + HC * CH] = key.reshape(N, HC, COLS, CH).transpose(0, 2, 1, 3).reshape(N, COLS, -1)
    ekv[:, :, val_off:val_off + CH] = value.reshape(N, COLS, CH)
    hx_b = 2 * T * HC * H
    es_b = 2 * (2 * COLS * HC * T * 4)
    slots = COLS * HC * SLOT
    ewh = np.zeros(((S + 1) * slots + 2 * SLOT,), np.uint8)
    for j in range(S + 1):
        s = ewh[j * slots:(j + 1) * slots].reshape(COLS, HC, SLOT)
        s[..., :OBJ] = 0x5A  # (the W object's padding: garbage)
        s[..., :TAPS * 4 * CH + 4 * CH] = E.slot_weights(taps, gc)
        s[..., 4 * E.EN_AT:4 * E.EN_AT + 4] = np.array([n - j * T], np.int32).view(np.uint8)
        if j:
            s[..., OBJ:] = 0xA5  # (the rings the calls write)
    h0 = hist.reshape(HIST, HC, COLS, CH).transpose(2, 1, 0, 3)  # (COLS, hc, HIST, CH)
    ewh[:slots].reshape(COLS, HC, SLOT)[..., OBJ:OBJ + 4 * HIST * CH] = np.ascontiguousarray(h0).view(np.uint8) \
        .reshape(COLS, HC, -1)
    bufs = {"HX": _pad(np.concatenate([_blocks(x[j * T:(j + 1) * T]) for j in range(S)]), E.pair_shift("HX", T)),
            "EKV": _pad(ekv, E.pair_shift("EK", T)), "GQ": _pad(E.gq_objects(gq), E.pair_shift("GQ", T)),
            "ES": np.zeros(S * es_b + E.pair_shift("ES", T), np.uint8), "EWH": ewh}
    dbuf = {k: artlite.from_numpy(v, dev) for k, v in bufs.items()}
    rl = []
    for j in range(S):
        for i in range(2):
            hx = j * hx_b + i * E.pair_shift("HX", T)
            ek, es = j * T * COLS * e_pitch * 2, j * es_b + i * E.pair_shift("ES", T)
            rl.append((sums, _sl("HX", hx, sums, 0), _sl("EKV", ek + i * E.pair_shift("EK", T), sums, 1),
                       _sl("EKV", ek, sums, 2), _sl("GQ", i * E.pair_shift("GQ", T), sums, 3), _sl("ES", es, sums, 4)))
    for j in range(S):
        for i in range(2):
            hx = j * hx_b + i * E.pair_shift("HX", T)
            es = j * es_b + i * E.pair_shift("ES", T)
            w0, w1 = j * slots + i * E.pair_shift("EWH", T), (j + 1) * slots + i * E.pair_shift("EWH", T)
            rl.append((comb, _sl("HX", hx, comb, 0), _sl("EKV", j * T * COLS * e_pitch * 2, comb, 1), _sl("ES", es, comb, 2),
                       _sl("EWH", w0, comb, 3), _sl("HX", hx, comb, 4), _sl("EWH", w1, comb, 5)))
    raw = {k: getattr(v, "_raw", v) for k, v in dbuf.items()}
    lib.run(lib.items(rl, raw), bufs=list(raw.values()))
    for v in dbuf.values():
        v.sync_from_device()

    gated, conv, nrm = _engram(x[:n], key[:n], value[:n], gq, taps, gc, hist)
    hx = dbuf["HX"].numpy()[:S * hx_b].view(bfloat16).reshape(S * T // 8, HC, 8, H).transpose(0, 2, 1, 3)
    got = hx.reshape(N, HC, H)[:n].astype(np.float64)
    exact = np.asarray(x[:n], np.float64) + gated + _silu(conv)
    # (the floor: the exact values rounded to bf16, the conv rounded to bf16 before the SiLU)
    floor = rel(exact.astype(np.float32).astype(bfloat16).astype(np.float64), exact) \
        + rel(_silu(conv.astype(np.float32).astype(bfloat16).astype(np.float64)), _silu(conv)) \
        * np.linalg.norm(_silu(conv)) / np.linalg.norm(exact)
    err = rel(got, exact)
    last = (n - 1) // T + 1  # (the slot after the last valid token's call)
    ewh = dbuf["EWH"].numpy()
    rb = [np.ascontiguousarray(ewh[j * slots:(j + 1) * slots].reshape(COLS, HC, SLOT)[..., OBJ:OBJ + 4 * HIST * CH])
          for j in range(S + 1)]
    ring = rb[last].view(np.float32).reshape(COLS, HC, HIST, CH).transpose(2, 1, 0, 3).reshape(HIST, HC, H)
    r_err = rel(ring, nrm[-HIST:])
    print(f"x' {err:.3e} (floor {floor:.3e}), ring {r_err:.3e}")
    assert err < 1.1 * floor, (err, floor)
    assert r_err < RING_TOL, r_err
    for j in range(last + 1, S + 1):  # (calls with no valid token: the ring passed through)
        assert np.array_equal(rb[j], rb[last]), j


@pytest.mark.parametrize("R", RING_ROWS.values())
def test_ring_layout(R: int) -> None:
    """``to_ring`` then ``ring_rows`` at p (R rows per class: the designs of 4 and 8 slots): the rows back (positions
    before 0 left out), each row's mirror R on."""
    rng = np.random.default_rng(0)
    for p in (3, 9, 10, 37):
        ring = np.zeros(COLS * HC * 3 * 2 * R * CH * 4, np.uint8)
        rows = rng.standard_normal((COLS, HC, HIST, CH)).astype(np.float32)
        E.to_ring(ring, rows, p, R)
        back = E.ring_rows(ring, p, R)
        keep = p - HIST + np.arange(HIST) >= 0
        assert np.array_equal(back[:, :, keep], rows[:, :, keep])
        r = ring.view(np.float32).reshape(COLS, HC, 3, 2 * R, CH)
        assert np.array_equal(r[:, :, :, :R], r[:, :, :, R:])


def test_shared_devices() -> None:
    """With ``t_param``, the sums' and the combine's sub-chunk sizes share one device each (the designs differ in their
    runtime sequences alone)."""
    kw = {"e_pitch": 5 * CH + 64, "val_off": HC * CH, "H": H, "hc": HC, "t_param": SUB_T}
    for ops in ([E.EngramSumsOperator(T=T, key_off=0, **kw) for T in (64, 128, 256)],
                [E.EngramCombineOperator(T=T, eps=EPS, **kw) for T in (64, 128, 256)]):
        assert len({without_sequences(op.design_text()) for op in ops}) == 1, type(ops[0]).__name__
