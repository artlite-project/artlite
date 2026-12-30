"""``prefill.rotate.PrefillRotOperator`` on the NPU against its host model bit for bit (Qwen3-0.6B-PARO's rotations, or
random ones without the checkpoint): the panels of x (``bf16``: its bf16 blocks, a norm's; ``gu``: gate and up's bf16
panels, x = bf16(silu(gate) up), kmath.silu_tanh's model; Gemma's bf16(gelu(gate) up), its table's) -> u = x w' (exact), the rounds on Givens pairs (the partner's bf16 value times T on the fp32
MAC), x' as hi + lo into bfp16 panels (``rowsout``: bf16 rows; ``hilo``: the panels of x' and of its remainder); and the
model against the exact transform (fp64)."""

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16

from artlite.operators import bfp16, kmath
from artlite.operators.design import COLS
from artlite.paro import Rotation
from artlite.prefill.rotate import PrefillRotOperator, row_floats

from ..numerics import to_panels
from ..operators import kmath_sim as ks
from ..operators.elementwise import vtanh_table


@pytest.fixture(scope="module")
def vtanh() -> None:
    """``kmath_sim``'s vtanh: the NPU's."""
    ks.load_vtanh(vtanh_table())


def _f32(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, np.float32)


def model(x: np.ndarray, tf: object, rows_out: bool = False) -> np.ndarray:
    """The operator's arithmetic on x (T, K) (bfp16 values) with the unit tan form tf (``kmath_sim``'s accumulator
    arithmetic): x' (T, K) as hi + lo (fp32, before the output panels' rounding; ``rows_out``: x' rounded once to
    bf16)."""
    T, K = x.shape
    g = tf.group
    w = ks.bf16(tf.w)
    u = ks.mul(x.reshape(T, K // g, g), w.reshape(1, K // g, g))  # (exact: bf16 times bf16)
    pairs, coef = tf.pairs()
    cb = ks.bf16(coef)
    gi = np.arange(K // g)[:, None]
    for r in range(pairs.shape[1]):
        s, q = pairs[:, r, :, 0], pairs[:, r, :, 1]
        a, b = u[:, gi, s], u[:, gi, q]
        out = u.copy()
        out[:, gi, s] = ks.mac(a, cb[None, :, r, :, 0], ks.bf16(b))
        out[:, gi, q] = ks.mac(b, cb[None, :, r, :, 1], ks.bf16(a))
        u = out
    hi = ks.bf16(u)  # (out as hi + lo: the panels' rounding of their sum)
    if rows_out:
        return hi.astype(np.float32).reshape(T, K)
    return ks.add(hi, ks.bf16(ks.add(u, -hi))).astype(np.float32).reshape(T, K)


def _rotation(K: int, rng: np.random.Generator, layer: int = 1) -> Rotation:
    """Qwen3-0.6B-PARO's rotation of a K (a layer's q or down), or a random one (another K, or no checkpoint)."""
    try:
        from artlite.hf_model import HfModel
        from artlite.model_config import checkpoint

        name = {3072: f"blk.{layer}.ffn_down.weight", 1024: f"blk.{layer}.attn_q.weight"}[K]
        return HfModel(checkpoint("qwen3-0.6B-paro")).tensor(name).rot()
    except (OSError, FileNotFoundError, KeyError):
        pairs = np.stack([np.concatenate([rng.permutation(128) for _ in range(K // 128)]) for _ in range(8)])
        return Rotation(rng.uniform(-1.2, 1.2, (8, K // 2)), pairs, rng.uniform(-2, 2, K), 128)  # (|tan| <= 2.6: PARO's)


def _gu_input(T: int, K: int, rng: np.random.Generator, act: str = "silu") -> tuple[np.ndarray, np.ndarray]:
    """GU's panels [T / 8][K / 8][gate 64 | up 64] (bf16, [token][channel] each) and x = bf16(act(gate) up) (T, K)."""
    gu = (rng.standard_normal((T // 8, K // 8, 2, 8, 8)) * 2).astype(bfloat16)
    g = gu[:, :, 0].astype(np.float32)
    fn = kmath.silu_tanh(walk=(2, 128)) if act == "silu" else kmath.act(kmath.TABLES[act], table_arg=True, walk=(2, 128))
    y = np.asarray(ks.emulate(fn, g.reshape(-1)), np.float32).reshape(g.shape)
    h = (torch.from_numpy(y).bfloat16().float() * torch.from_numpy(gu[:, :, 1].astype(np.float32))).bfloat16().float()
    return gu.reshape(-1), h.numpy().transpose(0, 2, 1, 3).reshape(T, K)


# (tokens, channels, gu, copies): a norm's / o's input (a norm's q, k, v copies: the objects broadcast; gate, up of 256
# tokens: a column's own; an 8B's q, k, v: the copies' panels a row apart), Qwen3-0.6B's down (16-token items: 2 rounds of a group; 128 tokens: 4 groups a round),
# Qwen3.5-0.8B's ffn (28 groups, 256 tokens: 2 groups a round); bf16 blocks (a norm's copies: 0.6B's q, k, v, an 8B's
# gate, up of 128 tokens); 27B's gate, up (68 rounds, more than a shim BD's 64 iterations)
CASES = [(256, 1024, False, 1), (1024, 3072, False, 1), (1024, 1024, False, 3), (256, 1024, False, 2),
         (1024, 4096, False, 3),
         (1024, 3072, True, 1), (128, 3072, True, 1), (256, 3584, True, 1), (256, 2560, "gelu", 1), (256, 2560, "split", 1),
         (256, 17408, True, 1),
         (256, 1024, "bf16", 3), (128, 4096, "bf16", 2),
         (256, 2048, "rows", 1), (128, 3072, "rows", 1),
         (256, 2048, "rowsout", 1), (128, 2048, "rowsout", 1), (512, 2048, "rowsout", 1),
         (1024, 2048, "hilo", 1), (512, 2048, "hilo", 1), (128, 2048, "hilo", 1)]


@pytest.mark.parametrize(("T", "K", "gu", "copies"), CASES,
                         ids=[f"{T}x{K}" + ({True: "-gu", "bf16": "-bf16", "rows": "-rows", "rowsout": "-rowsout",
                                             "hilo": "-hilo", "gelu": "-gu-gelu", "split": "-gu-split"}.get(gu, "")) +
                              (f"-c{c}" if c > 1 else "")
                              for T, K, gu, c in CASES])
@pytest.mark.usefixtures("vtanh")
def test_prefill_rotate(T: int, K: int, gu: bool | str, copies: int) -> None:
    rng = np.random.default_rng(0)
    rows_out = gu == "rowsout"  # (bf16 blocks in, x' as bf16 rows: an MoE layer's copy that its experts gather)
    hilo = gu == "hilo"  # (bf16 blocks in, x' as hi and lo panels: an MoE layer's copy that its router reads)
    act = "gelu" if gu in ("gelu", "split") else "silu"  # (Gemma's down: its gelu table)
    split = gu == "split"  # (GU as [gate | up] halves: a PARO Gemma's gate / up of row tile pairs)
    xb, rows, gu = gu in ("bf16", "rowsout", "hilo"), gu == "rows", gu in (True, "rows", "gelu", "split")
    tfs = [_rotation(K, rng, 1 + c).tan_form(None if gu else rng.uniform(0.5, 2.0, K), unit=True) for c in range(copies)]
    if rows:  # (GU as rows [token][block 8][gate | up], a block's gate from its start, up 32 past its gate, padding)
        gp, x = _gu_input(T, K, rng)
        gu4 = gp.reshape(T // 8, K // 8, 2, 8, 8)
        gate, up = (gu4[:, :, i].transpose(0, 2, 1, 3).reshape(T, K) for i in range(2))
        kb = K // COLS
        geo = (2 * kb + 96, kb + 32)  # (a block's width, up's offset in it)
        grid = np.zeros((T, COLS, geo[0]), bfloat16)
        grid[:, :, :kb] = gate.reshape(T, COLS, kb)
        grid[:, :, geo[1]:geo[1] + kb] = up.reshape(T, COLS, kb)
        xp = grid.reshape(-1)
    elif gu:
        xp, x = _gu_input(T, K, rng, act)
        if split:  # ([T / 8][K / 8][gate | up][64] -> [T / 8][gate | up][K / 8][64])
            xp = np.ascontiguousarray(xp.reshape(T // 8, K // 8, 2, 64).transpose(0, 2, 1, 3)).reshape(-1)
    elif xb:  # (bf16 blocks [T / 8][K / 8][8 tokens][8 channels])
        x = (rng.standard_normal((T, K)) * np.exp(rng.standard_normal((T, 1)))).astype(bfloat16).astype(np.float32)
        xp = x.reshape(T // 8, 8, K // 8, 8).transpose(0, 2, 1, 3).reshape(-1).astype(bfloat16)
    else:
        xp = to_panels(rng.standard_normal((T, K)).astype(np.float32) * np.exp(rng.standard_normal((T, 1))))
        x = bfp16.from_panels(xp, T, K)  # (the panels' values)
    op = PrefillRotOperator(T=T, K=K, gu=gu, copies=copies, bf16=xb, rows=geo if rows else None, rows_out=rows_out,
                            hilo=hilo, act=act, gu_split=split)
    ro = np.concatenate([tf.pair_objects(row_floats(gu or hilo or rows_out)).reshape(-1) for tf in tfs])
    out = np.asarray(op.compile().run(xp, ro.view(bfloat16)))
    if rows_out:
        got, want = out.astype(np.float32).reshape(T, K), model(x, tfs[0], rows_out=True)
        bad = np.argwhere(got != want)
        assert not len(bad), f"{len(bad)} of {got.size} values differ, first {bad[:4].tolist()}"
        return
    if hilo:  # ([token group][hi | lo]: bfp16(x'), bfp16(x' - bfp16(x')); lo's remainder from the MMUL (``al::split_hilo``,
        # the norm's lo panels' too): a few values one unit of their lo block off, 2^-15 of the block's maximum)
        out = out.reshape(T // 8, 2, -1)
        want = model(x, tfs[0])
        hi = bfp16.from_panels(to_panels(want), T, K)
        got = [bfp16.from_panels(out[:, c].reshape(-1), T, K) for c in range(2)]
        bad = np.argwhere(got[0] != hi)
        assert not len(bad), f"hi: {len(bad)} values differ, first {bad[:4].tolist()}"
        d = np.abs(got[1] - bfp16.from_panels(to_panels(want - hi), T, K))
        top = np.repeat(np.abs(want).reshape(T, K // 8, 8).max(-1), 8, axis=1)
        assert np.mean(d > 0) < 1e-4 and (d <= top * 2.0 ** -14).all(), (np.mean(d > 0), (d / top).max())
        return
    out = out.reshape(T // 8, copies, -1)  # ([token group][copy])
    for c, tf in enumerate(tfs):
        want = model(x, tf)
        got = bfp16.from_panels(out[:, c].reshape(-1), T, K)
        exp = bfp16.from_panels(to_panels(want), T, K)  # (the output panels' rounding of the model's x')
        bad = np.argwhere(got != exp)
        assert not len(bad), f"copy {c}: {len(bad)} of {got.size} values differ, first {bad[:4].tolist()}"
    exact = tfs[-1].apply(x.astype(np.float64))  # (fp64: storage order)

    def rel(v: np.ndarray) -> float:
        return float(np.sqrt(((v - exact) ** 2).mean() / (exact ** 2).mean()))

    floor = rel(bfp16.from_panels(to_panels(exact), T, K))  # (the output panels' rounding of the exact x')
    assert rel(got) < 1.2 * floor, (rel(got), floor)  # (the rounds: the partners in bf16)
