"""A DiT's AdaLN on the host (no NPU): the modulation folded into a norm's coefficients against the elementwise form it
replaces, the gate's command words (no B slot of its own), and the gated residual epilogue's arithmetic against fp32."""

from __future__ import annotations

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite.vision import adaln
from artlite.vision import core as K
from artlite.vision.ops import Gemm, Out

from ..numerics import rel_native

DIM, T = 320, 16  # (a norm the overlay carries: 4 blocks of 80 channels)


def gemm(**kw: object) -> Gemm:
    """A m-64 GEMM of one pass a core row, its residual, as a block's output projection."""
    return Gemm(m=64, ntile=1, K=640, N=320, x=0x4000, y=0x20000, res=0x30000, out=Out.BF16, **kw)


def test_fold_is_the_elementwise_form() -> None:
    """``gamma * (1 + scale)`` / ``shift`` leave the norm within the bf16 band of the elementwise arm (both against plain
    fp32, and against each other): the modulation is a bf16 vector per sample, so a fold costs one rounding of gamma."""
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, (T, DIM)).astype(np.float32)
    gamma = (1 + rng.normal(0, 0.02, DIM)).astype(np.float32)
    beta = rng.normal(0, 0.02, DIM).astype(np.float32)
    scale = adaln.bf(rng.normal(0, 0.25, DIM))  # (``shared_block_modulation`` writes bf16)
    shift = adaln.bf(rng.normal(0, 0.25, DIM))
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
    ref = adaln.bf(y * gamma * (1 + scale) + beta + shift)  # (the reference rounded to bf16 first: aie2p-coding 13)
    folded = adaln.apply(x, *adaln.fold(gamma, beta, scale, shift))  # A arm: the coefficients carry the modulation
    explicit = adaln.bf(adaln.apply(x, gamma, beta) * (1 + scale) + shift)  # B arm: an elementwise op after the norm
    # A: the fold costs gamma's one rounding (3.2e-6 measured); B: the elementwise arm rounds a product (5.3e-3)
    assert rel_native(folded, ref) <= 1e-3
    assert rel_native(explicit, ref) <= 1e-2
    assert rel_native(folded, explicit) <= 1e-2
    # against plain fp32 both are the bf16 output's own rounding (1.7e-3 / 5.0e-3 measured)
    assert rel_native(folded, y * gamma * (1 + scale) + beta + shift) <= 2e-3


def test_fold_without_modulation_is_the_identity() -> None:
    """A block of a model without AdaLN (scale 0, shift 0) folds to its own coefficients, and the path is bit-identical:
    the feature cannot move an op it does not gate."""
    rng = np.random.default_rng(2)
    gamma = (1 + rng.normal(0, 0.02, DIM)).astype(np.float32)
    beta = rng.normal(0, 0.02, DIM).astype(np.float32)
    x = rng.normal(0, 1, (T, DIM)).astype(np.float32)
    g, b = adaln.fold(gamma, beta, np.zeros(DIM), np.zeros(DIM))
    assert np.array_equal(g, gamma) and np.array_equal(b, beta)
    assert np.array_equal(adaln.apply(x, g, b), adaln.apply(x, gamma, beta))


def test_gate_command_words() -> None:
    """The gate rides the command: C_GATE is set for each row and its 80 channels are bf16 at C_BIAS in the op's
    [pass][80] order; an op without a gate leaves both as they were (the area zero: its bias)."""
    gate = (np.arange(320, dtype=np.float32) / 320).astype(np.float32)
    op, plain = gemm(gate=gate), gemm()
    for row in range(4):
        cmd = op.command(None, row)
        assert cmd[4 * K.C_GATE] == 1  # (a command is bytes: the word's four)
        assert cmd[4 * K.C_GATE + 1:4 * K.C_GATE + 4].tolist() == [0, 0, 0]
        want = gate[row * 80:(row + 1) * 80].astype(bfloat16).view(np.uint8)
        assert np.array_equal(cmd[4 * K.C_BIAS:4 * K.C_BIAS + want.size], want)
        base = plain.command(None, row)
        assert base[4 * K.C_GATE] == 0 and not base[4 * K.C_BIAS:4 * K.C_BIAS + want.size].any()


def test_gate_takes_no_b_stream_slot() -> None:
    """The gate travels in the command, so it costs the row no B slot: its runs and object count are the op's own
    (a slot per op would be 84 * 4 * 5760 B of DDR per forward and a per-step patch of the same)."""
    op, plain = gemm(gate=np.ones(320)), gemm()
    a, b = op.row_ops(0x40000, 0x50000), plain.row_ops(0x40000, 0x50000)
    assert a.runs == b.runs and a.b_objects == b.b_objects


def test_gate_refusals() -> None:
    """A gate needs a bf16 output with a residual, one channel slice, one value per output channel, and no bias beside
    it (both take the command's bias area)."""
    with pytest.raises(AssertionError, match="a gate: a bf16 output"):
        Gemm(m=64, ntile=1, K=640, N=320, x=0x4000, y=0x20000, res=0x30000, out=Out.BFP16, gate=np.ones(320))
    with pytest.raises(AssertionError, match="a gate: one per output channel"):
        gemm(gate=np.ones(640))
    with pytest.raises(AssertionError, match="a gate fills the bias area"):
        gemm(gate=np.ones(320)).command(np.zeros(320, np.float32), 0)


def test_gate_epilogue() -> None:
    """``_gate_f`` then ``_res_f2b`` against plain fp32 (delta * gate + res): an exact bf16 gate (two products) and one
    rounding; a gate of ones is within the same band of the ungated epilogue."""
    rng = np.random.default_rng(3)
    delta = rng.normal(0, 1, (64, 80)).astype(np.float32)
    res = rng.normal(0, 1, (64, 80)).astype(np.float32)
    gate = adaln.bf(rng.normal(0, 0.5, 80))
    ref = adaln.bf(delta * gate + res)  # (the reference rounded to bf16 first)
    assert rel_native(adaln.gate_res(gate, delta, res), ref) <= 1e-3  # 3.1e-6 measured
    ones = np.ones(80, np.float32)
    # a gate of ones is the ungated epilogue: the product against an exact 1 is exact, the residual add is the same
    assert rel_native(adaln.gate_res(ones, delta, res), adaln.bf(delta + res)) <= 1e-3  # 1.6e-4 measured
    # against plain fp32 the two are the bf16 output's rounding (1.6e-3 measured)
    assert rel_native(adaln.gate_res(ones, delta, res), delta + res) <= 2e-3


def test_gate_per_channel_layout() -> None:
    """The kernel gates lane 8 c + j of each token-major 64-value block by channel c: the tile's [rb][cb][8 tokens][8
    channels] order against a plain (token, channel) product (the layout contract ``Gemm.gate`` and ``_gate_f`` share)."""
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, (64, 80)).astype(np.float32)  # (tokens, channels)
    gate = adaln.bf(rng.normal(0, 0.5, 80))
    tile = x.reshape(8, 8, 10, 8).transpose(0, 2, 1, 3).reshape(-1)  # [rb][cb][8 tokens][8 channels]
    got = adaln.gate_res(adaln.gate_values(gate), tile, np.zeros_like(tile))
    back = got.reshape(8, 10, 8, 8).transpose(0, 2, 1, 3).reshape(64, 80)
    assert rel_native(back, adaln.bf(x * gate)) <= 1e-3  # (the indexing: a wrong channel's gate is a big error)
