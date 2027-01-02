"""shuffles.h's lane helpers and mem.h's al::load_rows on the NPU: vectors from 128-bit pieces (``al::load_rows`` /
``al::concat``: vshuffles) and from 256-bit ones (al::concat), bit for bit against numpy (data movement only); the
repeats (``al::rep8``, ``al::rep8_t``, ``al::rep8x2``, ``al::rep8x2_t``, ``al::rep4``, ``al::repeat128``), zips
(``al::zip8_halves``), the row helpers (``al::row8_max``, ``al::row8_sum``, ``al::row8_inv``, ``al::row8_reduce``,
``al::row8_first``, ``al::lanes_max``) and fp32.h's ``al::max`` and 1 / rms: moves bit for bit, maxima by value, sums as
``kmath_sim``'s adder along the helper's additions, inverses within ``TOLERANCE``."""

from collections.abc import Callable

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite.operators.templating import JINJA_ENV

from . import kmath_sim
from .elementwise import StreamOperator

N = 1024  # int32 words per argument

_SRC = JINJA_ENV.from_string(r"""
// blocks of K rows (pitch P elements) of pieces of E elements -> per block and piece column q, the K rows' piece q
// (lanes [row][E])
extern "C"
void {{ name }}(const int32 *__restrict in_, int32 *__restrict out_)
{
    const {{ T }} *__restrict in = (const {{ T }} *)in_;
    {{ T }} *__restrict out = ({{ T }} *)out_;
    for (int i = 0; i < {{ blocks }}; i++)
        for (int q = 0; q < {{ P // E }}; q++)
            al::store(out + {{ K * P }} * i + {{ K * E }} * q,
                      al::load_rows<{{ K }}, {{ E }}>(in + {{ K * P }} * i + {{ E }} * q, {{ P }}));
}
""")

CASES = {  # id: element type, its numpy view, rows K, piece E, pitch P
    "bf16-8": ("bfloat16", np.uint16, 8, 8, 64), "bf16-4": ("bfloat16", np.uint16, 4, 8, 64),
    "bf16-2": ("bfloat16", np.uint16, 2, 8, 64), "int8-4": ("int8", np.uint8, 4, 16, 64),
    "fp32-8": ("float", np.int32, 8, 4, 32), "fp32x8-8": ("float", np.int32, 8, 8, 64),  # (the last: 256-bit pieces)
}


class LoadRowsOperator(StreamOperator):
    """al::load_rows of the rows of ``CASES[case]``."""

    def __init__(self, case: str):
        self.case = case
        super().__init__(size=N, num_columns=1, tile_size=None, dtypes_in=(np.int32,), dtypes_out=(np.int32,))

    @property
    def kernel_name(self) -> str:
        return f"sh_rows_{self.case.replace('-', '_')}"

    def get_kernel_src(self) -> str:
        t, view, k, e, p = CASES[self.case]
        return _SRC.render(name=self.kernel_name, T=t, K=k, E=e, P=p, blocks=4 * N // np.dtype(view).itemsize // (k * p))


@pytest.mark.parametrize("case", CASES)
def test_load_rows(case: str):
    _, view, k, e, p = CASES[case]
    x = np.random.default_rng(1).integers(-2**31, 2**31, N, dtype=np.int64).astype(np.int32)
    got = LoadRowsOperator(case).run(x).view(view)
    np.testing.assert_array_equal(got, x.view(view).reshape(-1, k, p // e, e).transpose(0, 2, 1, 3).reshape(-1))


_ROWS = JINJA_ENV.from_string(r"""
extern "C"
void {{ name }}(const int32 *__restrict in_, int32 *__restrict out_)
{
    set_rnd(rnd_conv_even);
    const {{ T }} *__restrict in = (const {{ T }} *)in_;
    {{ TO }} *__restrict out = ({{ TO }} *)out_;
    for (int i = 0; i < {{ blocks }}; i++) {
        const {{ T }} *__restrict x = in + {{ NI }} * i;
        al::store(out + {{ NO }} * i, {{ expr }});
    }
}
""")


def _rows(x: np.ndarray, n: int) -> np.ndarray:
    return x.reshape(len(x), -1, n)


def _sum8(x: np.ndarray) -> np.ndarray:
    """Row sums ((0 + 1) + (2 + 3)) + ((4 + 5) + (6 + 7)) on the accumulators' adder."""
    r = _rows(x, 8)
    p = [kmath_sim.add(r[..., 2 * m], r[..., 2 * m + 1]) for m in range(4)]
    return kmath_sim.add(kmath_sim.add(p[0], p[1]), kmath_sim.add(p[2], p[3]))


def _inv_rms(x: np.ndarray, n: int) -> np.ndarray:
    return 1 / np.sqrt(np.abs(x.astype(np.float64)) / n + np.float32(1e-5))


def _inv_rms8(x: np.ndarray) -> np.ndarray:
    """Of 64 values, the sum of lane 3 0: lanes 0 .. 7, the others 0."""
    return np.concatenate([_inv_rms(np.where(np.arange(8) == 3, 0, x[:, :8]), 64), np.zeros((len(x), 8))], 1)


def _zip8_halves(x: np.ndarray) -> np.ndarray:
    """Words a = lanes 0 .. 15, b = 16 .. 31 (bf16 pairs): the low halves interleaved (a0 b0 a1 b1 ..), then the high."""
    lo = np.stack([x[:, 0:16:2], x[:, 16:32:2]], 2).reshape(len(x), 16)
    hi = np.stack([x[:, 1:16:2], x[:, 17:32:2]], 2).reshape(len(x), 16)
    return np.concatenate([lo, hi], 1)


def _pair(helper: str) -> str:
    """The expression of a helper's two 64-lane outputs of 16 values at x, concatenated."""
    return (f"[&] {{ al::vec<bfloat16, 64> a, b; al::{helper}(al::load<16>(x), a, b); "
            "return al::concat(a, b); }()")


ROW_CASES: dict[str, tuple[str, str, int, int, Callable[[np.ndarray], np.ndarray]]] = {
    # id: element type, expression of x, lanes in, lanes out, numpy result per block (blocks, lanes in) -> (blocks, out)
    "row8_max-bf16": ("bfloat16", "al::row8_max(al::load<32>(x))", 32, 32, lambda x: np.repeat(_rows(x, 8).max(2), 8, 1)),
    "row8_max-bf16-16": ("bfloat16", "al::row8_max(al::load<16>(x))", 16, 16,
                         lambda x: np.repeat(_rows(x, 8).max(2), 8, 1)),
    "row8_max-fp32": ("float", "al::row8_max(al::load<32>(x))", 32, 32, lambda x: np.repeat(_rows(x, 8).max(2), 8, 1)),
    "row8_max-fp32-64": ("float", "al::row8_max(al::load<64>(x))", 64, 64,
                         lambda x: np.repeat(_rows(x, 8).max(2), 8, 1)),
    "lanes_max": ("float", "al::lanes_max(al::load<16>(x))", 16, 16, lambda x: np.repeat(x.max(1, keepdims=True), 16, 1)),
    "lanes_max-2": ("float", "al::lanes_max<2>(al::load<16>(x))", 16, 16,
                    lambda x: np.repeat(x[:, :2].max(1, keepdims=True), 16, 1)),
    "lanes_max-8": ("float", "al::lanes_max<8>(al::load<16>(x))", 16, 16,
                    lambda x: np.repeat(x[:, :8].max(1, keepdims=True), 16, 1)),
    "lanes_max-4": ("float", "al::lanes_max<4>(al::load<16>(x))", 16, 16,
                    lambda x: np.repeat(x[:, :4].max(1, keepdims=True), 16, 1)),
    "max-fp32": ("float", "al::max(al::load<64>(x), al::load<64>(x + 64))", 128, 64,
             lambda x: np.maximum(x[:, :64], x[:, 64:])),
    "row8_reduce-max": ("float", "al::row8_reduce<true>(al::load<64>(x))", 64, 8, lambda x: _rows(x, 8).max(2)),
    "row8_reduce-max-bf16": ("bfloat16", "al::row8_reduce<true>(al::load<64>(x))", 64, 8, lambda x: _rows(x, 8).max(2)),
    "row8_first": ("float", "al::row8_first(al::load<64>(x))", 64, 8, lambda x: x[:, ::8]),
    "rep8_t-fp32-16": ("float", "al::rep8_t(al::load<16>(x), 0)", 16, 32, lambda x: np.repeat(x[:, :4], 8, 1)),
    "rep8_t-fp32-16-1": ("float", "al::rep8_t(al::load<16>(x), 1)", 16, 32, lambda x: np.repeat(x[:, 4:8], 8, 1)),
    "rep8_t-fp32": ("float", "al::rep8_t(al::load<8>(x))", 8, 64, lambda x: np.repeat(x, 8, 1)),
    "rep8-fp32": ("float", "al::rep8(al::load<8>(x))", 8, 64, lambda x: np.repeat(x, 8, 1)),
    "rep8-fp32-16-3": ("float", "al::rep8(al::load<16>(x), 3)", 16, 32, lambda x: np.repeat(x[:, 12:], 8, 1)),
    "rep8": ("bfloat16", "al::rep8(al::load<8>(x))", 8, 64, lambda x: np.repeat(x, 8, 1)),
    "rep8-3": ("bfloat16", "al::rep8(al::load<32>(x), 3)", 32, 64, lambda x: np.repeat(x[:, 24:], 8, 1)),
    "rep8_t-2": ("bfloat16", "al::rep8_t(al::load<32>(x), 2)", 32, 64, lambda x: np.repeat(x[:, 16:24], 8, 1)),
    "rep8x2": ("bfloat16", _pair("rep8x2"), 16, 128, lambda x: np.repeat(x, 8, 1)),
    "rep8x2_t": ("bfloat16", _pair("rep8x2_t"), 16, 128, lambda x: np.repeat(x, 8, 1)),
    "rep4-8": ("bfloat16", "al::rep4(al::load<8>(x))", 8, 32, lambda x: np.repeat(x, 4, 1)),
    "rep4-16": ("bfloat16", "al::rep4(al::load<16>(x))", 16, 64, lambda x: np.repeat(x, 4, 1)),
    "zip8_halves": ("bfloat16", "al::zip8_halves(al::load<8>((const uint32 *)x), al::load<8>((const uint32 *)x + 8))",
                    32, 32, _zip8_halves),
    "repeat128-16": ("bfloat16", "al::repeat128<16>(al::load<32>(x), 3)", 32, 16, lambda x: np.tile(x[:, 24:], 2)),
    "repeat128-64": ("bfloat16", "al::repeat128<64>(al::load<32>(x), 2)", 32, 64, lambda x: np.tile(x[:, 16:24], 8)),
    "repeat128-64-16": ("bfloat16", "al::repeat128<64>(al::load<16>(x), 1)", 16, 64, lambda x: np.tile(x[:, 8:], 8)),
    "repeat128-fp32": ("float", "al::repeat128<32>(al::load<64>(x), 13)", 64, 32, lambda x: np.tile(x[:, 52:56], 8)),
    "row8_sum": ("float", "al::row8_sum(al::load<32>(x))", 32, 16, _sum8),
    "row8_reduce-sum": ("float", "al::row8_reduce<false>(al::load<64>(x))", 64, 8, _sum8),
    "row8_inv": ("float", "al::row8_inv(al::row8_sum(al::load<32>(x)))", 32, 32, lambda x: np.repeat(1 / _sum8(x), 8, 1)),
    "inv": ("float", "al::inv(al::abs(al::load<16>(x)))", 16, 16, lambda x: 1 / np.abs(x)),
    "inv_sqrt": ("float", "al::invsqrt(al::abs(al::load<16>(x)))", 16, 16, lambda x: 1 / np.sqrt(np.abs(x))),
    "inv_rms": ("float", "al::inv_rms<64, 16>(al::abs(al::load<16>(x)), 1e-5f)", 16, 16, lambda x: _inv_rms(x, 64)),
    "inv_rms-k": ("float", "al::inv_rms_k<16>(al::abs(al::load<16>(x)), 6, 1e-5f)", 16, 16, lambda x: _inv_rms(x, 64)),
    "inv_rms-48": ("float", "al::inv_rms<48, 16>(al::abs(al::load<16>(x)), 1e-5f)", 16, 16, lambda x: _inv_rms(x, 48)),
    "inv_rms-n": ("float", "al::inv_rms_n<16>(al::abs(al::load<16>(x)), 1.0f / 48, 1e-5f)", 16, 16, lambda x: _inv_rms(x, 48)),
    "inv_rms-8": ("float", "[&] { auto s = al::abs(al::load<16>(x)); s.set(3, 0.0f); return al::inv_rms<64, 8>(s, 1e-5f); }()",
                  16, 16, _inv_rms8),
    "inv_rms-k-8": ("float", "[&] { auto s = al::abs(al::load<16>(x)); s.set(3, 0.0f); return al::inv_rms_k<8>(s, 6, 1e-5f); }()",
                    16, 16, _inv_rms8),
}
TOLERANCE = {"row8_inv": 2.0**-22, "inv": 2.0**-22, "inv_sqrt": 2.0**-22, "inv_rms": 2.0**-22, "inv_rms-k": 2.0**-22,
             "inv_rms-8": 2.0**-22, "inv_rms-k-8": 2.0**-22, "inv_rms-48": 2.0**-15, "inv_rms-n": 2.0**-15}  # (the scalar unit's ULP; / 48: mulff's error too)


class RowsOperator(StreamOperator):
    """The row helper ``ROW_CASES[case]`` on consecutive blocks of a tile."""

    def __init__(self, case: str):
        self.case = case
        super().__init__(size=N, num_columns=1, tile_size=None, dtypes_in=(np.int32,), dtypes_out=(np.int32,))

    @property
    def kernel_name(self) -> str:
        return f"sh_lanes_{self.case.replace('-', '_')}"

    def get_kernel_src(self) -> str:
        t, expr, ni, no, _ = ROW_CASES[self.case]
        words = 2 if t == "bfloat16" else 1  # (elements per int32 word)
        return _ROWS.render(name=self.kernel_name, T=t, TO=t, expr=expr, NI=ni, NO=no, blocks=N * words // max(ni, no))


def _row_data(rng: np.random.Generator, n: int, sums: bool) -> np.ndarray:
    """Rows of 8: random signs over 2^-20 .. 2^20, and rows all negative, all equal, of +-0, tied at their maximum, with
    +-inf (sums: normal values only, the adder flushes denormals and inf - inf has no sum)."""
    x = (rng.standard_normal(n) * np.exp2(rng.integers(-20, 20, n))).astype(np.float32)
    if sums:
        return x
    r = x.reshape(-1, 8)
    kind = rng.integers(0, 6, len(r))
    r[kind == 0] = -np.abs(r[kind == 0])
    r[kind == 1] = r[kind == 1][:, :1]
    r[kind == 2] = np.where(np.arange(8) % 2, np.float32(0.0), np.float32(-0.0))
    tie = np.flatnonzero(kind == 3)
    r[tie, rng.integers(0, 8, len(tie))] = r[tie].max(1)
    inf = np.flatnonzero(kind == 4)
    r[inf, 3] = -np.inf
    r[inf[::2], 5] = np.inf
    return x


@pytest.mark.parametrize("case", ROW_CASES)
def test_rows(case: str):
    t, _, ni, no, ref = ROW_CASES[case]
    sums = "sum" in case or "inv" in case
    x = _row_data(np.random.default_rng(2), 4 * N // 4 * (2 if t == "bfloat16" else 1), sums)
    if t == "bfloat16":
        x = x.astype(bfloat16)
    got = RowsOperator(case).run(x.view(np.int32))
    blocks = len(x) // max(ni, no)
    xs = x[:blocks * ni].astype(np.float32).reshape(blocks, ni)
    out = got.view(bfloat16 if t == "bfloat16" else np.float32)[:blocks * no].astype(np.float32).reshape(blocks, no)
    want = ref(xs)
    if case == "row8_sum":  # (row r's sum in lane 4 r)
        np.testing.assert_array_equal(out[:, ::4].view(np.int32), want.view(np.int32))
    elif case == "row8_reduce-sum":
        np.testing.assert_array_equal(out.view(np.int32), want.view(np.int32))
    elif case in TOLERANCE:
        np.testing.assert_allclose(out, want, rtol=TOLERANCE[case])
    elif "max" in case:  # (by value, so that +0 and -0 compare equal)
        np.testing.assert_array_equal(out, want)
    else:
        np.testing.assert_array_equal(out.view(np.int32), want.astype(np.float32).view(np.int32))
