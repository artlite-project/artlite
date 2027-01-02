"""The kernels' vector headers on the NPU, bit for bit against numpy: vec.h (memory, pieces, casts, broadcasts, number
formats), arith.h (sums, products, compares, selections, shifts, reductions), shuffles.h's slides, rotations, zips and
transposes (its lane helpers: ``test_shuffles.py``), mem.h, fp32.h (compares from the bits, products through hi / lo
parts), lookup.h, intmac.h, panels.h and attn.h's records and stages.
An operator runs as many of a ``GROUPS`` entry's expressions as its output holds, on every block of its input. ``i``
(0, 5, 10, 15 over the blocks) comes from memory: the compiler sees a run-time value where an expression uses it as a
count or a position."""

from collections.abc import Callable
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite.operators import bfp16
from artlite.operators.templating import JINJA_ENV

from . import kmath_sim
from .elementwise import StreamOperator

N = 2048  # int32 words per argument
BLOCKS = 4
BLOCK = 64  # input words of a block: 128 bf16, 64 fp32, 256 int8

_SRC = JINJA_ENV.from_string(r"""
extern "C"
void {{ name }}(const int32 *in_, int32 *out_)  // (no __restrict: each expression does its own loads)
{
    set_rnd(rnd_conv_even);
    set_sat();
    static al::panels<40> t;  // (the panel streams' buffers)
    static al::panels<8> u;
    const {{ T }} *x = (const {{ T }} *)in_;
    for (int b = 0; b < {{ blocks }}; b++) {
        volatile int at = b;
        const int i = 5 * at;
        (void)i;
{% for o, to, expr in exprs %}
        al::store(({{ to }} *)(out_ + {{ step }} * b + {{ o }}), {{ expr }});
{% endfor %}
        x += {{ block }};
    }
    clr_sat();
}
""")


class Case(NamedTuple):
    """An expression of ``x`` (a block's start) and ``i``, its elements' type, and the same in numpy."""

    to: str
    expr: str
    ref: Callable[[np.ndarray, int], np.ndarray]


TYPES = {"bfloat16": bfloat16, "float": np.float32, "int8": np.int8, "uint8": np.uint8, "int16": np.int16,
         "uint16": np.uint16, "int32": np.int32, "uint32": np.uint32}


def _mask(bits: np.ndarray) -> np.ndarray:
    """A mask's word(s) as 4 uint32 lanes."""
    words = np.zeros(4, np.uint32)
    for k, b in enumerate(bits):
        words[k // 32] |= np.uint32(int(b) << (k % 32))
    return words


def _bits(expr: str) -> str:
    """The expression of a mask as 4 uint32 lanes."""
    return (f"[&] {{ const unsigned long long m = ({expr}).bits; auto w = al::zeros<uint32, 4>(); w.set(0, uint32(m)); "
            "w.set(1, uint32(m >> 32)); return w; }()")


def _slides() -> list[Case]:
    out = []
    for n in (16, 32, 64, 128):
        a = f"al::load<{n}>(x)"
        for s in (1, 7, n // 2, n - 1, "i", f"i * {n // 16}"):
            at = (lambda i, s=s, n=n: i if s == "i" else i * (n // 16) if isinstance(s, str) else s)
            out += [Case("bfloat16", f"al::rotate_down({a}, {s})", lambda x, i, n=n, at=at: np.roll(x[:n], -at(i))),
                    Case("bfloat16", f"al::rotate_up({a}, {s})", lambda x, i, n=n, at=at: np.roll(x[:n], at(i)))]
            if n < 128:
                two = f"{a}, al::load<{n}>(x + {n}), {s}"
                out += [Case("bfloat16", f"al::slide_down({two})", lambda x, i, n=n, at=at: x[at(i):at(i) + n]),
                        Case("bfloat16", f"al::slide_up({two})",
                             lambda x, i, n=n, at=at: np.concatenate([x[2 * n - at(i):2 * n], x[:n - at(i)]]))]
    for t, n in (("float", 16), ("float", 32), ("int32", 16), ("int8", 64), ("uint8", 64), ("int16", 32), ("uint16", 16)):
        a, b = f"al::load<{n}>((const {t} *)x)", f"al::load<{n}>((const {t} *)x + {n})"
        for s, at in (("9", lambda i: 9), ("i", lambda i: i), (f"(i & 1) * {n}", lambda i, n=n: (i & 1) * n)):
            def below(x: np.ndarray, i: int, t: str = t, n: int = n, at: Callable[[int], int] = at) -> np.ndarray:
                return x.view(TYPES[t])[at(i):at(i) + n]

            def above(x: np.ndarray, i: int, t: str = t, n: int = n, at: Callable[[int], int] = at) -> np.ndarray:
                v = x.view(TYPES[t])
                return np.concatenate([v[2 * n - at(i):2 * n], v[:n - at(i)]])

            out += [Case(t, f"al::slide_down({a}, {b}, {s})", below), Case(t, f"al::slide_up({a}, {b}, {s})", above),
                    Case(t, f"al::rotate_down({a}, {s})", lambda x, i, t=t, n=n, at=at: np.roll(x.view(TYPES[t])[:n], -at(i)))]
    out.append(Case("bfloat16", "al::slide_down(al::load<64>(x), al::load<64>(x + 64), 32 + (i & 1) * 32)",
                    lambda x, i: x[32 + (i & 1) * 32:][:64]))
    for n in (32, 64):  # (one vector: the half whose lanes are defined)
        h = n // 2
        out += [Case("bfloat16", f"al::extract<{h}>(al::slide_down(al::load<{n}>(x), i), 0)", lambda x, i, h=h: x[i:i + h]),
                Case("bfloat16", f"al::extract<{h}>(al::slide_up(al::load<{n}>(x), i), 1)",
                     lambda x, i, h=h: x[h - i:2 * h - i])]
    return out


def _pieces() -> list[Case]:
    out = []
    for n, m in ((32, 8), (32, 16), (64, 8), (64, 32), (128, 16), (128, 32), (128, 64)):
        for at in (0, n // m - 1, f"i & {n // m - 1}"):
            pos = (lambda i, at=at, n=n, m=m: i & (n // m - 1) if isinstance(at, str) else at)
            out.append(Case("bfloat16", f"al::extract<{m}>(al::load<{n}>(x), {at})",
                            lambda x, i, m=m, pos=pos: x[pos(i) * m:(pos(i) + 1) * m]))
            if n <= 64:
                def put(x: np.ndarray, i: int, n: int = n, m: int = m, pos: Callable[[int], int] = pos) -> np.ndarray:
                    y = x[:n].copy()
                    y[pos(i) * m:(pos(i) + 1) * m] = x[64:64 + m]
                    return y

                out.append(Case("bfloat16", f"[&] {{ auto v = al::load<{n}>(x); v.insert({at}, al::load<{m}>(x + 64)); "
                                "return v; }()", put))
    for k, m in ((1, 8), (1, 16), (2, 8), (4, 8), (8, 8), (2, 16), (4, 16), (2, 32), (4, 32)):
        args = ", ".join(f"al::load<{m}>(x + {m * (k - 1 - j)})" for j in range(k))
        out.append(Case("bfloat16", f"al::concat({args})",
                        lambda x, i, k=k, m=m: np.concatenate([x[m * (k - 1 - j):m * (k - j)] for j in range(k)])))
    for n in (16, 32, 64):
        def setone(x: np.ndarray, i: int, n: int = n) -> np.ndarray:
            y = x[:n].copy()
            y[3 * i % n] = x[n + i]
            return y

        out.append(Case("bfloat16", f"[&] {{ auto v = al::load<{n}>(x); v.set(3 * i % {n}, al::load<{n}>(x + {n})[i]); "
                        "return v; }()", setone))
    for n in (16, 64, 128):
        out.append(Case("bfloat16", f"al::repeat<{n}>(al::load<8>(x))", lambda x, i, n=n: np.tile(x[:8], n // 8)))
        out.append(Case("bfloat16", f"al::repeat128<{n}>(al::load<32>(x), i & 3)",
                        lambda x, i, n=n: np.tile(x[8 * (i & 3):8 * (i & 3) + 8], n // 8)))
    for t, m, n in (("bfloat16", 16, 32), ("bfloat16", 16, 64), ("bfloat16", 32, 64), ("float", 8, 64), ("float", 16, 32),
                    ("float", 16, 64)):
        out.append(Case(t, f"al::repeat<{n}>(al::load<{m}>((const {t} *)x))",
                        lambda x, i, t=t, m=m, n=n: np.tile(x.view(TYPES[t])[:m], n // m)))
    for t, n in (("float", 8), ("float", 16), ("int32", 32), ("bfloat16", 64)):  # (lanes of any register, read and written)
        def lane(x: np.ndarray, i: int, t: str = t, n: int = n) -> np.ndarray:
            y = x.view(TYPES[t])[:n].copy()
            y[7 * i % n] = x.view(TYPES[t])[n + 9 * i % n]
            return y

        v = f"al::load<{n}>((const {t} *)x)"
        out.append(Case(t, f"[&] {{ auto v = {v}; v.set(7 * i % {n}, al::load<{n}>((const {t} *)x + {n})[9 * i % {n}]); "
                        "return v; }()", lane))
    for at in ("1", "i & 1"):
        def half(x: np.ndarray, i: int, at: str = at) -> np.ndarray:
            y, k = x.view(np.float32)[:8].copy(), 1 if at == "1" else i & 1
            y[4 * k:4 * k + 4] = x.view(np.float32)[8:12]
            return y

        out.append(Case("float", f"[&] {{ auto v = al::load<8>((const float *)x); v.insert({at}, al::load<4>((const float *)x + 8)); "
                        "return v; }()", half))
    return out


def _zips() -> list[Case]:
    out = []
    for n in (16, 32, 64):
        a, b = f"al::load<{n}>(x)", f"al::load<{n}>(x + {n})"
        for s in (1, 2, 4, 8, 16):
            if s > n // 2:
                continue

            def zipped(x: np.ndarray, i: int, n: int = n, s: int = s) -> np.ndarray:
                return np.stack([x[:n].reshape(-1, s), x[n:2 * n].reshape(-1, s)], 1).reshape(-1)

            def unzipped(x: np.ndarray, i: int, n: int = n, s: int = s) -> np.ndarray:
                r = x[:2 * n].reshape(-1, 2, s)
                return np.concatenate([r[:, 0].reshape(-1), r[:, 1].reshape(-1)])

            for fn, ref in (("zip", zipped), ("unzip", unzipped)):
                out.append(Case("bfloat16", f"[&] {{ const auto [p, q] = al::{fn}<{s}>({a}, {b}); "
                                "return al::concat(p, q); }()", ref))
            out.append(Case("bfloat16", f"al::concat(al::evens<{s}>({a}), al::odds<{s}>({a}))",
                            lambda x, i, n=n, s=s: np.concatenate([x[:n].reshape(-1, 2, s)[:, 0].reshape(-1),
                                                                   x[:n].reshape(-1, 2, s)[:, 1].reshape(-1)])))

    for n in (32, 64, 128):
        a = f"al::load<{n}>((const uint8 *)x)"
        out.append(Case("uint8", f"al::concat(al::evens({a}), al::odds({a}))",
                        lambda x, i, n=n: np.concatenate([x.view(np.uint8)[:n:2], x.view(np.uint8)[1:n:2]])))

    def zip_bytes(x: np.ndarray, i: int) -> np.ndarray:
        b = x.view(np.uint8)
        return (b[:64] | b[64:128].astype(np.uint16) << 8).view(bfloat16)

    out.append(Case("bfloat16", "al::zip_b16(al::load<64>((const uint8 *)x), al::load<64>((const uint8 *)x + 64))",
                    zip_bytes))
    for ii in (0, 1):
        words = (lambda x, i, ii=ii: x.view(np.uint32)[ii:32:2].copy().view(np.uint8))
        out += [Case("uint8", f"al::unzip_words((const uint8_t *)x, {ii})", words),
                Case("uint8", f"al::unzip_nibbles((const uint8_t *)x, {ii})",
                     lambda x, i, words=words: np.stack([words(x, i) & 15, words(x, i) >> 4], 1).reshape(-1))]
    for r, a in ((16, 0), (16, 5), (13, 0), (13, 7)):
        out.append(Case("bfloat16", f"al::join_rows<{r}, {a}>(al::load<16>(x), al::load<16>(x + 16))",
                        lambda x, i, r=r, a=a: np.concatenate([x[a:r], x[16:32 - (r - a)]])))
        for t in ("float", "uint32"):
            out.append(Case(t, f"al::join_rows<{r}, {a}>(al::load<16>((const {t} *)x), al::load<16>((const {t} *)x + 16))",
                            lambda x, i, t=t, r=r, a=a: np.concatenate([x.view(TYPES[t])[a:r], x.view(TYPES[t])[16:32 - (r - a)]])))
    out.append(Case("uint32", "al::broadcast<uint32, 4>(al::row8_mask((i & 1) * 4, 0, 6))",
                    lambda x, i: np.full(4, sum(0xFF << 8 * k for k in range(4) if (i & 1) * 4 + k < 6), np.uint32)))
    # (rows i % 8 .. + 3 of 3 .. 3 + i % 7: none, clipped at either end, past the end)
    out.append(Case("uint32", "al::broadcast<uint32, 4>(al::row8_mask(i % 8, 3, 3 + i % 7))",
                    lambda x, i: np.full(4, sum(0xFF << 8 * k for k in range(4) if 3 <= i % 8 + k < 3 + i % 7), np.uint32)))
    for r, c in ((2, 16), (4, 8), (8, 4), (16, 2), (8, 8), (4, 16), (16, 4)):
        out.append(Case("bfloat16", f"al::transpose<{r}, {c}>(al::load<{r * c}>(x))",
                        lambda x, i, r=r, c=c: x[:r * c].reshape(r, c).T.reshape(-1)))
    for r, c in ((2, 8), (4, 4), (8, 2), (4, 8), (8, 4), (8, 8)):
        out.append(Case("int32", f"al::transpose<{r}, {c}>(al::load<{r * c}>((const int32 *)x))",
                        lambda x, i, r=r, c=c: x.view(np.int32)[:r * c].reshape(r, c).T.reshape(-1)))
    out.append(Case("bfloat16", "[&] { alignas(64) bfloat16 t[64]; al::store_rows<2>(t, al::load<32>(x), 32); "
                    "al::store_rows<2>(t + 16, al::load<32>(x + 32), 32); return al::load<64>(t); }()",
                    lambda x, i: x[:64].reshape(2, 2, 16).transpose(1, 0, 2).reshape(-1)))
    out.append(Case("bfloat16", "[&] { alignas(64) bfloat16 t[64]; al::store_rows<4>(t, al::load<32>(x), 16); "
                    "al::store_rows<4>(t + 8, al::load<32>(x + 32), 16); return al::load<64>(t); }()",
                    lambda x, i: x[:64].reshape(2, 4, 8).transpose(1, 0, 2).reshape(-1)))
    return out


def _integers(t: str) -> list[Case]:
    dt = np.dtype(TYPES[t])
    bits = 8 * dt.itemsize
    wrap = (lambda v, dt=dt, bits=bits: (v & ((1 << bits) - 1)).astype(f"uint{bits}").view(dt))
    out = []
    for n in (512 // bits // 2, 512 // bits, 1024 // bits):
        a, b = f"al::load<{n}>(x)", f"al::load<{n}>(x + {n})"

        def pair(f: Callable[[np.ndarray, np.ndarray], np.ndarray], n: int = n) -> Callable[[np.ndarray, int], np.ndarray]:
            return lambda x, i: f(x[:n].astype(np.int64), x[n:2 * n].astype(np.int64))

        out += [Case(t, f"al::add({a}, {b})", pair(lambda u, v: wrap(u + v))), Case(t, f"al::sub({a}, {b})", pair(lambda u, v: wrap(u - v))),
                Case(t, f"al::max({a}, {b})", pair(lambda u, v: np.maximum(u, v).astype(dt))),
                Case(t, f"al::min({a}, {t}(5))", pair(lambda u, v: np.minimum(u, 5).astype(dt))),
                Case(t, f"al::bit_and({a}, {b})", pair(lambda u, v: wrap(u & v))),
                Case(t, f"al::bit_or({a}, 0x55)", pair(lambda u, v: wrap(u | 0x55))),
                Case(t, f"al::bit_xor({a}, {b})", pair(lambda u, v: wrap(u ^ v)))]
        if n <= 64:
            out += [Case(t, f"al::select({a}, {b}, al::lt({a}, {b}))", pair(lambda u, v: np.where(u < v, v, u).astype(dt))),
                    Case("uint32", _bits(f"al::lt({a}, {b})"), pair(lambda u, v: _mask(u < v))),
                    Case("uint32", _bits(f"al::ge({a}, {b})"), pair(lambda u, v: _mask(u >= v))),
                    Case("uint32", _bits(f"~al::eq({a}, {t}(3))"), pair(lambda u, v: _mask(u != 3)))]
            # (one lane changed: all lanes equal and none different, then neither)
            k = f"{n - 1} - i % {n}"
            out.append(Case("uint32", f"[&] {{ const auto a = {a}; auto c = a; c.set({k}, {t}(a[{k}] ^ 1)); "
                            "const auto e = al::eq(a, a), d = al::eq(a, c); return al::broadcast<uint32, 4>(uint32(e.all()) | d.all() << 1 "
                            "| d.none() << 2 | (~e).none() << 3); }()",
                            lambda x, i: np.full(4, 9, np.uint32)))
        if n >= 32 or bits == 32:
            out += [Case(t, f"al::shr({a}, 3)", pair(lambda u, v: (u >> 3).astype(dt))),
                    Case(t, f"al::shr({a}, i & 7)", lambda x, i, n=n: x[:n] >> (i & 7)),
                    Case(t, f"al::shl(al::bit_and({a}, 7), 2)", pair(lambda u, v: wrap((u & 7) << 2))),
                    Case(t, f"[&] {{ clr_sat(); const auto r = al::shl({a}, 7); set_sat(); return r; }}()",
                         pair(lambda u, v: wrap(u << 7)))]
        if t == "int32":
            out.append(Case(t, f"al::broadcast<{t}, {n}>(al::reduce_add({a}))", pair(lambda u, v, n=n: wrap(np.full(n, u.sum())))))
        # (one largest lane, a place at run time)
        out.append(Case(t, f"[&] {{ auto v = al::bit_and({a}, {t}(0x3F)); v.set((i * {n // 16 or 1} + {n - 1}) % {n}, {t}(100)); "
                        f"return al::broadcast<{t}, {n}>(al::reduce_max(v)); }}()", lambda x, i, n=n: np.full(n, 100, dt)))
        out.append(Case(t, f"al::broadcast<{t}, {n}>(al::reduce_max({a}))", pair(lambda u, v, n=n: np.full(n, u.max()).astype(dt))))
        if n * bits == 512:
            out += [Case(t, f"al::addsub({a}, {b}, al::lt({a}, {b}))", pair(lambda u, v: wrap(np.where(u < v, u - v, u + v)))),
                    Case(t, f"al::neg({a}, al::lt({b}, {t}(7)))", pair(lambda u, v: wrap(np.where(v < 7, -u, u))))]
    return out


def _tables() -> list[Case]:
    """Lookups in the block itself (4 lines of 64 bytes), nibbles and masks."""
    out = []
    at = "al::add(al::bit_and(al::load<%d>((const int32 *)x + 16), 0xFF), int32(intptr_t(x)))"
    for bits in (16, 32, 64):
        for n in (8, 16, 32):
            def look(x: np.ndarray, i: int, bits: int = bits, n: int = n) -> np.ndarray:
                a, size = x.view(np.int32)[16:16 + n] & 0xFF, bits // 8
                out = np.zeros((n, 8), np.int8)
                for k in range(n):
                    half = x[(a[k] & ~63) + 32 * (k % 2):][:32]  # (the lane's parity picks the line's half)
                    entry = half[(a[k] & 63) // (2 * size) * size:][:8]
                    out[k, :entry.size] = entry
                return out.reshape(-1)

            out.append(Case("int8", f"al::lookup<{bits}, int8>(al::vec<int32, {n}>({at % n}))", look))
    out.append(Case("int32", "al::sub(al::table_bases(x, x + 64, 4), int32(intptr_t(x)))",
                    lambda x, i: np.array([(64 if k % 4 >= 2 else 0) - 4 for k in range(16)], np.int32)))
    for n in (32, 64, 128):
        for t, half in (("uint4", lambda v: v), ("int4", lambda v: ((v ^ 8) - 8).astype(np.int8).view(np.uint8))):
            out.append(Case("uint8", f"al::cast<uint8>(al::load_nibbles<{n}, {t}>(x))", lambda x, i, n=n, half=half:
                            half(np.stack([x.view(np.uint8)[:n // 2] & 15, x.view(np.uint8)[:n // 2] >> 4], 1).reshape(-1))))
    for k in range(8):
        out.append(Case("uint32", _bits(f"al::mask64(al::load<16>((const int32 *)x), {k})"),
                        lambda x, i, k=k: np.concatenate([x.view(np.uint32)[2 * k:2 * k + 2], np.zeros(2, np.uint32)])))
    return out


def _conversions() -> list[Case]:
    def fixed(t: str, n: int, shift: int) -> Callable[[np.ndarray, int], np.ndarray]:
        return lambda x, i: (x.view(TYPES[t])[:n].astype(np.float64) * 2.0**-shift).astype(np.float32).astype(bfloat16)

    out = []
    for t in ("int8", "uint8", "int16", "uint16"):
        p = f"(const {t} *)x"
        out += [Case("bfloat16", f"al::to_bf16(al::load<{n}>({p}), {s})", fixed(t, n, s)) for n in (32, 64) for s in (0, 5)]
        wide = ("" if t[0] == "i" else "u") + f"int{2 * int(t.lstrip('uint'))}"
        out += [Case(wide, f"al::unpack(al::load<{n}>({p}))", lambda x, i, t=t, n=n, wide=wide: x.view(TYPES[t])[:n].astype(TYPES[wide]))
                for n in (16, 32, 64) if n * 2 * np.dtype(TYPES[t]).itemsize <= 256]
        for n in (32, 64):
            out.append(Case("int32", f"al::srs<int32>(al::ups(al::load<{n}>({p}), 3))",
                            lambda x, i, t=t, n=n: x.view(TYPES[t])[:n].astype(np.int32) << 3))
    for t, lo, hi in (("int8", -128, 127), ("uint8", 0, 255), ("int16", -32768, 32767), ("uint16", 0, 65535)):
        out.append(Case(t, f"al::srs<{t}>(al::ups(al::load<32>((const int16 *)x), 2), 4)", lambda x, i, t=t, lo=lo, hi=hi:
                        np.clip(np.rint(x.view(np.int16)[:32] / 4), lo, hi).astype(TYPES[t])))
    for t, lo, hi in (("int16", -32768, 32767), ("uint16", 0, 65535)):
        out.append(Case(t, f"al::srs<{t}>(al::ups(al::load<16>((const int16 *)x), 4), 3)", lambda x, i, t=t, lo=lo, hi=hi:
                        np.clip(x.view(np.int16)[:16].astype(np.int32) * 2, lo, hi).astype(TYPES[t])))
    for t, shift in (("int8", 24), ("uint8", 24), ("int16", 16), ("uint16", 16)):
        for src, by in (("int16", 2), ("int32", shift)):
            def rounded(x: np.ndarray, i: int, t: str = t, src: str = src, by: int = by) -> np.ndarray:
                info = np.iinfo(t)
                return np.clip(np.rint(x.view(TYPES[src])[:64] * 2.0**-by), info.min, info.max).astype(TYPES[t])

            up, down = (2, 4) if src == "int16" else (0, by)
            out.append(Case(t, f"al::srs<{t}>(al::ups(al::load<64>((const {src} *)x), {up}), {down})", rounded))
    for t, n in (("int8", 16), ("uint8", 16), ("int16", 8), ("uint16", 8)):  # (narrower than any conversion's register)
        def down(x: np.ndarray, i: int, t: str = t, n: int = n) -> np.ndarray:
            info = np.iinfo(t)
            return np.clip(np.rint(x.view(TYPES[t])[:n] / 2), info.min, info.max).astype(TYPES[t])

        out += [Case("int32", f"al::srs<int32>(al::ups(al::load<{n}>((const {t} *)x), 3))",
                     lambda x, i, t=t, n=n: x.view(TYPES[t])[:n].astype(np.int32) << 3),
                Case(t, f"al::srs<{t}>(al::ups(al::load<{n}>((const {t} *)x), 2), 3)", down)]
    out += [Case("int32", "al::srs<int32>(al::ups(al::load<8>((const int32 *)x)))", lambda x, i: x.view(np.int32)[:8]),
            Case("int32", "al::srs<int32>(al::ups(al::load<16>((const int32 *)x)))", lambda x, i: x.view(np.int32)[:16]),
            Case("int32", "al::srs<int32>(al::extract<16>(al::ups(al::load<32>((const int32 *)x)), 1))",
                 lambda x, i: x.view(np.int32)[16:32])]
    for n, v in ((16, "al::extract<16>(al::to_bf16(al::load<32>({x}), 3), 1)"), (32, "al::to_bf16(al::load<32>({x}), 3)"),
                 (64, "al::to_bf16(al::load<64>({x}), 3)")):  # (eighths)
        for s in (0, 2, 5):
            out.append(Case("int32", f"al::to_int32({v.format(x='(const int8 *)x')}, {s})", lambda x, i, n=n, s=s:
                            np.floor(x.view(np.int8)[16 if n == 16 else 0:][:n] * 2.0**(s - 3)).astype(np.int32)))
    for n in (64, 32):
        size = 8 if n == 64 else 16
        for a, b in ((f"int{size}", f"int{size}"), (f"uint{size}", f"uint{size}"), (f"int{size}", f"uint{size}"),
                     (f"uint{size}", f"int{size}")):
            def product(x: np.ndarray, i: int, a: str = a, b: str = b, n: int = n) -> np.ndarray:
                u, v = x.view(TYPES[a])[:n].astype(np.int64), x.view(TYPES[b])[n:2 * n].astype(np.int64)
                return ((u * v + u * v + u) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)

            u, v = f"al::load<{n}>((const {a} *)x)", f"al::load<{n}>((const {b} *)x + {n})"
            out.append(Case("int32", f"al::srs<int32>(al::mac(al::mac(al::ups({u}), {u}, {v}), {u}, {v}))", product))

            def rest(x: np.ndarray, i: int, a: str = a, b: str = b, n: int = n) -> np.ndarray:
                u, v = x.view(TYPES[a])[:n].astype(np.int64), x.view(TYPES[b])[n:2 * n].astype(np.int64)
                return ((u - u * v) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)

            out.append(Case("int32", f"al::srs<int32>(al::msc(al::ups({u}), {u}, {v}))", rest))

            def times(x: np.ndarray, i: int, a: str = a, b: str = b, n: int = n) -> np.ndarray:
                return (x.view(TYPES[a])[:n].astype(np.int64) * x.view(TYPES[b])[n:2 * n]).astype(np.uint32).view(np.int32)

            out += [Case("int32", f"al::srs<int32>(al::mul({u}, {v}))", times),
                    Case("int32", f"al::srs<int32>(al::mac(al::mul({u}, {b}(3)), {u}, {b}(5)))",
                         lambda x, i, a=a, n=n: x.view(TYPES[a])[:n].astype(np.int32) * 8)]
    out += [Case("int32", "al::iota<int32, 16>()", lambda x, i: np.arange(16, dtype=np.int32)),
            Case("int16", "al::iota<int16, 32>()", lambda x, i: np.arange(32, dtype=np.int16))]
    return out


def _f32(v: np.ndarray) -> np.ndarray:
    """fp32 values, their zeros +0."""
    return np.asarray(v, np.float32) + np.float32(0)


def _fine(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """u + v / 256: fp32 values of more bits than a bf16 or a panel's row holds."""
    return _f32(u) + _f32(v) / 256


def _floats() -> list[Case]:
    """bf16 blocks of small integers and signed zeros: sums and products are exact, and a zero they give is +0."""
    f = _f32

    def halved(w: np.ndarray) -> np.ndarray:
        while w.size > 1:  # (rounded to bf16 at each step)
            w = (f(w[:w.size // 2]) + f(w[w.size // 2:])).astype(bfloat16)
        return w

    key = (lambda v: np.where(v.view(np.int16) < 0, -(v.view(np.int16).astype(np.int32) & 0x7FFF) - 1, v.view(np.int16)))
    out = []
    for n in (16, 32, 64):
        a, b = f"al::load<{n}>(x)", f"al::load<{n}>(x + {n})"

        def pair(g: Callable[[np.ndarray, np.ndarray], np.ndarray], n: int = n) -> Callable[[np.ndarray, int], np.ndarray]:
            return lambda x, i: g(x[:n], x[n:2 * n])

        out += [Case("float", f"al::to_f32(al::mul({a}, {b}))", pair(lambda u, v: f(f(u) * f(v)))),
                Case("float", f"al::to_f32(al::negmul({a}, {b}))", pair(lambda u, v: f(-(f(u) * f(v))))),
                Case("float", f"al::to_f32(al::mac(al::to_acc({b}), {a}, {b}))", pair(lambda u, v: f(u) * f(v) + f(v))),
                Case("float", f"al::to_f32(al::msc(al::to_acc({b}), {a}, 3.0f))", pair(lambda u, v: f(f(v) - f(u) * 3))),
                Case("float", f"al::to_f32(al::add(al::mul({a}, {a}), {b}))", pair(lambda u, v: f(u) * f(u) + f(v))),
                Case("bfloat16", f"al::add({a}, {b})", pair(lambda u, v: (f(u) + f(v)).astype(bfloat16))),
                Case("bfloat16", f"al::max({a}, {b})", pair(lambda u, v: np.where(key(u) < key(v), v, u))),
                Case("bfloat16", f"al::min({a}, 2.0f)", pair(lambda u, v: np.where(f(u) < 2, u, bfloat16(2)))),
                Case("bfloat16", f"al::abs({a})", pair(lambda u, v: np.abs(u))),
                Case("bfloat16", f"al::neg({a})", pair(lambda u, v: -u)),
                Case("uint32", _bits(f"al::lt({a}, {b})"), pair(lambda u, v: _mask(key(u) < key(v)))),
                Case("uint32", _bits(f"al::ge({a}, -0.0f)"), pair(lambda u, v: _mask(f(u) >= 0))),
                Case("bfloat16", f"al::broadcast<bfloat16, {n}>(al::reduce_add(al::to_bf16(al::mac(al::to_acc({a}), {b}, "
                     "bfloat16(0x1p-8f)))))", pair(lambda u, v, n=n: np.repeat(halved(_fine(u, v).astype(bfloat16)), n))),
                Case("bfloat16", f"al::sub({a}, {b})", pair(lambda u, v: (f(u) - f(v)).astype(bfloat16))),
                Case("bfloat16", f"al::select({a}, {b}, al::lt({a}, {b}))",
                     pair(lambda u, v: np.where(key(u) < key(v), v, u))),
                Case("float", f"al::to_f32(al::mac_square(al::mul_square({a}), {b}))",
                     pair(lambda u, v: f(u) * f(u) + f(v) * f(v))),
                Case("bfloat16", f"al::broadcast<bfloat16, {n}>(al::reduce_max({a}))",
                     pair(lambda u, v, n=n: np.full(n, u[np.argmax(key(u))]))),
                Case("float", f"al::add(al::to_f32({a}), al::to_f32({b}))", pair(lambda u, v: f(f(u) + f(v)))),
                Case("float", f"al::sub(al::to_f32({a}), 3.0f)", pair(lambda u, v: f(f(u) - 3))),
                Case("bfloat16", f"al::pair_sums({a}, {b})", pair(lambda u, v: np.concatenate(
                    [f(u[0::2]) + f(u[1::2]), f(v[0::2]) + f(v[1::2])]).astype(bfloat16))),
                Case("bfloat16", f"[&] {{ auto v = {a}; v.set((i * {n // 16} + {n - 1}) % {n}, bfloat16(7.0f)); "
                     f"return al::broadcast<bfloat16, {n}>(al::reduce_max(v)); }}()", lambda x, i, n=n: np.full(n, 7, bfloat16))]
        # fp32 through bf16 hi / lo parts, u + v / 256 and v + u / 256 for values that need both (every product and sum exact)
        u, v = (f"al::to_f32(al::mac(al::to_acc({p}), {q}, bfloat16(0x1p-8f)))" for p, q in ((a, b), (b, a)))

        def parts(g: Callable[..., np.ndarray], n: int = n) -> Callable[[np.ndarray, int], np.ndarray]:
            """g(uh, ul, vh, vl) in fp64."""
            return lambda x, i: f(g(*(h.astype(np.float64) for w in (_fine(x[:n], x[n:2 * n]), _fine(x[n:2 * n], x[:n]))
                                      for h in kmath_sim.split(w))))

        hilo = parts(lambda uh, ul, vh, vl: np.concatenate([uh, ul]))
        out += [Case("float", f"al::mulff({u}, {v})", parts(lambda uh, ul, vh, vl: uh * vh + uh * vl + ul * vh)),
                Case("float", f"al::to_f32(al::macff(al::to_acc({b}), {u}, {v}))",
                     lambda x, i, n=n: f(x[n:2 * n]) + parts(lambda uh, ul, vh, vl: uh * vh + uh * vl + ul * vh, n)(x, i)),
                Case("float", f"[&] {{ al::vec<bfloat16, {n}> h, l; al::split2({v}, h, l); return al::mulff({u}, h, l); }}()",
                     parts(lambda uh, ul, vh, vl: uh * vh + uh * vl + ul * vh)),
                Case("float", f"al::mulff({u}, 1.50390625f)", parts(lambda uh, ul, vh, vl: uh * 1.5 + uh * 2.0**-8 + ul * 1.5)),
                Case("float", f"al::to_f32(al::mulc({u}, {b}))", lambda x, i, n=n: f(_fine(x[:n], x[n:2 * n]) * f(x[n:2 * n]))),
                Case("float", f"al::mul_hilo<1.5f, 0.01171875f>({u})",
                     parts(lambda uh, ul, vh, vl: uh * 1.5 + ul * 1.5 + uh * 3 / 256)),
                Case("float", f"[&] {{ al::acc<{n}> p, q; al::rot2({u}, {v}, {u}, {v}, p, q); return al::to_f32(p); }}()",
                     parts(lambda uh, ul, vh, vl: uh * uh + 2 * uh * ul - vh * vh - 2 * vh * vl)),
                Case("float", f"[&] {{ al::acc<{n}> p, q; al::rot2({u}, {v}, {u}, al::neg_abs({v}), p, q); "
                     "return al::to_f32(q); }()",
                     lambda x, i, n=n: parts(lambda uh, ul, vh, vl: np.where(vh < 0, 1, -1) * (uh * vh + uh * vl + ul * vh)
                                             + vh * uh + vh * ul + vl * uh, n)(x, i))]
        if n < 64:
            out += [Case("float", f"[&] {{ al::vec<bfloat16, {n}> h, l; al::{split}, h, l); "
                         "return al::concat(al::to_f32(h), al::to_f32(l)); }()", hilo)
                    for split in (f"split2({u}", f"split2_msc(al::to_acc({u})")]
    # accumulator pieces, fp32 sums of accumulators, masks combined
    a, b = "al::load<64>(x)", "al::load<64>(x + 64)"
    m = f"al::mul({a}, {b})"

    def on(g: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray, int], np.ndarray]:
        return lambda x, i: g(f(f(x[:64]) * f(x[64:128])))

    out += [Case("float", f"al::to_f32(al::concat(al::extract<32>({m}, 1), al::extract<32>({m}, 0)))",
                 on(lambda p: np.roll(p, 32))),
            Case("float", f"al::to_f32(al::extract<8>({m}, 5))", on(lambda p: p[40:48])),
            Case("float", f"al::to_f32(al::extract<16>(al::grow<64>(al::extract<16>({m}, 3)), 0))",
                 on(lambda p: p[48:64])),
            Case("float", f"al::to_f32(al::sub(al::add(al::zeros<accfloat, 64>(), 2.0f), {m}))",
                 on(lambda p: f(2 - p))),
            Case("float", "[&] { static al::norm_state<8> st; for (int t = 0; t < 8; t++) "
                 "al::store(st.ss + 32 * t, al::to_f32(al::slide_down(al::load<32>(x), al::load<32>(x + 32), 4 * t))); "
                 "return al::extract<8>(al::norm_sums(&st), 0); }()",
                 lambda x, i: np.array([f(x[4 * t:4 * t + 32]).sum() for t in range(8)], np.float32)),
            Case("uint32", _bits(f"al::lt({a}, {b}) | al::ge({a}, 0.0f) & ~al::lt({b}, 2.0f)"),
                 lambda x, i: _mask((key(x[:64]) < key(x[64:128])) | ((key(x[:64]) >= 0) & ~(f(x[64:128]) < 2))))]
    return out


def _intmac() -> list[Case]:
    """``row_scales`` of 16 bf16 d of 8 significant bits against bytes v (d v of rows 0 .. 7, then 8 .. 15), and the
    fp32 / int32 differences."""
    def scaled(r: int) -> Callable[[np.ndarray, int], np.ndarray]:
        return lambda x, i: _f32((_f32(x[r:r + 8]) + np.float32(0.4296875)).astype(bfloat16).astype(np.float32)[:, None]
                                 * (x.view(np.uint8)[64:128] + np.uint8(0x5B)).reshape(8, 8)).reshape(-1)

    def above1(r: int) -> Callable[[np.ndarray, int], np.ndarray]:
        return lambda x, i: (1 + _f32(x[r:r + 8])[:, None] * (x.view(np.uint8)[64:128] + np.uint8(0x5B)).reshape(8, 8)).reshape(-1)

    setup = ("[&] {{ al::iacc<64> M; al::vec<uint8, 64> s0, s1; al::row_scales({d}, M, s0, s1); "
             "const al::vec<uint8, 64> v = al::add(al::load<64>((const uint8 *)x + 64), uint8(0x5B)); ")
    head, whole = (setup.format(d=d) for d in ("al::add(al::load<16>(x), bfloat16(0.4296875f))", "al::load<16>(x)"))
    low = "al::sub(al::cast<accfloat>(al::mac(M, v, s0)), al::cast<accfloat>(M))"
    high = "al::sub(al::cast<accfloat>(al::mac_up16(M, v, s1)), al::up16_sub(M, al::zeros<accfloat, 64>()))"
    xx, yy = "al::to_acc(al::load<64>(x))", "al::ups(al::cast<int16>(al::load<64>(x + 64)))"
    return [Case("float", head + f"return al::to_f32({low}); }}()", scaled(0)),
            Case("float", head + f"return al::to_f32({high}); }}()", scaled(8)),
            # (whole d, zeros among them: their products are far below the 1's last bit)
            Case("float", whole + f"return al::to_f32(al::add({low}, 1.0f)); }}()", above1(0)),
            Case("float", whole + f"return al::to_f32(al::add({high}, 1.0f)); }}()", above1(8)),
            Case("float", f"al::to_f32(al::sub_up16({xx}, {yy}))", lambda x, i: _f32(x[:64]) - _f32(x[64:128])),
            Case("float", f"al::to_f32(al::up16_sub({yy}, {xx}))", lambda x, i: _f32(x[64:128]) - _f32(x[:64]))]


def _panels() -> list[Case]:
    """8 x 8 panels: products with +- the identity (the transpose of the other factor), addmac / mac2, the streams and
    copies, and the hi / lo splits of values of more bits than one panel holds, added back."""
    f = _f32
    t = (lambda v: f(v[:64]).reshape(8, 8).T.reshape(-1))
    a, b = "al::load<64>(x)", "al::load<64>(x + 64)"
    fine = f"al::mac(al::to_acc({a}), {b}, bfloat16(0x1p-8f))"  # x[:64] + x[64:] / 256
    added = (lambda x, i: _fine(x[:64], x[64:]))
    hi = (lambda v: bfp16.values(v.reshape(-1, 8)).reshape(-1))
    lo = (lambda v: hi(v - hi(v)))
    streams = ("[&] { al::panels<4> t; al::BOut<> o(t.p); o.push(al::to_bfp16(al::load<64>(x))); "
               "o.push(al::to_bfp16(al::load<64>(x + 64))); al::panels<4> u; al::copy_panels<4>(u.p, t.p); "
               "al::BIn<> in(u.p); const al::BV p = in.pop(), q = in.pop(); "
               "return al::to_bf16(al::add(al::mul(al::eye(), q), al::mul(al::neg_eye(), p))); }()")
    split = (f"[&] {{ al::BV h, l; al::split_hilo({fine}, al::neg_eye(), h, l); "
             "return al::to_f32(al::mm3(al::zeros<accfloat, 64>(), h, l, al::eye(), "
             "al::to_bfp16(al::zeros<accfloat, 64>()))); }()")
    pushed = (f"[&] {{ al::panels<2> t, u; al::push2({fine}, al::neg_eye(), t.p); al::copy_panel(u.p, t.p); "
              "al::copy_panel(u.p + 1, t.p + 1); al::BIn<> in(u.p); const al::BV h = in.pop(), l = in.pop(); "
              "return al::to_f32(al::mac(al::mul(h, al::eye()), l, al::eye())); }()")
    quads = (f"[&] {{ const al::acc<64> y = al::mul(al::hilo4(al::extract<32>({fine}, 0), al::neg_eye()), al::eye()); "
             "return al::to_f32(al::add(al::extract<32>(y, 0), al::extract<32>(y, 1))); }()")
    quads2 = (f"[&] {{ al::BV p, q; al::hilo4x2(al::extract<32>({fine}, 0), al::extract<32>({fine}, 1), al::neg_eye(), p, q); "
              "const al::acc<64> y = al::mul(p, al::eye()), z = al::mul(q, al::eye()); "
              "return al::to_f32(al::add(al::concat(al::extract<32>(y, 0), al::extract<32>(z, 0)), "
              "al::concat(al::extract<32>(y, 1), al::extract<32>(z, 1)))); }()")
    return [Case("float", f"al::to_f32(al::mul(al::eye(), al::to_bfp16({a})))", lambda x, i: t(x)),
            Case("float", f"al::to_f32(al::mul(al::neg_eye(), al::to_bfp16({a})))", lambda x, i: f(-t(x))),
            Case("float", "al::to_f32(al::mul(al::eye(), al::bfp(al::load<64>((const uint8 *)x), 0x85)))",
                 lambda x, i: t(x.view(np.uint8))),
            Case("float", f"al::to_f32(al::addmac(al::to_acc({a}), al::to_acc({b}), {a}, {b}))",
                 lambda x, i: f(x[:64]) + f(x[64:]) + f(x[:64]) * f(x[64:])),
            Case("float", f"al::to_f32(al::mac2(al::to_acc({a}), al::eye(), al::to_bfp16({a}), al::eye(), "
                 f"al::to_bfp16({b})))", lambda x, i: f(x[:64]) + t(x) + t(x[64:])),
            Case("bfloat16", streams, lambda x, i: (t(x[64:]) - t(x)).astype(bfloat16)),
            Case("float", split, added),
            Case("float", pushed, added),
            Case("float", quads, lambda x, i: f(x[:32]) + f(x[64:96]) / 256),
            Case("float", quads2, added),
            Case("float", f"[&] {{ al::BV h, l; al::split_hilo({fine}, al::neg_eye(), h, l); "
                 "return al::to_f32(al::mul(h, al::eye())); }()",
                 lambda x, i: f(hi(added(x, i)))),
            Case("float", f"[&] {{ al::BV h, l; al::split_hilo({fine}, al::neg_eye(), h, l); "
                 "return al::to_f32(al::mul(l, al::eye())); }()",
                 lambda x, i: f(lo(added(x, i)))),
            Case("float", f"al::to_f32(al::mul(al::hilo4(al::extract<32>({fine}, 0), al::neg_eye()), al::eye()))",
                 lambda x, i: f(np.concatenate([hi(added(x, i)[:32]), lo(added(x, i)[:32])]))),
            # (A hi I, lo -I, B hi x, lo y: x + y - x)
            Case("float", f"al::to_f32(al::mm3(al::to_acc({b}), al::eye(), al::neg_eye(), al::to_bfp16({a}), "
                 f"al::to_bfp16({b})))",
                 lambda x, i: f(x[64:]) + t(x[64:])),
            Case("float", "al::to_f32(al::mul(al::eye(), al::bfp(al::load<64>((const int8 *)x), 0x85)))",
                 lambda x, i: t(x.view(np.int8))),
            Case("float", f"al::to_f32(al::mac(al::to_acc({a}), al::eye(), "
                 "al::bfp(al::load<64>((const uint8 *)x + 64), 0x85)))",
                 lambda x, i: f(x[:64]) + t(x.view(np.uint8)[64:128]))]


def _panel_bytes(v: np.ndarray) -> np.ndarray:
    """Panels of values [..][8 rows][8] in memory."""
    return bfp16.block_bytes(v.reshape(-1, 8)).reshape(-1)


def _chunks(body: str, ref: Callable[[np.ndarray, int], np.ndarray], size: int) -> list[Case]:
    """``body`` on a zeroed ``u``, then u's first ``size`` bytes: 128 at a place by i, and those past the last 128."""
    k = size // 128
    body = f"[&] {{ al::zero<{-(-size // 64) * 64}, 64>((uint8 *)u.p); {body} "
    out = [Case("uint8", body + f"return al::load<128>((const uint8 *)u.p + 128 * (i % {k})); }}()",
                lambda x, i: ref(x, i)[128 * (i % k):][:128])]
    for at in range(128 * k, size, 32):
        v, n = f"al::load<32>((const uint8 *)u.p + {at})", min(size - at, 32)
        if n < 32:
            v = f"al::select(al::zeros<uint8, 32>(), {v}, al::mask<32>({(1 << n) - 1}))"
        out.append(Case("uint8", body + f"return {v}; }}()",
                        lambda x, i, at=at, n=n: np.pad(ref(x, i)[at:at + n], (0, 32 - n))))
    return out


def _streams() -> list[Case]:
    """mem.h's copies and addresses, and the panel streams' walks: panels k of x's rows from row k on, as bytes."""
    at = (lambda x, k: np.roll(_f32(x[:64]), -8 * k))
    panel = "al::to_bfp16(al::rotate_down(al::load<64>(x), 8 * %s))"
    fill = f"for (int k = 0; k < 5; k++) o.push_seek({panel % 'k'}, 7); "  # (panel 8 k: k's; each at a 64-byte boundary)
    walk = "al::BOut<> o(t.p); " + fill + "al::BOut<> w(u.p); "
    firsts = (lambda x, ks: _panel_bytes(np.concatenate([at(x, k) for k in ks])))
    out = [Case("bfloat16", "[&] { alignas(64) static bfloat16 t[128]; al::copy<128, 32>(t, x); al::zero<64, 32>(t + 64); "
                "return al::load<128>(t); }()", lambda x, i: np.concatenate([x[:64], np.zeros(64, bfloat16)])),
           Case("bfloat16", "[&] { alignas(64) static bfloat16 t[128]; al::copy<128, 8>(t, x); return al::load<128>(t); }()",
                lambda x, i: x[:128]),
           Case("int32", "al::broadcast<int32, 4>(al::div_small<9>(i * 450 + 8))", lambda x, i: np.full(4, 50 * i, np.int32)),
           Case("int32", "al::broadcast<int32, 4>(al::lane<64>(x + 3 * i) * 100 "
                "+ int(al::step<9>(x, i) - al::down<64>(x + i)))",
                lambda x, i: np.full(4, 3 * i % 32 * 100 + 9 * i, np.int32))]
    # eight panels, one flush; popped in order through two banks
    out += _chunks(f"al::BOut<> o(t.p); for (int k = 0; k < 8; k++) o.put({panel % 'k'}); o.flush(); "
                   "al::BInR<aie_dm_resource::a> in(t.p); al::BOut<> w(u.p); for (int k = 0; k < 4; k++) { w.put(in.pop()); "
                   "w.put(in.template pop<aie_dm_resource::b>()); } w.flush();", lambda x, i: firsts(x, range(8)), 576)
    out += _chunks(f"al::BOut<> o(t.p); for (int k = 0; k < 4; k++) o.push({panel % 'k'}); "
                   "al::copy_panels<4>(u.p, t.p);", lambda x, i: firsts(x, range(4)), 288)
    # a pop, then a seek from the panel after it: panels 0, 16, 8, 24, and 0, 24, 8, 32(, 16)
    walks = ("[[maybe_unused]] dims_2d_t d2 = dims_2d_from_steps(2, 23, 6), b2 = dims_2d_from_steps(2, 23 * 72, 6 * 72); "
             "[[maybe_unused]] dims_3d_t d3 = dims_3d_from_steps(2, 23, 2, 6, 12), "
             "b3 = dims_3d_from_steps(2, 23 * 72, 2, 6 * 72, 12 * 72); ")
    for seek, order in (("in.seek(k & 1 ? -9 : 15)", (0, 2, 1, 3)), ("in.seek(d2)", (0, 3, 1, 4)), ("in.seek(d3)", (0, 3, 1, 4, 2)),
                        ("in.seek_byte(b2)", (0, 3, 1, 4)), ("in.seek_byte(b3)", (0, 3, 1, 4, 2))):
        out += _chunks(walk + walks + f"al::BIn<> in(t.p); for (int k = 0; k < {len(order)}; k++) "
                       f"{{ w.put(in.pop()); {seek}; }} w.flush();", lambda x, i, order=order: firsts(x, order), 72 * len(order))
    out += _chunks(walk + "al::BIn<> in(t.p); for (int k = 0; k < 4; k++) w.put(in.pop_seek(7)); w.flush();",
                   lambda x, i: firsts(x, range(4)), 288)
    # pushes to panels 0, 24, 8, 32
    out += _chunks("al::BOut<> o(t.p); dims_2d_t d = dims_2d_from_steps(2, 23, 6); "
                   f"for (int k = 0; k < 4; k++) o.push_seek({panel % 'k'}, d); "
                   "for (int k = 0; k < 4; k++) al::copy_panel(u.p + k, t.p + 8 * k + 8 * (k >> 1));",
                   lambda x, i: firsts(x, (0, 2, 1, 3)), 288)
    return out


def _attention() -> list[Case]:
    """attn.h: V records of 2 d-blocks, rows staged and encoded, the merge of two partial sums, a rescale."""
    f = _f32
    a, b = "al::load<64>(x)", "al::load<64>(x + 64)"
    src = (f"alignas(64) static float s[128]; al::store(s, al::to_f32(al::mac(al::to_acc({a}), {b}, bfloat16(0x1p-8f)))); "
           f"al::store(s + 64, al::to_f32(al::mac(al::to_acc({b}), {a}, bfloat16(0x1p-8f)))); ")
    rows = (lambda x: np.concatenate([_fine(x[:64], x[64:]), _fine(x[64:], x[:64])]))  # (s)
    staged = (lambda x: rows(x).reshape(8, 2, 8).transpose(1, 0, 2).reshape(2, 64))  # (row r's 16 values: [d-block][r][8])
    stage = (src + "alignas(64) static float st[128]; for (int r = 0; r < 8; r++) al::stage_row<2>(s + 16 * r, st, r); ")

    def hilo(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = bfp16.values(staged(x).reshape(2, 8, 8)).reshape(2, 64)
        return h, staged(x) - h

    def record(x: np.ndarray, i: int) -> np.ndarray:
        r = f(x[:128]).reshape(2, 8, 8).copy()
        r[:, (i + 8) % 9:] = 0  # (8, 4, 0, 5 rows)
        return r.reshape(-1).astype(bfloat16)

    def put(x: np.ndarray, i: int) -> np.ndarray:
        r = np.zeros((2, 8, 8), bfloat16)
        r[:, i % 8] = x[:16].reshape(2, 8)
        return r.reshape(-1)

    def merged(x: np.ndarray, i: int) -> np.ndarray:
        (uh, ul), (wh, wl) = (kmath_sim.split(v) for v in rows(x).reshape(2, 64))
        u = uh.astype(np.float64) + ul
        return f(u + (uh * 0.5 + uh * 2.0**-12 + ul * 0.5) + (wh * 0.25 + wh * 2.0**-12 + wl * 0.25))

    zeroed = "alignas(64) static bfloat16 t[128]; al::zero<128, 32>(t); "
    out = [Case("bfloat16", "[&] { static al::panels<2> r; alignas(64) static bfloat16 t[128]; al::v_enc<2>(x, r.p, 2, (i + 8) % 9); "
                "al::v_rows(r.p, t, 2); return al::load<128>(t); }()", record),
           Case("bfloat16", f"[&] {{ {zeroed}al::v_put<2>(t + 8 * (i % 8), x, 2); return al::load<128>(t); }}()", put),
           Case("bfloat16", f"[&] {{ {zeroed}al::v_put<0, 2>(t + 8 * (i % 8), x, 2); return al::load<128>(t); }}()", put),
           Case("bfloat16", "al::to_bf16(al::mul(al::eye(), al::vpan<16>(x, i & 1)))",
                lambda x, i: f(x[:128]).reshape(8, 16)[:, 8 * (i & 1):][:, :8].reshape(-1).astype(bfloat16)),
           Case("float", f"[&] {{ {src}alignas(64) static float y[64]; al::merge<2>(al::bank<aie_dm_resource::a>(s), y, "
                "al::bank<aie_dm_resource::b>(s + 64), al::broadcast<float, 32>(1.500244140625f), "
                "al::broadcast<float, 32>(0.250244140625f), 2); return al::load<64>(y); }()", merged)]
    out += _chunks(stage + "al::encode_hilo<2, false>(st, u.p);",
                   lambda x, i: np.concatenate([_panel_bytes(v) for v in (*hilo(x)[0], *hilo(x)[1])]), 288)
    out += _chunks(stage + "al::encode_hilo<2, true>(st, u.p);",
                   lambda x, i: np.concatenate([_panel_bytes(hilo(x)[p][d]) for d in range(2) for p in range(2)]), 288)
    out += _chunks(stage + "al::encode_panel<2>(st, u.p);", lambda x, i: _panel_bytes(staged(x)), 144)
    # m = x, rm = y: o and l by 2^(m - max(m, rm)), m the maxima
    state = (f"alignas(64) static float o[128], l[64], m[64], rm[64]; al::store(o, al::to_f32({b})); "
             f"al::store(o + 64, al::to_f32({a})); al::store(l, al::to_f32({a})); al::store(m, al::to_f32({a})); al::store(rm, al::to_f32({b})); "
             "al::rescale<2>(o, l, m, rm, [](al::vec<float, 64> d) { return al::cast<float>(al::add("
             "al::shl(al::to_int32(al::to_bf16(al::to_acc(d)), 0), 23), int32(127 << 23))); }); ")
    factor = (lambda x: np.exp2(f(x[:64]) - np.maximum(f(x[:64]), f(x[64:]))))
    out += [Case("float", f"[&] {{ {state}return al::load<64>(o); }}()", lambda x, i: f(f(x[64:]) * factor(x))),
            Case("float", f"[&] {{ {state}return al::load<64>(o + 64); }}()", lambda x, i: f(f(x[:64]) * factor(x))),
            Case("float", f"[&] {{ {state}return al::load<64>(l); }}()", lambda x, i: f(f(x[:64]) * factor(x))),
            Case("float", f"[&] {{ {state}return al::add(al::load<64>(m), 0.0f); }}()",
                 lambda x, i: f(np.maximum(f(x[:64]), f(x[64:]))))]
    return out


def _fp32() -> list[Case]:
    out = []
    for n in (8, 16, 32):
        a = f"al::load<{n}>(x)"

        def one(g: Callable[[np.ndarray, np.ndarray], np.ndarray], n: int = n) -> Callable[[np.ndarray, int], np.ndarray]:
            return lambda x, i: g(x[:n], x[n:2 * n])

        for c in ("0.0f", "1.0f", "-2.0f"):
            k = np.float32(c.rstrip("f"))
            out += [Case("uint32", _bits(f"al::lt({a}, {c})"), one(lambda u, v, k=k: _mask(u < k))),
                    Case("uint32", _bits(f"al::gt({a}, {c})"), one(lambda u, v, k=k: _mask(u > k))),
                    Case("uint32", _bits(f"al::ge({a}, {c})"), one(lambda u, v, k=k: _mask(u >= k))),
                    Case("uint32", _bits(f"al::eq({a}, {c})"), one(lambda u, v, k=k: _mask(u == k))),
                    Case("float", f"al::to_f32(al::to_acc(al::max({a}, {c})))",
                         one(lambda u, v, k=k: np.where(u > k, u, k))),
                    Case("float", f"al::to_f32(al::to_acc(al::min({a}, {c})))",
                         one(lambda u, v, k=k: np.where(u <= k, u, k)))]
        out += [Case("float", f"al::clamp({a}, 1.5f)", one(lambda u, v: np.clip(u, -1.5, 1.5))),
                Case("float", f"al::ldexp({a}, 3)", one(lambda u, v: (u.view(np.int32) + (3 << 23)).view(np.float32))),
                Case("float", f"al::neg_abs({a})", one(lambda u, v: -np.abs(u))),
                Case("float", f"al::neg({a})", one(lambda u, v: -u)),
                Case("float", f"al::abs({a})", one(lambda u, v: np.abs(u))),
                Case("float", f"al::select({a}, al::load<{n}>(x + {n}), al::lt({a}, 0.0f))", one(lambda u, v: np.where(u < 0, v, u)))]
    a = "al::load<64>(x)"
    for c in ("0.0f", "1.0f", "-2.0f"):
        k = np.float32(c.rstrip("f"))
        out += [Case("uint32", _bits(f"al::lt({a}, {c})"), lambda x, i, k=k: _mask(x[:64] < k)),
                Case("uint32", _bits(f"al::ge({a}, {c})"), lambda x, i, k=k: _mask(x[:64] >= k))]
    out.append(Case("float", f"al::select({a}, al::broadcast<float, 64>(2.0f), al::lt({a}, 0.0f))",
                    lambda x, i: np.where(x[:64] < 0, np.float32(2), x[:64])))

    def halved(v: np.ndarray) -> np.ndarray:
        while v.size > 1:  # (the register's halves, then the halves of their sum ..)
            v = kmath_sim.add(v[:v.size // 2], v[v.size // 2:])
        return v

    for n in (8, 16, 32, 64):
        out.append(Case("float", f"al::broadcast<float, {n}>(al::reduce_add(al::load<{n}>(x)))",
                        lambda x, i, n=n: np.repeat(halved(x[:n]), n)))
    # 2 - 2^-23: hi 2.0, and the adder drops the value's last bit where the product keeps it
    for fn, rest in (("split2", 0.0), ("split2_msc", -2.0**-23)):
        out.append(Case("bfloat16", "[&] { al::vec<bfloat16, 16> h, l; "
                        f"al::{fn}(al::to_acc(al::broadcast<float, 16>(0x1.fffffep0f)), h, l); "
                        "return al::concat(h, l); }()", lambda x, i, rest=rest: np.repeat(np.array([2.0, rest], bfloat16), 16)))
    return out


GROUPS: dict[str, tuple[str, Callable[[], list[Case]]]] = {
    "slides": ("bfloat16", _slides), "pieces": ("bfloat16", _pieces), "zips": ("bfloat16", _zips),
    **{t: (t, lambda t=t: _integers(t)) for t in ("int8", "uint8", "int16", "uint16", "int32", "uint32")},
    "tables": ("int8", _tables), "conversions": ("bfloat16", _conversions), "floats": ("bfloat16", _floats), "fp32": ("float", _fp32),
    "intmac": ("bfloat16", _intmac), "panels": ("bfloat16", _panels), "streams": ("bfloat16", _streams),
    "attention": ("bfloat16", _attention),
}


def _input(group: str) -> np.ndarray:
    """``BLOCKS`` blocks of the group's element type."""
    rng = np.random.default_rng(3)
    dt = np.dtype(TYPES[GROUPS[group][0]])
    n = 4 * BLOCK * BLOCKS // dt.itemsize
    if group in ("floats", "intmac", "panels", "streams", "attention"):
        x = rng.integers(-6, 7, n).astype(np.float32)
        return np.where(rng.random(n) < 0.1, np.float32(-0.0), x).astype(dt)
    if group == "fp32":
        x = (rng.standard_normal(n) * np.exp2(rng.integers(-20, 20, n))).astype(dt)
        at = rng.random(n) < 0.5
        x[at] = rng.choice(np.array([0, -0.0, 1, -1, 2, -2, 1.5, np.nextafter(dt.type(1), dt.type(2))], dt), at.sum())
        return x
    if dt == bfloat16:  # (data movement and integer bits: no two elements alike)
        return rng.permutation(1 << 16)[:n].astype(np.uint16).view(dt)
    info = np.iinfo(dt)
    x = rng.integers(info.min, info.max, n, endpoint=True, dtype=dt)
    at = rng.random(n) < 0.3
    x[at] = rng.choice(np.array([info.min, info.max, 0, 3, 5], dt), at.sum())
    return x


@lru_cache
def _parts(group: str) -> list[tuple[list[Case], list[int]]]:
    """The group's expressions by operator, with each one's word in a block's output (aligned to its size, up to 64 bytes)."""
    block = _input(group)[:4 * BLOCK // np.dtype(TYPES[GROUPS[group][0]]).itemsize]
    parts, at = [([], [])], 0
    for c in GROUPS[group][1]():
        words = c.ref(block, 0).nbytes // 4
        at = -(-at // min(words, 16)) * min(words, 16)
        if at + words > N // BLOCKS:
            parts.append(([], []))
            at = 0
        parts[-1][0].append(c)
        parts[-1][1].append(at)
        at += words
    return parts


class VectorsOperator(StreamOperator):
    """Part ``part`` of a group's expressions."""

    def __init__(self, group: str, part: int):
        self.group, self.part = group, part
        self.cases, self.offs = _parts(group)[part]
        super().__init__(size=N, num_columns=1, tile_size=None, dtypes_in=(np.int32,), dtypes_out=(np.int32,))

    @property
    def kernel_name(self) -> str:
        return f"vectors_{self.group}_{self.part}"

    @property
    def stack_size(self) -> int:
        return 2048

    def get_kernel_src(self) -> str:
        t = GROUPS[self.group][0]
        return _SRC.render(name=self.kernel_name, T=t, blocks=BLOCKS, step=N // BLOCKS,
                           block=4 * BLOCK // np.dtype(TYPES[t]).itemsize,
                           exprs=[(o, c.to, c.expr) for o, c in zip(self.offs, self.cases)])


@pytest.mark.parametrize("group,part", [(g, k) for g in GROUPS for k in range(len(_parts(g)))])
def test_vectors(group: str, part: int):
    op = VectorsOperator(group, part)
    x = _input(group)
    data = np.zeros(N, np.int32)
    data[:BLOCK * BLOCKS] = x.view(np.int32)
    out = np.asarray(op.run(data))
    wrong = []
    for c, o in zip(op.cases, op.offs):
        for b, block in enumerate(x.reshape(BLOCKS, -1)):
            ref = np.ascontiguousarray(c.ref(block, 5 * b))
            assert ref.dtype == TYPES[c.to], c.expr
            at = N // BLOCKS * b + o
            bits = f"u{ref.itemsize}"
            got = out[at:at + ref.nbytes // 4].view(bits)
            if not np.array_equal(got, ref.view(bits)):
                k = int(np.argmax(got != ref.view(bits)))
                wrong.append(f"{c.expr}, i = {5 * b}: lane {k} {got.view(ref.dtype)[k]} != {ref[k]}")
    assert not wrong, "\n".join(wrong)
