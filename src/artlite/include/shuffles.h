// Lane permutations (namespace al): slides and rotations, interleaved and repeated lanes, transposes, rows of 8 lanes reduced.
// What each AIE2P permutation instruction does, what it costs and the source forms Peano selects it from: the aie2p-coding
// skill's reference/vshuffle-modes.md.
//
// Names say what the lanes become: slide_* and rotate_* move them all; zip interleaves two vectors, unzip, evens and odds take
// every second one; repeat copies a vector or a 128-bit piece of one; bcst_shuffle<B> repeats a B-bit element over a register
// and shuffles it; rep<N> repeats each lane N times in place (lane N i + j = v[i]; with an argument e, the lanes of v's 128-bit
// piece e); row8_* works on rows of 8 lanes (row r: lanes 8 r .. 8 r + 7); lanes_* reduces a register into every lane. A suffix
// _t marks the variant built from a 128-bit broadcast and transposes, which reads each 128-bit piece of its source once.
#pragma once

#include "arith.h"
#include "fp32.h"
#include "mem.h"

namespace al {

// ---------------------------------------------------------------------------------------------
// Slides and rotations
// ---------------------------------------------------------------------------------------------

namespace detail {
// the registers' bytes n .. n + 63 of x then y (0 <= n <= 64)
template <typename R>
AL_INLINE R bytes_from(R x, R y, int n)
{
    if constexpr (std::is_same_v<R, v32bfloat16>)
        return shift_bytes(x, y, n);
    else
        return (R)shift_bytes((v16int32)x, (v16int32)y, n);
}
// second ? y : x, without a branch
template <typename R>
AL_INLINE R pick(R x, R y, bool second)
{
    return (R)::sel((v32int16)x, (v32int16)y, second ? ~0u : 0u);
}
}  // namespace detail

// Lane i of the result = lane i + n of a then b: a's lanes from n on, then b's first n (0 <= n <= N). One vshift per register;
// two and a select where the compiler does not know whether n passes a register (n & (L - 1), L the lanes of a register, says so)
template <typename T, unsigned N>
AL_INLINE vec<T, N> slide_down(vec<T, N> a, vec<T, N> b, unsigned n)
{
    constexpr unsigned L = detail::lanes<T>, B = 64 / L;
    static_assert(L <= 64, "lanes of 8 bits or more");
    if constexpr (N < L) {
        const vec<T, L> x = grow<L>(concat(a, b));
        return extract<N>(vec<T, L>(detail::bytes_from(x.r[0], x.r[0], n * B)), 0);
    } else {
        constexpr unsigned K = N / L;
        static_assert((K & (K - 1)) == 0, "1, 2, 4 .. registers");
        vec<T, 2 * N> p = concat(a, b);
        vec<T, N> y;
        detail::each<__builtin_ctz(K)>([&](auto j) AL_LAMBDA {
            constexpr unsigned k = K >> (j + 1);  // (K / 2, .. 1 registers)
            if (k > 1 || __builtin_constant_p(n > L))
                if (n > k * L) {
                    detail::each<2 * K - k>([&](auto i) AL_LAMBDA { p.r[i] = p.r[i + k]; });
                    n -= k * L;
                }
        });
        detail::each<K>([&](auto k) AL_LAMBDA {
            y.r[k] = detail::bytes_from(p.r[k], p.r[k + 1], n * B);
            if constexpr (K > 1)
                if (!__builtin_constant_p(n > L))
                    y.r[k] = detail::pick(y.r[k], detail::bytes_from(p.r[k + 1], p.r[k + 2], n * B - 64), n > L);
        });
        return y;
    }
}

// Lanes 0 .. n - 1 of the result = b's last n, then a's from 0 on (0 <= n <= N)
template <typename T, unsigned N>
AL_INLINE vec<T, N> slide_up(vec<T, N> a, vec<T, N> b, unsigned n)
{
    return slide_down(b, a, N - n);
}

// ... without b: those lanes undefined
template <typename T, unsigned N>
AL_INLINE vec<T, N> slide_down(vec<T, N> a, unsigned n)
{
    vec<T, N> none;
    return slide_down(a, none, n);
}
template <typename T, unsigned N>
AL_INLINE vec<T, N> slide_up(vec<T, N> a, unsigned n)
{
    vec<T, N> none;
    return slide_up(a, none, n);
}

template <typename T, unsigned N>
AL_INLINE vec<T, N> rotate_down(vec<T, N> a, unsigned n)
{
    return slide_down(a, a, n);
}
template <typename T, unsigned N>
AL_INLINE vec<T, N> rotate_up(vec<T, N> a, unsigned n)
{
    return slide_up(a, a, n);
}

// ---------------------------------------------------------------------------------------------
// Interleaved lanes, transposes
// ---------------------------------------------------------------------------------------------

namespace detail {
// vshuffle's modes for units of B bits: T<B>_2x<n>_lo (the low half of x and y interleaved; + 1: the high half's) and
// T<B>_<n>x2_lo (the even units of x then y; + 1: the odd ones). 256-bit units: one mode is both
template <unsigned B>
constexpr unsigned ZIP = T256_2x2_lo + 2 * (8 - __builtin_ctz(B));
template <unsigned B>
constexpr unsigned UNZIP = T8_64x2_lo + 2 * (__builtin_ctz(B) - 3);
static_assert(ZIP<8> == T8_2x64_lo && ZIP<32> == T32_2x16_lo && ZIP<256> == T256_2x2_lo);
static_assert(UNZIP<8> == T8_64x2_lo && UNZIP<32> == T32_16x2_lo && UNZIP<256> == T256_2x2_lo);

template <typename T, unsigned S, unsigned N>  // (N: the lanes of a result)
constexpr unsigned unit_bits = [] {
    constexpr unsigned B = 512 / lanes<T> * S;
    static_assert(S != 0 && (S & (S - 1)) == 0 && B >= 8 && B <= 256 && S <= N, "a unit of 2^n lanes, 8 to 256 bits");
    return B;
}();
}  // namespace detail

// The permutation ``mode`` of a register's lanes, or of a's and b's (T<bits>_<rows>x<columns>: aie2p_enums.h)
template <typename T, unsigned N>
AL_INLINE vec<T, N> shuffle(vec<T, N> a, vec<T, N> b, unsigned mode)
{
    static_assert(N == a.L, "whole registers");
    return (typename vec<T, N>::reg)::shuffle((v16int32)a.r[0], (v16int32)b.r[0], mode);
}
template <typename T, unsigned N>
AL_INLINE vec<T, N> shuffle(vec<T, N> a, unsigned mode)
{
    static_assert(N == a.L, "whole registers");
    return (typename vec<T, N>::reg)::shuffle((v16int32)a.r[0], mode);
}

namespace detail {
template <typename R>
AL_INLINE R shuffled(R x, R y, unsigned mode)
{
    return shuffle(vec(x), vec(y), mode);
}
}  // namespace detail

// a and b interleaved by units of S lanes (a's first) -> the result's halves
template <unsigned S = 1, typename T, unsigned N>
AL_INLINE std::pair<vec<T, N>, vec<T, N>> zip(vec<T, N> a, vec<T, N> b)
{
    constexpr unsigned L = detail::lanes<T>, M = detail::ZIP<detail::unit_bits<T, S, N>>;
    if constexpr (N < L) {
        const vec<T, L> z = detail::shuffled(grow<L>(a).r[0], grow<L>(b).r[0], M);
        return {extract<N>(z, 0), extract<N>(z, 1)};
    } else {
        vec<T, N> y[2];
        detail::each<2 * y[0].K>([&](auto k) AL_LAMBDA {
            y[k / y[0].K].r[k % y[0].K] = detail::shuffled(a.r[k / 2], b.r[k / 2], M + k % 2);
        });
        return {y[0], y[1]};
    }
}

// a then b -> their even units of S lanes, their odd ones
template <unsigned S = 1, typename T, unsigned N>
AL_INLINE std::pair<vec<T, N>, vec<T, N>> unzip(vec<T, N> a, vec<T, N> b)
{
    constexpr unsigned L = detail::lanes<T>, M = detail::UNZIP<detail::unit_bits<T, S, N>>;
    if constexpr (N < L) {
        const vec<T, L> x = grow<L>(concat(a, b));
        return {extract<N>(vec<T, L>(detail::shuffled(x.r[0], x.r[0], M)), 0),
                extract<N>(vec<T, L>(detail::shuffled(x.r[0], x.r[0], M + 1)), 0)};
    } else {
        const vec<T, 2 * N> p = concat(a, b);
        vec<T, N> y[2];
        detail::each<y[0].K>([&](auto k) AL_LAMBDA {
            y[0].r[k] = detail::shuffled(p.r[2 * k], p.r[2 * k + 1], M);
            y[1].r[k] = detail::shuffled(p.r[2 * k], p.r[2 * k + 1], M + 1);
        });
        return {y[0], y[1]};
    }
}

namespace detail {
template <unsigned M, typename T, unsigned N>
AL_INLINE vec<T, N / 2> every_second(vec<T, N> v)
{
    constexpr unsigned L = lanes<T>;
    if constexpr (N <= L) {
        const vec<T, L> x = grow<L>(v);
        return extract<N / 2>(vec<T, L>(shuffled(x.r[0], x.r[0], M)), 0);
    } else {
        vec<T, N / 2> y;
        each<y.K>([&](auto k) AL_LAMBDA { y.r[k] = shuffled(v.r[2 * k], v.r[2 * k + 1], M); });
        return y;
    }
}
}  // namespace detail

// v's even (odd) units of S lanes
template <unsigned S = 1, typename T, unsigned N>
AL_INLINE vec<T, N / 2> evens(vec<T, N> v)
{
    return detail::every_second<detail::UNZIP<detail::unit_bits<T, S, N / 2>>>(v);
}
template <unsigned S = 1, typename T, unsigned N>
AL_INLINE vec<T, N / 2> odds(vec<T, N> v)
{
    return detail::every_second<detail::UNZIP<detail::unit_bits<T, S, N / 2>> + 1>(v);
}

// The R x C matrix v (row by row) transposed: lane R c + r = v[C r + c]. One op per register, two for 8 x 8 words
template <unsigned R, unsigned C, typename T, unsigned N>
AL_INLINE vec<T, N> transpose(vec<T, N> v)
{
    static_assert(R * C == N && N >= v.L && sizeof(T) >= 2);
    if constexpr (N == v.L) {
        constexpr unsigned M = sizeof(T) == 4 ? (R == 2 ? T32_2x8 : R == 4 ? T32_4x4 : R == 8 ? T32_8x2 : 0)
                               : R == 2       ? T16_2x16
                               : R == 4       ? T16_4x8
                               : R == 8       ? T16_8x4
                               : R == 16      ? T16_16x2
                                              : 0;
        static_assert(M != 0, "no mode for this shape");
        v16int32 none;
        return vec<T, N>((typename vec<T, N>::reg)::shuffle((v16int32)v.r[0], none, M));
    } else if constexpr (N == 4 * v.L) {
        static_assert(R == 8 && C == 8 && sizeof(T) == 4, "no modes for this shape");
        vec<T, N> t, y;  // (the 4 x 8 halves, then their rows of 4 joined)
        detail::each<4>([&](auto k) AL_LAMBDA {
            t.r[k] = detail::shuffled(v.r[k & 2], v.r[(k & 2) + 1], k & 1 ? T32_4x8_hi : T32_4x8_lo);
        });
        detail::each<4>([&](auto k) AL_LAMBDA {
            y.r[k] = detail::shuffled(t.r[k >> 1], t.r[(k >> 1) + 2], k & 1 ? T128_2x4_hi : T128_2x4_lo);
        });
        return y;
    } else {
        static_assert(N == 2 * v.L);
        constexpr unsigned M = sizeof(T) == 4 ? (R == 4 ? T32_4x8_lo : R == 8 ? T32_8x4_lo : 0)
                               : R == 8       ? T16_8x8_lo
                               : R == 4       ? T16_4x16_lo
                               : R == 16      ? T16_16x4_lo
                                              : 0;
        static_assert(M != 0, "no mode for this shape");
        vec<T, N> y;
        y.r[0] = detail::shuffled(v.r[0], v.r[1], M);
        y.r[1] = detail::shuffled(v.r[0], v.r[1], M + 1);
        return y;
    }
}

// ---------------------------------------------------------------------------------------------
// Repeated vectors
// ---------------------------------------------------------------------------------------------

// The 128-bit piece e of v repeated over N lanes (lane i = v[P e + i % P], P lanes in 128 bits): one vextbcst.128 (an
// immediate e: no L_RM_PORT); each further 512 bits is the same register (a 1024-bit operand takes a vmov). Moving the piece
// to the low lanes first takes 1 - 3 mv ops more where e > 0: IQ2's scale loop II 8 -> 6, the decode's normed strips 24 -> 23.
template <unsigned N, typename T, unsigned M>
AL_INLINE vec<T, N> repeat128(vec<T, M> v, int e)
{
    constexpr unsigned L = detail::lanes<T>;
    if constexpr (M > L) {
        return repeat128<N>(extract<L>(v, e / 4), e % 4);
    } else {
        if (!__builtin_constant_p(e))
            return repeat128<N>(extract<L / 4>(v, e), 0);
        const v16int32 b = broadcast_elem_128(detail::words(v.r[0]), e);
        vec<T, N> y;
        detail::each<y.K>([&](auto k) AL_LAMBDA { y.r[k] = detail::low<typename vec<T, N>::reg>(b); });
        return y;
    }
}

// v repeated over N lanes (lane i = v[i % M]): one op (128 or 256 bits), then copies of the register
template <unsigned N, typename T, unsigned M>
AL_INLINE vec<T, N> repeat(vec<T, M> v)
{
    constexpr unsigned L = detail::lanes<T>;
    if constexpr (M * 4 == L) {
        return repeat128<N>(v, 0);
    } else {
        vec<T, M * 2 == L ? L : M> x = grow<x.size()>(v);
        if constexpr (M * 2 == L)
            x = detail::shuffled(x.r[0], x.r[0], T256_2x2_lo);
        vec<T, N> y;
        detail::each<y.K>([&](auto k) AL_LAMBDA { y.r[k] = x.r[k % x.K]; });
        return y;
    }
}

// ---------------------------------------------------------------------------------------------
// Repeated lanes
// ---------------------------------------------------------------------------------------------

// Element i of B bits (64 or 128) of x repeated over the register, permuted by a one-input shuffle mode: one
// vextbcstshfl.B (mv slot, one L_RM_PORT use, the mode in r29), which llvm-aie selects only for these forms (the 64-bit
// one only as a bf16 broadcast) with an undefined second shuffle input. The instruction's second shuffle input is
// zeros: a two-input mode (T16_8x8_lo / hi) loses the lanes it takes from there. Its destination is an x register: a
// result wanted in an accumulator compiles to vextract + vbcst + vshuffle (there rep8_t's forms stay shorter).
template <unsigned B, typename T>
AL_INLINE vec<T, detail::lanes<T>> bcst_shuffle(vec<T, detail::lanes<T>> v, int i, unsigned mode)
{
    static_assert(B == 64 || B == 128, "vextbcstshfl.64 or .128");
    using R = native_t<T, detail::lanes<T>>;
    const v16int32 x = (v16int32)v.r[0];
    if constexpr (B == 64)
        return (R)::shuffle((v16int32)broadcast_to_v32bfloat16(extract_v4bfloat16((v32bfloat16)x, i)), mode);
    else
        return (R)::shuffle(broadcast_elem_128(x, i), mode);
}

// lanes 8 e .. 8 e + 7 of v (its 128-bit piece e < 4) -> 64 lanes, each repeated 8 times (lane 8 i + j = v[8 e + i]):
// per 4 lanes their 64-bit piece repeated and T16_8x4 (lane 8 k + i = lane 4 i + k), 2 mv ops (rep8_t: 3; zips: 3 - 4
// shuffles, which cost loops bound by L_RM_PORT, shuffles and a bfp16 stream's pushes / flushes: GemmQ's dequant II 46
// -> 40 per 8 panels without them). Every op reads v: where v is loaded each iteration of a loop bound by its
// registers' reuse (the Q4_0 GemmQd dequant's loop of 4 iterations: II 36 -> 38), rep8_t.
AL_INLINE vec<bfloat16, 64> rep8(vec<bfloat16, 32> v, int e)
{
    return concat(bcst_shuffle<64>(v, 2 * e, T16_8x4), bcst_shuffle<64>(v, 2 * e + 1, T16_8x4));
}

// rep8 by the 128-bit piece repeated 4 times (vextbcst.128: no L_RM_PORT) and two 8x8 transposes: 3 mv ops, v read
// once
AL_INLINE vec<bfloat16, 64> rep8_t(vec<bfloat16, 32> v, int e)
{
    return transpose<8, 8>(repeat128<64>(v, e));
}

// 8 bf16 -> 64 lanes, each repeated 8 times (lane 8 i + j = s_i): rep8 (the transpose of repeat<64> takes 3 ops; three
// zips cost 20 - 60 more cycles per call in gdn's and Q2_K's loops)
AL_INLINE vec<bfloat16, 64> rep8(vec<bfloat16, 8> s8)
{
    return rep8(grow<32>(s8), 0);
}

// 16 bf16 (rows 0 .. 15 of one group) -> the two 64-lane scale vectors of rows 0 .. 7 and 8 .. 15, lane 8 i + j = s_i:
// rep8 of both pieces, 4 mv ops (zips: 7 shuffles, Q4_K's header expansion 2.5% slower)
AL_INLINE void rep8x2(vec<bfloat16, 16> s16, vec<bfloat16, 64> &D0, vec<bfloat16, 64> &D1)
{
    const vec<bfloat16, 32> v = grow<32>(s16);
    D0 = rep8(v, 0);
    D1 = rep8(v, 1);
}

// rep8x2 by rep8_t (6 mv ops, s16 read twice)
AL_INLINE void rep8x2_t(vec<bfloat16, 16> s16, vec<bfloat16, 64> &D0, vec<bfloat16, 64> &D1)
{
    const vec<bfloat16, 32> v = grow<32>(s16);
    D0 = rep8_t(v, 0);
    D1 = rep8_t(v, 1);
}

// 8 bf16 -> 32 lanes, each repeated 4 times (lane 4 i + j = v[i]): the 128-bit piece repeated and T16_4x8 (lane 4 c + r
// = lane 8 r + c), one vextbcstshfl.128 (Peano fuses transpose<4, 8> of repeat<32> into the same op)
AL_INLINE vec<bfloat16, 32> rep4(vec<bfloat16, 8> v)
{
    return bcst_shuffle<128>(grow<32>(v), 0, T16_4x8);
}

// 16 bf16 -> 64 lanes, each repeated 4 times: rep4 of both 128-bit pieces, 2 mv ops (two zips, or a transpose of
// repeat<64>: 3)
AL_INLINE vec<bfloat16, 64> rep4(vec<bfloat16, 16> v)
{
    const vec<bfloat16, 32> x = grow<32>(v);
    return concat(bcst_shuffle<128>(x, 0, T16_4x8), bcst_shuffle<128>(x, 1, T16_4x8));
}

namespace detail {
// 4 values repeated (lane 4 i + k = value k, as broadcast_elem_128 leaves them) -> rows of 8 (lanes 8 k .. 8 k + 7 =
// value k): T32_8x4_lo / hi, lane 8 k + i = lane 4 i + k
AL_INLINE vec<float, 32> spread4(v16int32 x)
{
    vec<int32, 32> y;
    y.r[0] = ::shuffle(x, x, T32_8x4_lo);
    y.r[1] = ::shuffle(x, x, T32_8x4_hi);
    return cast<float>(y);
}
}  // namespace detail

// lanes 4 e .. 4 e + 3 of v (its 128-bit piece e < 4) -> rows of 8 (lanes 8 r .. 8 r + 7 = v[4 e + r]): the piece as a
// 128-bit element 4 times (vextbcst), spread
AL_INLINE vec<float, 32> rep8_t(vec<float, 16> v, int e)
{
    return detail::spread4(broadcast_elem_128((v16int32)v.r[0], e));
}

// rep8_t of the 128-bit piece e by its two 64-bit pieces, each repeated and shuffled by T32_8x2 (evens, odds): 2
// vextbcstshfl.64, which write x registers (a result for the accumulators: rep8_t)
AL_INLINE vec<float, 32> rep8(vec<float, 16> v, int e)
{
    return concat(bcst_shuffle<64>(v, 2 * e, T32_8x2), bcst_shuffle<64>(v, 2 * e + 1, T32_8x2));
}

// 8 fp32 -> 64 lanes, lane 8 q + k = v[q]: rep8 of both 128-bit pieces, 4 mv ops into x registers (a result for the
// accumulators: rep8_t)
AL_INLINE vec<float, 64> rep8(vec<float, 8> v)
{
    const vec<float, 16> g = grow<16>(v);
    return concat(rep8(g, 0), rep8(g, 1));
}

// rep8 by v[0 .. 3] and v[4 .. 7] each as a 128-bit element 4 times (vextbcst), spread: 6 ops, which write
// accumulators as well (three zips took 7 shuffles and more cycles)
AL_INLINE vec<float, 64> rep8_t(vec<float, 8> v)
{
    const vec<float, 16> g = grow<16>(v);
    return concat(rep8_t(g, 0), rep8_t(g, 1));
}

// ---------------------------------------------------------------------------------------------
// Interleaved bytes and words
// ---------------------------------------------------------------------------------------------

// integer codes (bytes lo) zipped with exponent bytes hi -> 64 bf16, lane i = lo[i] | hi[i] << 8 (hi 0x43, codes 0 .. 127:
// 128 + code, exact; bit 7 of lo is the exponent's lowest): T8_2x64_lo / hi
template <detail::integer T>
AL_INLINE vec<bfloat16, 64> zip_b16(vec<T, 64> lo, vec<uint8, 64> hi)
{
    const auto [u, v] = zip(cast<uint8>(lo), hi);
    return cast<bfloat16>(concat(u, v));
}

// 16 rows of two 32-bit words (the planar prefill gather's weight objects: row r's at p + 8 r) -> word ii's: 1 mv op
// (T32_16x2_lo / hi)
AL_INLINE vec<uint8, 64> unzip_words(const uint8_t *__restrict p, int ii)
{
    const vec<uint8, 64> a = load<64>(bank<aie_dm_resource::a>(p)), b = load<64>(bank<aie_dm_resource::a>(p + 64));
    return detail::shuffled(a.r[0], b.r[0], ii ? T32_16x2_hi : T32_16x2_lo);
}

// unzip_words of 8 nibbles a word, a byte per nibble: the shuffle of the packed rows (2 of unpacked ones), and the
// unpacks take load slots
AL_INLINE vec<uint8, 128> unzip_nibbles(const uint8_t *__restrict p, int ii)
{
    return unpack(cast<uint4>(unzip_words(p, ii)));
}

// two vectors of 8 32-bit words -> 32 bf16: lanes 0 .. 15 the words' low halves, a's and b's interleaved (a0 b0 a1 b1
// ..), lanes 16 .. 31 their high halves: T32_2x16_lo, then T16_16x2 (evens, odds), 2 mv ops (the zip of the loads, their
// evens and odds: 3)
template <typename T>
AL_INLINE vec<bfloat16, 32> zip8_halves(vec<T, 8> a, vec<T, 8> b)
{
    static_assert(sizeof(T) == 4);
    return (v32bfloat16)::shuffle(::shuffle(detail::words(a.r[0]), detail::words(b.r[0]), T32_2x16_lo), T16_16x2);
}

// lanes 2 i and 2 i + 1 of a then b, summed
template <typename T, unsigned N>
AL_INLINE vec<T, N> pair_sums(vec<T, N> a, vec<T, N> b)
{
    const auto [e, o] = unzip(a, b);
    return add(e, o);
}
// ... of v, in half the lanes
template <typename T, unsigned N>
AL_INLINE vec<T, N / 2> pair_sums(vec<T, N> v)
{
    return add(evens(v), odds(v));
}

// ---------------------------------------------------------------------------------------------
// Rows of 8 lanes (4 rows in 32 lanes: attention rows, token slots)
// ---------------------------------------------------------------------------------------------

// Rotations of a whole register cross rows, and extracting a lane per row costs a vextbcst and a select each. The
// transposes do not: T16_4x8 (one register) and T32_4x8_lo / hi (a pair) put row r, column c in lane 4 c + r, so a row
// lies on the lanes = r mod 4 and rotations by multiples of 4 lanes reduce rows without mixing them; T16_8x4 / T32_8x4
// (lane 8 k + i = lane 4 i + k) bring 4 values, each in the lanes of its residue, back to rows of 8. No vshuffle mode
// keeps a 16-bit lane in its row of 8 and moves every lane to another pair, so bf16 needs at least 5 permutes and 3
// maxima (row8_max takes 8 mv-slot ops; the extraction form took 14).

// per row r (lanes 8 r .. 8 r + 7): the maximum of its 8 lanes, in all 8. bf16, N = 16 or 32 (one register):
// rotations by 16, 8, 4 lanes of the transpose. fp32, N = 32: the maximum of a pair's two transposes (columns 0 .. 3,
// 4 .. 7), then rotations by 8 and 4. N = 64: two such pairs' maxima, columns c and c + 2 of both by T256_2x2_lo / hi
// (lanes 0 .. 7 / 8 .. 15 of each), c and c + 1 by a rotation of 4 lanes (rows 0 .. 3 in lanes 0 .. 3, rows 4 .. 7 in
// lanes 8 .. 11)
template <typename T, unsigned N>
AL_INLINE vec<T, N> row8_max(vec<T, N> v)
{
    if constexpr (std::is_same_v<T, bfloat16>) {
        static_assert(N == 16 || N == 32);
        v32bfloat16 x = ::shuffle(grow<32>(v).r[0], T16_4x8);
        x = ::max(x, shift_bytes(x, x, 32));
        x = ::max(x, shift_bytes(x, x, 16));
        x = ::max(x, shift_bytes(x, x, 8));
        return extract<N>(vec<bfloat16, 32>(::shuffle(x, T16_8x4)), 0);
    } else if constexpr (N == 32) {
        const vec<int32, 32> i = cast<int32>(v);
        v16int32 x = detail::fmax_chain(::shuffle(i.r[0], i.r[1], T32_4x8_lo), ::shuffle(i.r[0], i.r[1], T32_4x8_hi));
        x = detail::fmax_chain(x, shift_bytes(x, x, 32));
        return detail::spread4(detail::fmax_chain(x, shift_bytes(x, x, 16)));
    } else {
        static_assert(N == 64);
        const vec<int32, 64> i = cast<int32>(v);
        const v16int32 s01 = detail::fmax_chain(::shuffle(i.r[0], i.r[1], T32_4x8_lo), ::shuffle(i.r[0], i.r[1], T32_4x8_hi));
        const v16int32 s23 = detail::fmax_chain(::shuffle(i.r[2], i.r[3], T32_4x8_lo), ::shuffle(i.r[2], i.r[3], T32_4x8_hi));
        const v16int32 t = detail::fmax_chain(::shuffle(s01, s23, T256_2x2_lo), ::shuffle(s01, s23, T256_2x2_hi));
        const v16int32 m = detail::fmax_chain(t, shift_bytes(t, t, 16));
        return concat(detail::spread4(broadcast_elem_128(m, 0)), detail::spread4(broadcast_elem_128(m, 2)));
    }
}

// per row r < 4 (lanes 8 r ..): the sum of its 8 lanes in lane 4 r (row8_inv's layout; the other lanes partial sums),
// added as ((0 + 1) + (2 + 3)) + ((4 + 5) + (6 + 7)): the even and odd lanes of the pair (T32_16x2: lane 4 r + m holds
// row r's pair m), then rotations by 1 and 2 lanes within each row's 4
AL_INLINE vec<float, 16> row8_sum(vec<float, 32> v)
{
    vec<float, 16> s = pair_sums(v);
    s = add(s, rotate_down(s, 1));
    return add(s, rotate_down(s, 2));
}

// lanes 8 r .. 8 r + 7 = 1 / v[4 r] (r < 4, row8_sum's layout): 4 scalar inverses, each broadcast from its register, two
// rows a register by a select
AL_INLINE vec<float, 32> row8_inv(vec<float, 16> v)
{
    const auto pair = [&](int r) AL_LAMBDA {
        return select(broadcast<float, 16>(::inv(v[4 * r])), broadcast<float, 16>(::inv(v[4 * r + 4])), mask<16>(0xFF00));
    };
    return concat(pair(0), pair(2));
}

// the lanes of rows lo .. hi - 1 among the 4 rows s0 .. s0 + 3 in 32 lanes (row s0 + r: lanes 8 r .. 8 r + 7), a mask
AL_INLINE uint32_t row8_mask(int s0, int lo, int hi)
{
    const int a = lo - s0 < 0 ? 0 : lo - s0, b = hi - s0 > 4 ? 4 : hi - s0;
    return a >= b ? 0u : (b == 4 ? ~0u : (1u << (8 * b)) - 1u) & ~((1u << (8 * a)) - 1u);
}

// 64 fp32 lanes (q, k) = 8 rows of 8: each row reduced (max or sum, added as row8_sum) -> lane q of 8. Each row's
// maximum in its 8 lanes: row8_max (one transposed chain, not row8_reduce then rep8)
template <bool Max>
AL_INLINE vec<float, 8> row8_reduce(vec<float, 64> v)
{
    const auto op = [](auto a, auto b) AL_LAMBDA {
        if constexpr (Max)
            return max_chain(a, b);
        else
            return add(a, b);
    };
    const vec<float, 32> r1 = op(evens(v), odds(v));
    const vec<float, 16> r2 = op(evens(r1), odds(r1));
    return op(evens(r2), odds(r2));
}

// 64 bf16 lanes = 8 rows of 8 -> each row's maximum in lane r < 8: the 8x8 transpose (T16_8x8_lo / hi: row r, column c
// in lane 8 c + r) maximized over its halves, then rotations by 16 and 8 lanes, 4 mv ops
template <bool Max>
AL_INLINE vec<bfloat16, 8> row8_reduce(vec<bfloat16, 64> v)
{
    static_assert(Max, "bf16 rows: maxima");
    v = transpose<8, 8>(v);
    vec<bfloat16, 32> x = max(extract<32>(v, 0), extract<32>(v, 1));
    x = max(x, rotate_down(x, 16));
    return extract<8>(max(x, rotate_down(x, 8)), 0);
}

// a norm state's sums per token (lane t < 8, the others undefined), folded through st->fold (lane 8 t + e): the chunks of 8 of
// two tokens at a time summed by two unzips (a 64-lane fp32 vector built in registers spills whole accumulators)
AL_INLINE vec<float, 16> norm_sums(norm_state<8> *__restrict st)
{
    float *__restrict q = st->fold;
    AIE_LOOP_NO_UNROLL
    for (int t = 0; t < 4; t++) {
        const vec<float, 64> v = load<64>(st->ss + 64 * t);
        const auto [a, b] = unzip<8>(extract<32>(v, 0), extract<32>(v, 1));
        const vec<float, 32> h = add(a, b);
        const auto [c, d] = unzip<8>(extract<16>(h, 0), extract<16>(h, 1));
        store(q + 16 * t, add(c, d));
    }
    return grow<16>(row8_reduce<false>(load<64>(q)));
}

// the first lane of each row of 8 (64 fp32 lanes -> 8, lane r = v[8 r]): T32_4x8_lo of each register pair puts lanes
// 0, 8, 16, 24 in lanes 0 .. 3, T128_2x4_lo joins them, 3 mv ops (evens three times: 4)
AL_INLINE vec<float, 8> row8_first(vec<float, 64> v)
{
    const vec<int32, 64> i = cast<int32>(v);
    const v16int32 a = ::shuffle(i.r[0], i.r[1], T32_4x8_lo), b = ::shuffle(i.r[2], i.r[3], T32_4x8_lo);
    return extract<8>(cast<float>(vec<int32, 16>(::shuffle(a, b, T128_2x4_lo))), 0);
}

// the maximum of lanes 0 .. K - 1 of 16 fp32 lanes (K a power of 2), in all 16: rotations by K / 2 .. 1 leave it in
// lane 0 (in every lane for K = 16), then a broadcast
template <unsigned K = 16>
AL_INLINE vec<float, 16> lanes_max(vec<float, 16> v)
{
    static_assert(K >= 2 && K <= 16 && (K & (K - 1)) == 0);
    if constexpr (K == 16)
        v = max_chain(v, rotate_down(v, 8));
    if constexpr (K >= 8)
        v = max_chain(v, rotate_down(v, 4));
    if constexpr (K >= 4)
        v = max_chain(v, rotate_down(v, 2));
    v = max_chain(v, rotate_down(v, 1));
    return K == 16 ? v : broadcast<float, 16>(v[0]);
}

// 16 consecutive rows of a run of tiles of R rows (8 <= R <= 16), each tile's rows in lanes 0 .. R - 1 of a vector:
// rows A .. R - 1 of x's tile (A < R), then the first rows of y's (the next tile's); constant lane shifts
template <int R, int A, typename T>
AL_INLINE vec<T, 16> join_rows(vec<T, 16> x, vec<T, 16> y)
{
    static_assert(8 <= R && R <= 16 && 0 <= A && A < R && 16 - (R - A) <= R);
    if constexpr (R == 16 && A == 0)
        return x;
    else if constexpr (R == 16)
        return slide_down(x, y, A);
    else
        return slide_down(slide_up(x, 16 - R), y, A + 16 - R);
}

}  // namespace al
