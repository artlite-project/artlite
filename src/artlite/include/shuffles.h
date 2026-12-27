// Lane permutations shared by the operators' templates (namespace al): vectors joined from 128-bit pieces, lanes
// repeated or interleaved, rows of 8 lanes reduced. What each AIE2P permutation instruction does, what it costs and the
// source forms Peano selects it from: the aie2p-coding skill's reference/vshuffle-modes.md.
//
// Names say what the lanes become: concat and load_rows join 128-bit pieces; bcst128 repeats one; bcst_shuffle<B>
// repeats a B-bit element over a register and shuffles it; rep<N> repeats each lane N times in place (lane N i + j =
// v[i]); zip_* interleaves two vectors; row8_* works on rows of 8 lanes (row r: lanes 8 r .. 8 r + 7); lanes_* reduces
// a register into every lane. A suffix _t marks the variant built from a 128-bit broadcast and transposes, which reads
// its source once.
#pragma once

#include <aie_api/aie.hpp>

#include "fp32.h"
#include "mem.h"

namespace al {

// ---------------------------------------------------------------------------------------------
// Vectors from 128-bit pieces
// ---------------------------------------------------------------------------------------------

// aie::concat with 128-bit pieces (8 bf16 / int16, 16 int8, 4 fp32 / int32) built by vshuffles: T128_2x4_lo of two
// pieces (padded to 512 bits) holds [a b] in its low 256 bits and T256_2x2_lo of two such pairs [a b c d], so 2 pieces
// take 1 vshuffle, 4 take 3 and 8 take 6. aie::concat of 4 or 8 pieces takes a vshift per piece (aie_api's shift_bytes
// chain); 8 pieces inserted into a vector, or joined as pairs and then as 256-bit halves, 4 vshuffles + 2 vmovs. All are
// move-slot ops (shifts and shuffles also take the rm port). Other pieces go to aie::concat (256-bit pieces are
// register halves).
namespace detail {
template <typename T, unsigned N>
[[clang::always_inline]] inline v16int32 pad128(aie::vector<T, N> v)
{
    return set_v16int32(0, (v4int32)v.to_native());
}

template <typename T, unsigned N>
[[clang::always_inline]] inline v16int32 cat2(aie::vector<T, N> a, aie::vector<T, N> b)
{
    return ::shuffle(pad128(a), pad128(b), T128_2x4_lo);
}

template <typename T, unsigned N>
[[clang::always_inline]] inline aie::vector<T, 4 * N> cat4(aie::vector<T, N> a, aie::vector<T, N> b,
                                                           aie::vector<T, N> c, aie::vector<T, N> d)
{
    return aie::vector<int32, 16>(::shuffle(cat2(a, b), cat2(c, d), T256_2x2_lo)).template cast_to<T>();
}
}  // namespace detail

template <typename T, unsigned N, typename... V>
[[clang::always_inline]] inline auto concat(aie::vector<T, N> a, V... v)
{
    constexpr unsigned K = 1 + sizeof...(V);
    if constexpr (sizeof(T) * N != 16) {
        return aie::concat(a, v...);
    } else {
        static_assert(K == 2 || K == 4 || K == 8, "2, 4 or 8 pieces");
        const aie::vector<T, N> p[K] = {a, v...};
        if constexpr (K == 2)
            return aie::vector<int32, 16>(detail::cat2(p[0], p[1])).template cast_to<T>().template extract<2 * N>(0);
        else if constexpr (K == 4)
            return detail::cat4(p[0], p[1], p[2], p[3]);
        else
            return aie::concat(detail::cat4(p[0], p[1], p[2], p[3]), detail::cat4(p[4], p[5], p[6], p[7]));
    }
}

namespace detail {
template <int E, typename T, int... I>
[[clang::always_inline]] inline auto load_rows(const T *p, int pitch, std::integer_sequence<int, I...>)
{
    return al::concat(aie::load_v<E>(p + I * pitch)...);
}
}  // namespace detail

// K pieces of E elements at p, p + pitch, ..., p + (K - 1) pitch (pitch in elements, a constant: the loads' offsets;
// K rows of a panel) -> lanes [piece K][E]: al::concat of the loads
template <int K, int E, typename T>
[[clang::always_inline]] inline auto load_rows(const T *p, iconst pitch)
{
    return detail::load_rows<E>(p, pitch.v, std::make_integer_sequence<int, K>());
}

// ---------------------------------------------------------------------------------------------
// Repeated lanes
// ---------------------------------------------------------------------------------------------

// The 128-bit piece e of v repeated over N lanes (lane i = v[P e + i % P], P lanes in 128 bits): one vextbcst.128 (an
// immediate e: no L_RM_PORT); each further 512 bits is the same register (a 1024-bit operand takes a vmov). aie_api's
// extract<P>(e).grow_replicate<N>() moves the piece to the low lanes first (a vshift, vmovs of register halves), 1 - 3
// mv ops more where e > 0: IQ2's scale loop II 8 -> 6, the decode's normed strips 24 -> 23.
template <unsigned N, typename T, unsigned M>
[[clang::always_inline]] inline aie::vector<T, N> bcst128(aie::vector<T, M> v, int e)
{
    constexpr unsigned L = 64 / sizeof(T);  // (lanes of a register)
    if constexpr (M > L) {
        return bcst128<N>(v.template extract<L>(e / 4), e % 4);
    } else {
        aie::vector<T, L> w;
        if constexpr (M == L)
            w = v;
        else
            w = v.template grow<L>();
        const aie::vector<T, L> b =
            aie::vector_cast<T>(aie::vector<int32, 16>(broadcast_elem_128(aie::vector_cast<int32>(w).to_native(), e)));
        if constexpr (N <= L)
            return b.template extract<N>(0);
        else if constexpr (N == 2 * L)
            return aie::concat(b, b);
        else
            return aie::concat(b, b, b, b);
    }
}

// Element i of B bits (64 or 128) of x repeated over the register, permuted by a one-input shuffle mode: one
// vextbcstshfl.B (mv slot, one L_RM_PORT use, the mode in r29), which llvm-aie selects only for these forms (the 64-bit
// one only as a bf16 broadcast) with an undefined second shuffle input. The instruction's second shuffle input is
// zeros: a two-input mode (T16_8x8_lo / hi) loses the lanes it takes from there. Its destination is an x register: a
// result wanted in an accumulator compiles to vextract + vbcst + vshuffle (there rep8_t's forms stay shorter).
template <unsigned B>
[[clang::always_inline]] inline v16int32 bcst_shuffle(v16int32 x, int i, unsigned mode)
{
    static_assert(B == 64 || B == 128, "vextbcstshfl.64 or .128");
    if constexpr (B == 64)
        return ::shuffle((v16int32)broadcast_to_v32bfloat16(extract_v4bfloat16((v32bfloat16)x, i)), mode);
    else
        return ::shuffle(broadcast_elem_128(x, i), mode);
}

// lanes 8 e .. 8 e + 7 of v (its 128-bit piece e < 4) -> 64 lanes, each repeated 8 times (lane 8 i + j = v[8 e + i]):
// per 4 lanes their 64-bit piece repeated and T16_8x4 (lane 8 k + i = lane 4 i + k), 2 mv ops (rep8_t: 3; zips: 3 - 4
// shuffles, which cost loops bound by L_RM_PORT, shuffles and a bfp16 stream's pushes / flushes: GemmQ's dequant II 46
// -> 40 per 8 panels without them). Every op reads v: where v is loaded each iteration of a loop bound by its
// registers' reuse (the Q4_0 GemmQd dequant's loop of 4 iterations: II 36 -> 38), rep8_t.
[[clang::always_inline]] inline aie::vector<bfloat16, 64> rep8(aie::vector<bfloat16, 32> v, int e)
{
    using V = aie::vector<bfloat16, 32>;
    const v16int32 x = (v16int32)(v32bfloat16)v;
    return aie::concat(V((v32bfloat16)bcst_shuffle<64>(x, 2 * e, T16_8x4)),
                       V((v32bfloat16)bcst_shuffle<64>(x, 2 * e + 1, T16_8x4)));
}

// rep8 by the 128-bit piece repeated 4 times (vextbcst.128: no L_RM_PORT) and two 8x8 transposes: 3 mv ops, v read
// once
[[clang::always_inline]] inline aie::vector<bfloat16, 64> rep8_t(aie::vector<bfloat16, 32> v, int e)
{
    const v32bfloat16 b = (v32bfloat16)broadcast_elem_128((v16int32)(v32bfloat16)v, e);
    return aie::concat(aie::vector<bfloat16, 32>(::shuffle(b, b, T16_8x8_lo)),
                       aie::vector<bfloat16, 32>(::shuffle(b, b, T16_8x8_hi)));
}

// 8 bf16 -> 64 lanes, each repeated 8 times (lane 8 i + j = s_i): rep8 (aie::transpose of grow_replicate<64> takes 3
// ops; three zips cost 20 - 60 more cycles per call in gdn's and Q2_K's loops)
[[clang::always_inline]] inline aie::vector<bfloat16, 64> rep8(aie::vector<bfloat16, 8> s8)
{
    return rep8(s8.template grow<32>(), 0);
}

// 16 bf16 (rows 0 .. 15 of one group) -> the two 64-lane scale vectors of rows 0 .. 7 and 8 .. 15, lane 8 i + j = s_i:
// rep8 of both pieces, 4 mv ops (zips: 7 shuffles, Q4_K's header expansion 2.5% slower)
[[clang::always_inline]] inline void rep8x2(aie::vector<bfloat16, 16> s16, aie::vector<bfloat16, 64> &D0,
                                            aie::vector<bfloat16, 64> &D1)
{
    const aie::vector<bfloat16, 32> v = s16.template grow<32>();
    D0 = rep8(v, 0);
    D1 = rep8(v, 1);
}

// rep8x2 by rep8_t (6 mv ops, s16 read twice)
[[clang::always_inline]] inline void rep8x2_t(aie::vector<bfloat16, 16> s16, aie::vector<bfloat16, 64> &D0,
                                              aie::vector<bfloat16, 64> &D1)
{
    const aie::vector<bfloat16, 32> v = s16.template grow<32>();
    D0 = rep8_t(v, 0);
    D1 = rep8_t(v, 1);
}

// 8 bf16 -> 32 lanes, each repeated 4 times (lane 4 i + j = v[i]): the 128-bit piece repeated and T16_4x8 (lane 4 c + r
// = lane 8 r + c), one vextbcstshfl.128 (Peano fuses aie::transpose of grow_replicate<32> into the same op)
[[clang::always_inline]] inline aie::vector<bfloat16, 32> rep4(aie::vector<bfloat16, 8> v)
{
    return aie::vector<bfloat16, 32>((v32bfloat16)bcst_shuffle<128>((v16int32)(v32bfloat16)v.template grow<32>(), 0,
                                                                    T16_4x8));
}

// 16 bf16 -> 64 lanes, each repeated 4 times: rep4 of both 128-bit pieces, 2 mv ops (two zips, or aie::transpose of
// grow_replicate<64>: 3)
[[clang::always_inline]] inline aie::vector<bfloat16, 64> rep4(aie::vector<bfloat16, 16> v)
{
    using V = aie::vector<bfloat16, 32>;
    const v16int32 x = (v16int32)(v32bfloat16)v.template grow<32>();
    return aie::concat(V((v32bfloat16)bcst_shuffle<128>(x, 0, T16_4x8)),
                       V((v32bfloat16)bcst_shuffle<128>(x, 1, T16_4x8)));
}

namespace detail {
// 4 values repeated (lane 4 i + k = value k, as broadcast_elem_128 leaves them) -> rows of 8 (lanes 8 k .. 8 k + 7 =
// value k): T32_8x4_lo / hi, lane 8 k + i = lane 4 i + k
[[clang::always_inline]] inline aie::vector<float, 32> spread4(v16int32 x)
{
    using V = aie::vector<int32, 16>;
    return aie::concat(V(::shuffle(x, x, T32_8x4_lo)), V(::shuffle(x, x, T32_8x4_hi))).template cast_to<float>();
}
}  // namespace detail

// lanes 4 e .. 4 e + 3 of v (its 128-bit piece e < 4) -> rows of 8 (lanes 8 r .. 8 r + 7 = v[4 e + r]): the piece as a
// 128-bit element 4 times (vextbcst), spread
[[clang::always_inline]] inline aie::vector<float, 32> rep8_t(aie::vector<float, 16> v, int e)
{
    return detail::spread4(broadcast_elem_128((v16int32)(v16float)v, e));
}

// rep8_t of the 128-bit piece e by its two 64-bit pieces, each repeated and shuffled by T32_8x2 (evens, odds): 2
// vextbcstshfl.64, which write x registers (a result for the accumulators: rep8_t)
[[clang::always_inline]] inline aie::vector<float, 32> rep8(aie::vector<float, 16> v, int e)
{
    using V = aie::vector<int32, 16>;
    const v16int32 x = (v16int32)(v16float)v;
    return aie::concat(V(bcst_shuffle<64>(x, 2 * e, T32_8x2)), V(bcst_shuffle<64>(x, 2 * e + 1, T32_8x2)))
        .template cast_to<float>();
}

// 8 fp32 -> 64 lanes, lane 8 q + k = v[q]: rep8 of both 128-bit pieces, 4 mv ops into x registers (a result for the
// accumulators: rep8_t)
[[clang::always_inline]] inline aie::vector<float, 64> rep8(aie::vector<float, 8> v)
{
    const aie::vector<float, 16> g = v.template grow<16>();
    return aie::concat(rep8(g, 0), rep8(g, 1));
}

// rep8 by v[0 .. 3] and v[4 .. 7] each as a 128-bit element 4 times (vextbcst), spread: 6 ops, which write
// accumulators as well (three zips took 7 shuffles and more cycles)
[[clang::always_inline]] inline aie::vector<float, 64> rep8_t(aie::vector<float, 8> v)
{
    const aie::vector<float, 16> g = v.template grow<16>();
    return aie::concat(rep8_t(g, 0), rep8_t(g, 1));
}

// ---------------------------------------------------------------------------------------------
// Interleaved lanes
// ---------------------------------------------------------------------------------------------

// integer codes (bytes lo) zipped with exponent bytes hi -> 64 bf16, lane i = lo[i] | hi[i] << 8 (hi 0x43: 128 + code,
// exact): T8_2x64_lo / hi
template <typename V>
[[clang::always_inline]] inline aie::vector<bfloat16, 64> zip_b16(V lo, aie::vector<uint8, 64> hi)
{
    auto [u, v] = aie::interleave_zip(lo, hi, 1);
    return aie::concat(u, v).template cast_to<bfloat16>();
}

// 16 rows of two 32-bit words (the planar prefill gather's weight objects: row r's at p + 8 r) -> word ii's: 1 mv op
// (T32_16x2_lo / hi)
[[clang::always_inline]] inline aie::vector<uint8, 64> unzip_words(const uint8_t *__restrict p, int ii)
{
    const v16int32 a = aie::load_v<16>((const int32 __aie_dm_resource_a *)p),
                   b = aie::load_v<16>((const int32 __aie_dm_resource_a *)(p + 64));
    return aie::vector<int32, 16>(::shuffle(a, b, ii ? T32_16x2_hi : T32_16x2_lo)).template cast_to<uint8>();
}

// unzip_words of 8 nibbles a word, a byte per nibble: the shuffle of the packed rows (2 of unpacked ones), and the
// unpacks take load slots
[[clang::always_inline]] inline aie::vector<uint8, 128> unzip_nibbles(const uint8_t *__restrict p, int ii)
{
    return aie::unpack(unzip_words(p, ii).template cast_to<uint4>());
}

// two vectors of 8 32-bit words -> 32 bf16: lanes 0 .. 15 the words' low halves, a's and b's interleaved (a0 b0 a1 b1
// ..), lanes 16 .. 31 their high halves: T32_2x16_lo, then T16_16x2 (evens, odds), 2 mv ops (aie::interleave_zip of
// the loads, concat, filter_even and filter_odd: 3)
template <typename T>
[[clang::always_inline]] inline aie::vector<bfloat16, 32> zip8_halves(aie::vector<T, 8> a, aie::vector<T, 8> b)
{
    static_assert(sizeof(T) == 4);
    const v16int32 x = aie::vector<int32, 16>(a.template cast_to<int32>().template grow<16>()),
                   y = aie::vector<int32, 16>(b.template cast_to<int32>().template grow<16>());
    return aie::vector<bfloat16, 32>(::shuffle((v32bfloat16)::shuffle(x, y, T32_2x16_lo), T16_16x2));
}

// fp32 lane pairs (2 i, 2 i + 1) of a then b, summed -> lane i of 16: their even and odd lanes (T32_16x2_lo / hi, as
// row8_sum's first step) added. aie::interleave_unzip of 512-bit vectors selects the two modes with fewer mode moves
// than ::shuffle (GemmQ's pairs epilogue: 681 vs 705 cycles); the zip of two such sums' 128-bit pieces likewise
// (interleave_zip by 4: T128_2x4_lo / hi)
[[clang::always_inline]] inline aie::vector<float, 16> pair_sums(aie::vector<float, 16> a, aie::vector<float, 16> b)
{
    const auto [e, o] = aie::interleave_unzip(a, b, 1);
    return aie::add(e, o);
}

// ---------------------------------------------------------------------------------------------
// Rows of 8 lanes (4 rows in 32 lanes: attention rows, token slots)
// ---------------------------------------------------------------------------------------------

// Rotations of a whole register cross rows, and extracting a lane per row costs a vextbcst and a select each. The
// transposes do not: T16_4x8 (one register) and T32_4x8_lo / hi (a pair) put row r, column c in lane 4 c + r, so a row
// lies on the lanes = r mod 4 and rotations by multiples of 4 lanes reduce rows without mixing them; T16_8x4 / T32_8x4
// (lane 8 k + i = lane 4 i + k) bring 4 values, each in the lanes of its residue, back to rows of 8. No vshuffle mode
// keeps a 16-bit lane in its row of 8 and moves every lane to another pair, so bf16 needs at least 5 permutes and 3
// maxima (row8_max takes 8 mv-slot ops; the extraction form took 14). aie::interleave_unzip and interleave_zip of
// 128-bit vectors (8 bf16, 4 fp32) go lane by lane (a vextract and a vpush per lane): a reduction tree down to them
// costs 39 mv ops where row8_reduce takes 4.

// per row r (lanes 8 r .. 8 r + 7): the maximum of its 8 lanes, in all 8. bf16, N = 16 or 32 (one register):
// rotations by 16, 8, 4 lanes of the transpose. fp32, N = 32: the maximum of a pair's two transposes (columns 0 .. 3,
// 4 .. 7), then rotations by 8 and 4. N = 64: two such pairs' maxima, columns c and c + 2 of both by T256_2x2_lo / hi
// (lanes 0 .. 7 / 8 .. 15 of each), c and c + 1 by a rotation of 4 lanes (rows 0 .. 3 in lanes 0 .. 3, rows 4 .. 7 in
// lanes 8 .. 11)
template <typename T, unsigned N>
[[clang::always_inline]] inline aie::vector<T, N> row8_max(aie::vector<T, N> v)
{
    if constexpr (std::is_same_v<T, bfloat16>) {
        static_assert(N == 16 || N == 32);
        v32bfloat16 x = ::shuffle((v32bfloat16)v.template grow<32>(), T16_4x8);
        x = ::max(x, shift_bytes(x, x, 32));
        x = ::max(x, shift_bytes(x, x, 16));
        x = ::max(x, shift_bytes(x, x, 8));
        return aie::vector<bfloat16, 32>(::shuffle(x, T16_8x4)).template extract<N>(0);
    } else if constexpr (N == 32) {
        const aie::vector<int32, 32> i = v.template cast_to<int32>();
        const v16int32 a = i.template extract<16>(0), b = i.template extract<16>(1);
        v16int32 x = fmax16_chain(::shuffle(a, b, T32_4x8_lo), ::shuffle(a, b, T32_4x8_hi));
        x = fmax16_chain(x, shift_bytes(x, x, 32));
        return detail::spread4(fmax16_chain(x, shift_bytes(x, x, 16)));
    } else {
        static_assert(N == 64);
        const aie::vector<int32, 64> i = v.template cast_to<int32>();
        const v16int32 r0 = i.template extract<16>(0), r1 = i.template extract<16>(1), r2 = i.template extract<16>(2),
                       r3 = i.template extract<16>(3);
        const v16int32 s01 = fmax16_chain(::shuffle(r0, r1, T32_4x8_lo), ::shuffle(r0, r1, T32_4x8_hi));
        const v16int32 s23 = fmax16_chain(::shuffle(r2, r3, T32_4x8_lo), ::shuffle(r2, r3, T32_4x8_hi));
        const v16int32 t = fmax16_chain(::shuffle(s01, s23, T256_2x2_lo), ::shuffle(s01, s23, T256_2x2_hi));
        const v16int32 m = fmax16_chain(t, shift_bytes(t, t, 16));
        return aie::concat(detail::spread4(broadcast_elem_128(m, 0)), detail::spread4(broadcast_elem_128(m, 2)));
    }
}

// per row r < 4 (lanes 8 r ..): the sum of its 8 lanes in lane 4 r (row8_inv's layout; the other lanes partial sums),
// added as ((0 + 1) + (2 + 3)) + ((4 + 5) + (6 + 7)): the even and odd lanes of the pair (T32_16x2: lane 4 r + m holds
// row r's pair m), then rotations by 1 and 2 lanes within each row's 4
[[clang::always_inline]] inline aie::vector<float, 16> row8_sum(aie::vector<float, 32> v)
{
    using V = aie::vector<float, 16>;
    const v16float a = v.template extract<16>(0), b = v.template extract<16>(1);
    V s = aie::add(V(::shuffle(a, b, T32_16x2_lo)), V(::shuffle(a, b, T32_16x2_hi)));
    s = aie::add(s, V(shift_bytes((v16float)s, (v16float)s, 4)));
    return aie::add(s, V(shift_bytes((v16float)s, (v16float)s, 8)));
}

// lanes 8 r .. 8 r + 7 = 1 / v[4 r] (r < 4, row8_sum's layout): 4 scalar inverses (aie::inv of a vector takes one per
// lane), each broadcast from its register, two rows a register by a select
[[clang::always_inline]] inline aie::vector<float, 32> row8_inv(aie::vector<float, 16> v)
{
    const auto pair = [&](int r) __attribute__((always_inline)) {
        const aie::vector<float, 16> lo = aie::broadcast<float, 16>(aie::inv(v[4 * r])),
                                     hi = aie::broadcast<float, 16>(aie::inv(v[4 * r + 4]));
        return aie::select(lo, hi, aie::mask<16>::from_uint32(0xFF00u));
    };
    return aie::concat(pair(0), pair(2));
}

// the lanes of rows lo .. hi - 1 among the 4 rows s0 .. s0 + 3 in 32 lanes (row s0 + r: lanes 8 r .. 8 r + 7), a mask
[[clang::always_inline]] inline uint32_t row8_mask(int s0, int lo, int hi)
{
    const int a = lo - s0 < 0 ? 0 : lo - s0, b = hi - s0 > 4 ? 4 : hi - s0;
    return a >= b ? 0u : (b == 4 ? ~0u : (1u << (8 * b)) - 1u) & ~((1u << (8 * a)) - 1u);
}

namespace detail {
// a reduction step of row8_reduce: the maximum (fmax16_chain per 16 lanes) or the sum
template <bool Max, unsigned N>
[[clang::always_inline]] inline aie::vector<float, N> max_or_add(aie::vector<float, N> a, aie::vector<float, N> b)
{
    if constexpr (!Max) {
        return aie::add(a, b);
    } else if constexpr (N <= 16) {
        const v16int32 x = (v16int32)a.template grow<16>().template cast_to<int32>(),
                       y = (v16int32)b.template grow<16>().template cast_to<int32>();
        return aie::vector<int32, 16>(fmax16_chain(x, y)).template cast_to<float>().template extract<N>(0);
    } else {
        return aie::concat(max_or_add<Max, N / 2>(a.template extract<N / 2>(0), b.template extract<N / 2>(0)),
                           max_or_add<Max, N / 2>(a.template extract<N / 2>(1), b.template extract<N / 2>(1)));
    }
}
}  // namespace detail

// 64 fp32 lanes (q, k) = 8 rows of 8: each row reduced (max or sum, added as row8_sum) -> lane q of 8. Each row's
// maximum in its 8 lanes: row8_max (one transposed chain, not row8_reduce then rep8)
template <bool Max>
[[clang::always_inline]] inline aie::vector<float, 8> row8_reduce(aie::vector<float, 64> v)
{
    auto [e1, o1] = aie::interleave_unzip(v.template extract<32>(0), v.template extract<32>(1), 1);
    aie::vector<float, 32> r1 = detail::max_or_add<Max>(e1, o1);
    auto [e2, o2] = aie::interleave_unzip(r1.template extract<16>(0), r1.template extract<16>(1), 1);
    aie::vector<float, 16> r2 = detail::max_or_add<Max>(e2, o2);
    auto [e3, o3] = aie::interleave_unzip(r2.template extract<8>(0), r2.template extract<8>(1), 1);
    return detail::max_or_add<Max>(e3, o3);
}

// 64 bf16 lanes = 8 rows of 8 -> each row's maximum in lane r < 8: the 8x8 transpose (T16_8x8_lo / hi: row r, column c
// in lane 8 c + r) maximized over its halves, then rotations by 16 and 8 lanes, 4 mv ops
template <bool Max>
[[clang::always_inline]] inline aie::vector<bfloat16, 8> row8_reduce(aie::vector<bfloat16, 64> v)
{
    static_assert(Max, "bf16 rows: maxima");
    const v32bfloat16 a = v.template extract<32>(0), b = v.template extract<32>(1);
    v32bfloat16 x = ::max(::shuffle(a, b, T16_8x8_lo), ::shuffle(a, b, T16_8x8_hi));
    x = ::max(x, shift_bytes(x, x, 32));
    return aie::vector<bfloat16, 32>(::max(x, shift_bytes(x, x, 16))).template extract<8>(0);
}

// the first lane of each row of 8 (64 fp32 lanes -> 8, lane r = v[8 r]): T32_4x8_lo of each register pair puts lanes
// 0, 8, 16, 24 in lanes 0 .. 3, T128_2x4_lo joins them, 3 mv ops (filter_even three times: 4)
[[clang::always_inline]] inline aie::vector<float, 8> row8_first(aie::vector<float, 64> v)
{
    const aie::vector<int32, 64> i = v.template cast_to<int32>();
    const v16int32 a = ::shuffle(i.template extract<16>(0), i.template extract<16>(1), T32_4x8_lo),
                   b = ::shuffle(i.template extract<16>(2), i.template extract<16>(3), T32_4x8_lo);
    return aie::vector<int32, 16>(::shuffle(a, b, T128_2x4_lo)).template cast_to<float>().template extract<8>(0);
}

// the maximum of lanes 0 .. K - 1 of 16 fp32 lanes (K a power of 2), in all 16: rotations by K / 2 .. 1 leave it in
// lane 0 (in every lane for K = 16), then a broadcast
template <unsigned K = 16>
[[clang::always_inline]] inline aie::vector<float, 16> lanes_max(aie::vector<float, 16> v)
{
    static_assert(K >= 2 && K <= 16 && (K & (K - 1)) == 0);
    v16int32 x = (v16int32)v.template cast_to<int32>();
    if constexpr (K == 16)
        x = fmax16_chain(x, shift_bytes(x, x, 32));
    if constexpr (K >= 8)
        x = fmax16_chain(x, shift_bytes(x, x, 16));
    if constexpr (K >= 4)
        x = fmax16_chain(x, shift_bytes(x, x, 8));
    const aie::vector<float, 16> m = aie::vector<int32, 16>(fmax16_chain(x, shift_bytes(x, x, 4))).template cast_to<float>();
    if constexpr (K == 16)
        return m;
    else
        return aie::broadcast<float, 16>(m[0]);
}

// 16 consecutive rows of a run of tiles of R rows (8 <= R <= 16), each tile's rows in lanes 0 .. R - 1 of a vector:
// rows A .. R - 1 of x's tile (A < R), then the first rows of y's (the next tile's); constant lane shifts
template <int R, int A, typename T>
[[clang::always_inline]] inline aie::vector<T, 16> join_rows(aie::vector<T, 16> x, aie::vector<T, 16> y)
{
    static_assert(8 <= R && R <= 16 && 0 <= A && A < R && 16 - (R - A) <= R);
    if constexpr (R == 16 && A == 0)
        return x;
    else if constexpr (R == 16)
        return aie::shuffle_down_fill(x, y, A);
    else
        return aie::shuffle_down_fill(aie::shuffle_up(x, 16 - R), y, A + 16 - R);
}

}  // namespace al
