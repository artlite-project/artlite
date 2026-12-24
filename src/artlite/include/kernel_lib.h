// Kernel helpers shared by the operators' templates (namespace al); the lane permutations are in shuffles.h (included
// here), math functions with variants (exp2, reciprocal, expm1, softplus, sigmoid, SiLU, GELU) are generated per
// contract in operators/kmath/.
//
// Included by operators.h, so every kernel gets them through the precompiled header, and a fused
// ELF (one translation unit for all its operators) has one copy. Everything is inline: a helper
// costs nothing unless a kernel calls it.
#pragma once

#include <aie_api/aie.hpp>

namespace al {

// ---------------------------------------------------------------------------------------------
// Scalar integer helpers
// ---------------------------------------------------------------------------------------------

// An int known at compile time: the consteval constructor makes a run-time value a compile error (al::load_rows' pitch,
// which would cost address arithmetic before every load)
struct iconst {
    int v;
    consteval iconst(int x) : v(x) {}
};

// t / D for 0 <= t < 65536 / D: a multiply and a shift (a signed division by a constant is a
// __divsi3 call on this core, an unsigned one a __muldi3 call)
template <int D>
[[clang::always_inline]] inline int div_small(int t)
{
    static_assert(D > 0 && D <= 256, "small divisors");
    if constexpr ((D & (D - 1)) == 0)
        return t >> __builtin_ctz(D);
    else
        return (t * ((65536 + D - 1) / D)) >> 16;
}

// ---------------------------------------------------------------------------------------------
// Copies
// ---------------------------------------------------------------------------------------------

// dst[0 .. N) = src[0 .. N) in vectors of V elements (N a multiple of V). Walked pointers pipeline
// at II 1 (one load, one store per bundle); a loop that indexes both as base + i shares one index
// register between them and ran at II 6-9. Up to 8 loads (of 64 bytes or less) the copy is
// unrolled: the compiler keeps a short constant loop as a zero-overhead loop (~180 bytes, also in
// minsize code), while straight-line code takes ~8 bytes per load and 2-7 cycles less. Not beyond:
// when dst and src are offsets of one base (r, r + 1024) the straight-line accesses take an offset
// register each (a movxm per access) and lose to the loop from ~10 loads on. When both addresses
// need arithmetic, computing src before the call saves a bundle (register allocation).
// (Pointer helpers are templates on the pointee type: a __aie_dm_resource_x qualifier is an
// address space, and a plain T * parameter casts it away.)
template <int N, int V, typename TD, typename TS>
[[clang::always_inline]] inline void copy(TD *__restrict dst, const TS *__restrict src)
{
    static_assert(N % V == 0, "whole vectors");
    constexpr int LOADS = N / V * ((V * int(sizeof(TS)) + 63) / 64);
    AIE_LOOP_UNROLL(LOADS <= 8 ? N / V : 1)
    for (int i = 0; i < N / V; i++) {
        aie::store_v(dst, aie::load_v<V>(src));
        src += V;
        dst += V;
    }
}

// N bytes of whatever src holds to dst, in vectors of V bytes (``copy``)
template <int N, int V>
[[clang::always_inline]] inline void copy_bytes(void *__restrict dst, const void *__restrict src)
{
    copy<N, V>(static_cast<uint8_t *>(dst), static_cast<const uint8_t *>(src));
}

// dst[0 .. N) = 0 in vectors of V elements: walked, II 1 per 64-byte store (indexed dst + i: II 3-4); up to 16 stores
// unrolled (Peano keeps a short constant loop rolled, a ZOL whose setup pads the body to 112 B: 9 stores' loop 148 B)
template <int N, int V, typename T>
[[clang::always_inline]] inline void zero(T *__restrict dst)
{
    static_assert(N % V == 0, "whole vectors");
    constexpr int STORES = N / V * ((V * int(sizeof(T)) + 63) / 64);
    AIE_LOOP_UNROLL(STORES <= 16 ? N / V : 1)
    for (int i = 0; i < N / V; i++) {
        aie::store_v(dst, aie::zeros<T, V>());
        dst += V;
    }
}

// ---------------------------------------------------------------------------------------------
// Banks and addresses
// ---------------------------------------------------------------------------------------------

// p accessed through data-memory bank R: the __aie_dm_resource qualifier, an address space that the scheduler pairs
// loads and stores by. The data and its type stay the same. (C++ has no named cast between address spaces.)
template <aie_dm_resource R, typename T>
[[clang::always_inline]] inline aie_dm_resource_set_t<T, R> *bank(T *p)
{
    return (aie_dm_resource_set_t<T, R> *)p;
}

// The pointer whose address a 32-bit word holds (a command's or a state word: the host or another core wrote it), and
// a pointer's address as such a word
template <typename T>
[[clang::always_inline]] inline T *addr(int32_t w)
{
    return reinterpret_cast<T *>(static_cast<intptr_t>(w));
}
template <typename T>
[[clang::always_inline]] inline int32_t word(T *p)
{
    return static_cast<int32_t>(reinterpret_cast<intptr_t>(p));
}

// The A-byte-aligned block that holds p (A a power of 2), and p's lane in it (in elements of T): an aligned vector load
// or store at down(p) covers p at lane(p). (Peano folds the & -A into such loads, which ignore an address's low bits.
// Take the lane from lane(p), not as p - down(p): Peano does not fold that difference back to p's low bits)
template <int A, typename T>
[[clang::always_inline]] inline T *down(T *p)
{
    static_assert(A > 0 && (A & (A - 1)) == 0);
    return addr<T>(word(p) & -A);
}
template <int A, typename T>
[[clang::always_inline]] inline int lane(T *p)
{
    static_assert(A > 0 && (A & (A - 1)) == 0);
    return (word(p) & (A - 1)) / static_cast<int>(sizeof(T));
}

// p + C n: group n of the groups of C elements from p on, the offset in one multiplication by C sizeof(T). (Peano
// scales an index by sizeof(T) after computing it, and does not fold the two constants of p + C n: a multiplication or
// shift by C, then one by sizeof(T). Use step where C or sizeof(T) is not a power of 2, e.g. panels.)
template <int C, typename T>
[[clang::always_inline]] inline T *step(T *p, int n)
{
    return reinterpret_cast<T (*)[C]>(p)[n];
}

// ---------------------------------------------------------------------------------------------
// fp32 compares, maxima, signs and powers of two from the bits
// ---------------------------------------------------------------------------------------------

// aie_api emulates fp32 compares (an accfloat subtraction rounded to bf16, then a bf16 compare: a difference below the
// normals compares as 0), max / min (that compare and a select: per 16 lanes 4 mv-slot ops, a vec op, a conversion and
// ~10 cycles), 0 - x (through an accumulator) and products. The bits order fp32 values instead: as signed integers like
// the floats except where both are negative (reversed there), as unsigned ones the non-negative values below the
// negative ones, each by magnitude. Against a scalar c one integer op is exact: for c >= 0 the signed order (a negative
// x lies below c in both), for c < 0 the unsigned one reversed (c a compile-time constant: fconst). No NaNs; -0 equals
// +0 in the compares, max(-0, +0) = +0.
namespace detail {
template <unsigned N>
[[clang::always_inline]] inline aie::vector<int32, N> ibits(aie::vector<float, N> x)
{
    return x.template cast_to<int32>();
}

template <unsigned N>
[[clang::always_inline]] inline aie::vector<uint32, N> ubits(aie::vector<float, N> x)
{
    return x.template cast_to<uint32>();
}

[[clang::always_inline]] inline int ibits(float c)
{
    const int k = __builtin_bit_cast(int, c);
    return k == int(0x80000000u) ? 0 : k;  // (-0 as +0)
}
}  // namespace detail

// An fp32 scalar known at compile time (its bits, -0 as +0): the consteval constructor makes a run-time value a compile
// error where c's sign picks the op (a run-time c would branch)
struct fconst {
    int k;
    consteval fconst(float c)
        : k(__builtin_bit_cast(int, c) == int(0x80000000u) ? 0 : __builtin_bit_cast(int, c))
    {
    }
};

// max(a, b) of two vectors' bits in 3 ops: vmax_lt.32's cmp (a < b), flipped where its maximum is negative (both are),
// selects
[[clang::always_inline]] inline v16int32 fmax16(v16int32 a, v16int32 b)
{
    unsigned int cmp;
    const v16int32 hi = ::max_lt(a, b, cmp);
    return ::sel(a, b, cmp ^ ::lt(hi, ::broadcast_zero_to_v16int32()));
}

// 4 ops and a cycle shorter (the minimum beside the compare, no scalar xor after it): the steps of a reduction, where
// the chain is the cost
[[clang::always_inline]] inline v16int32 fmax16_chain(v16int32 a, v16int32 b)
{
    const v16int32 hi = ::max(a, b), lo = ::min(a, b);
    return ::sel(hi, lo, ::lt(hi, ::broadcast_zero_to_v16int32()));
}

// elementwise, any N (straight-line halves: minsize code keeps even a 2-trip loop rolled)
template <unsigned N>
[[clang::always_inline]] inline aie::vector<float, N> fmax(aie::vector<float, N> a, aie::vector<float, N> b)
{
    if constexpr (N <= 16) {
        const v16int32 x = (v16int32)a.template grow<16>().template cast_to<int32>(),
                       y = (v16int32)b.template grow<16>().template cast_to<int32>();
        return aie::vector<int32, 16>(fmax16(x, y)).template cast_to<float>().template extract<N>(0);
    } else {
        return aie::concat(fmax<N / 2>(a.template extract<N / 2>(0), b.template extract<N / 2>(0)),
                           fmax<N / 2>(a.template extract<N / 2>(1), b.template extract<N / 2>(1)));
    }
}

// max(x, c), min(x, c) for a constant c: one op (c's sign picks the order)
template <unsigned N>
[[clang::always_inline]] inline aie::vector<float, N> fmax(aie::vector<float, N> x, fconst c)
{
    if (c.k >= 0)
        return aie::max(detail::ibits(x), aie::broadcast<int32, N>(c.k)).template cast_to<float>();
    return aie::min(detail::ubits(x), aie::broadcast<uint32, N>(c.k)).template cast_to<float>();
}

template <unsigned N>
[[clang::always_inline]] inline aie::vector<float, N> fmin(aie::vector<float, N> x, fconst c)
{
    if (c.k >= 0)
        return aie::min(detail::ibits(x), aie::broadcast<int32, N>(c.k)).template cast_to<float>();
    return aie::max(detail::ubits(x), aie::broadcast<uint32, N>(c.k)).template cast_to<float>();
}

// min(max(x, -c), c) for c >= 0 (any value: no branch): two ops
template <unsigned N>
[[clang::always_inline]] inline aie::vector<float, N> fclamp(aie::vector<float, N> x, float c)
{
    const int k = detail::ibits(c);
    const aie::vector<int32, N> y = aie::min(detail::ibits(x), aie::broadcast<int32, N>(k));
    return aie::min(y.template cast_to<uint32>(), aie::broadcast<uint32, N>(uint32(k) | 0x80000000u)).template cast_to<float>();
}

// x < c, x > c, x >= c for a constant c: one compare
template <unsigned N>
[[clang::always_inline]] inline aie::mask<N> flt(aie::vector<float, N> x, fconst c)
{
    if (c.k > 0)
        return aie::lt(detail::ibits(x), aie::broadcast<int32, N>(c.k));
    return aie::lt(aie::broadcast<uint32, N>(uint32(c.k) | 0x80000000u), detail::ubits(x));
}

template <unsigned N>
[[clang::always_inline]] inline aie::mask<N> fgt(aie::vector<float, N> x, fconst c)
{
    if (c.k >= 0)
        return aie::lt(aie::broadcast<int32, N>(c.k), detail::ibits(x));
    return aie::lt(detail::ubits(x), aie::broadcast<uint32, N>(c.k));
}

template <unsigned N>
[[clang::always_inline]] inline aie::mask<N> fge(aie::vector<float, N> x, fconst c)
{
    if (c.k > 0)
        return aie::ge(detail::ibits(x), aie::broadcast<int32, N>(c.k));
    return aie::ge(aie::broadcast<uint32, N>(uint32(c.k) | 0x80000000u), detail::ubits(x));
}

// -|x|: the sign bit set, one op
template <unsigned N>
[[clang::always_inline]] inline aie::vector<float, N> fnabs(aie::vector<float, N> x)
{
    return aie::bit_or(detail::ibits(x), aie::broadcast<int32, N>(int(0x80000000u))).template cast_to<float>();
}

// x 2^K: K added to the exponent bits (one integer add), exact while x and x 2^K are normal (aie::mul by a power of two
// runs the emulated fp32 product, 9 bf16 products). For x >= 0 and K < 0, fmax(ldexp<K>(x), 0.0f) also takes 0 and what
// falls below the normals to +0.
template <int K, unsigned N>
[[clang::always_inline]] inline aie::vector<float, N> ldexp(aie::vector<float, N> x)
{
    return aie::add(detail::ibits(x), aie::broadcast<int32, N>(K * (1 << 23))).template cast_to<float>();
}

// x 2^k, k known at run time
template <unsigned N>
[[clang::always_inline]] inline aie::vector<float, N> ldexp(aie::vector<float, N> x, int k)
{
    return aie::add(detail::ibits(x), aie::broadcast<int32, N>(k << 23)).template cast_to<float>();
}

// ---------------------------------------------------------------------------------------------
// fp32 arithmetic through bf16 hi / lo splits (the vector unit multiplies bf16 into fp32)
// ---------------------------------------------------------------------------------------------

// The bf16 hi / lo parts of fp32 x: x = hi + lo to ~2^-16 (x - hi is exact in fp32); of an accumulator, the second
// form, or split2_msc (the lo part as one msc(x, hi, 1): the same values) where that one schedules better
template <unsigned N>
[[clang::always_inline]] inline void split2(aie::vector<float, N> x, aie::vector<bfloat16, N> &hi, aie::vector<bfloat16, N> &lo)
{
    hi = aie::accum<accfloat, N>(x).template to_vector<bfloat16>();
    lo = aie::accum<accfloat, N>(aie::sub(x, aie::accum<accfloat, N>(hi).template to_vector<float>())).template to_vector<bfloat16>();
}

template <unsigned N>
[[clang::always_inline]] inline void split2(aie::accum<accfloat, N> x, aie::vector<bfloat16, N> &hi, aie::vector<bfloat16, N> &lo)
{
    hi = x.template to_vector<bfloat16>();
    lo = aie::accum<accfloat, N>(aie::sub(x.template to_vector<float>(), aie::accum<accfloat, N>(hi).template to_vector<float>()))
             .template to_vector<bfloat16>();
}

template <unsigned N>
[[clang::always_inline]] inline void split2_msc(aie::accum<accfloat, N> x, aie::vector<bfloat16, N> &hi, aie::vector<bfloat16, N> &lo)
{
    hi = x.template to_vector<bfloat16>();
    lo = aie::msc(x, hi, aie::broadcast<bfloat16, N>(1.0f)).template to_vector<bfloat16>();
}

// x * c for an exact bf16 c without the emulated fp32 multiply (~2^-16 rel. error)
template <unsigned N>
[[clang::always_inline]] inline aie::accum<accfloat, N> mulc(aie::vector<float, N> x, aie::vector<bfloat16, N> c)
{
    aie::vector<bfloat16, N> hi, lo;
    split2<N>(x, hi, lo);
    return aie::mac(aie::mul(hi, c), lo, c);
}

// x * C for an fp32 constant C = Hi + Lo given as its bf16 parts (three products)
template <unsigned N, float Hi, float Lo>
[[clang::always_inline]] inline aie::vector<float, N> mul_hilo(aie::vector<float, N> x)
{
    const aie::vector<bfloat16, N> l_hi = aie::broadcast<bfloat16, N>(Hi);
    const aie::vector<bfloat16, N> l_lo = aie::broadcast<bfloat16, N>(Lo);
    aie::vector<bfloat16, N> hi, lo;
    split2<N>(x, hi, lo);
    return aie::mac(aie::mac(aie::mul(hi, l_hi), lo, l_hi), hi, l_lo).template to_vector<float>();
}

// x * log2(e)
template <unsigned N>
[[clang::always_inline]] inline aie::vector<float, N> log2e(aie::vector<float, N> x)
{
    return mul_hilo<N, 1.4453125f, -0.00262451171875f>(x);
}

// a * b for fp32 a, b via bf16 hi / lo splits (~2^-16 relative error)
template <unsigned N>
[[clang::always_inline]] inline aie::vector<float, N> mulff(aie::vector<float, N> a, aie::vector<float, N> b)
{
    aie::vector<bfloat16, N> a_hi, a_lo, b_hi, b_lo;
    split2<N>(a, a_hi, a_lo);
    split2<N>(b, b_hi, b_lo);
    return aie::mac(aie::mac(aie::mul(a_hi, b_hi), a_hi, b_lo), a_lo, b_hi).template to_vector<float>();
}

// ... of a b that a loop keeps, split (split2) before it: the compiler repeats an invariant operand's conversions in the
// loop (gemma4's o / l: II 14, here 8)
template <unsigned N>
[[clang::always_inline]] inline aie::vector<float, N> mulff(aie::vector<float, N> a, aie::vector<bfloat16, N> b_hi,
                                                            aie::vector<bfloat16, N> b_lo)
{
    aie::vector<bfloat16, N> a_hi, a_lo;
    split2<N>(a, a_hi, a_lo);
    return aie::mac(aie::mac(aie::mul(a_hi, b_hi), a_hi, b_lo), a_lo, b_hi).template to_vector<float>();
}

// out = in a for N vectors of L fp32 (mulff), walked. in and out may be one buffer (each vector is read before it is
// written): as distinct parameters a store and the next iteration's load are independent (II 8, the bound; through one
// pointer the store holds back the next load)
template <int N, unsigned L>
[[clang::always_inline]] inline void scale(const float *__restrict in, float *__restrict out, aie::vector<float, L> a)
{
    AIE_PREPARE_FOR_POSTPIPELINING
    for (int i = 0; i < N; i++) {
        aie::store_v(out, mulff<L>(aie::load_v<L>(in), a));
        in += L;
        out += L;
    }
}

// A rotation of fp32 pairs: o0 = a c - b s, o1 = a s + b c, each the six products of two mulff in one accumulator
// (each operand split once)
template <unsigned N>
[[clang::always_inline]] inline void rot2(aie::vector<float, N> a, aie::vector<float, N> b, aie::vector<float, N> c,
                                          aie::vector<float, N> s, aie::accum<accfloat, N> &o0, aie::accum<accfloat, N> &o1)
{
    aie::vector<bfloat16, N> ah, al, bh, bl, ch, cl, sh, sl;
    split2<N>(a, ah, al);
    split2<N>(b, bh, bl);
    split2<N>(c, ch, cl);
    split2<N>(s, sh, sl);
    o0 = aie::msc(aie::msc(aie::msc(aie::mac(aie::mac(aie::mul(ah, ch), ah, cl), al, ch), bh, sh), bh, sl), bl, sh);
    o1 = aie::mac(aie::mac(aie::mac(aie::mac(aie::mac(aie::mul(ah, sh), ah, sl), al, sh), bh, ch), bh, cl), bl, ch);
}

// The bf16 hi / lo parts of an fp32 value, in every lane: x * v = x * hi + x * lo to ~2^-16 for a
// bf16 x. (A scale rounded to bf16 alone is off by up to 0.4% in every element at once: a 1 / rms
// that way shifts the scores of a whole K vector.)
template <unsigned N>
[[clang::always_inline]] inline void bf16_hilo(float v, aie::vector<bfloat16, N> &hi, aie::vector<bfloat16, N> &lo)
{
    split2<N>(aie::broadcast<float, N>(v), hi, lo);
}

// 1 / sqrt(ms + eps) in lanes 0 .. K - 1 (the others 0): one scalar invsqrt per lane
template <unsigned K>
[[clang::always_inline]] inline aie::vector<float, 16> inv_sqrt_eps(aie::accum<accfloat, 16> ms, float eps)
{
    const aie::vector<float, 16> m = aie::add(ms, aie::accum<accfloat, 16>(aie::broadcast<float, 16>(eps))).template to_vector<float>();
    aie::vector<float, 16> r = aie::zeros<float, 16>();
    AIE_LOOP_UNROLL_FULL
    for (unsigned i = 0; i < K; i++)
        r[i] = aie::invsqrt(m[i]);
    return r;
}

// 1 / sqrt(ss / N + eps) of the sums of squares ss of N values, lanes 0 .. K - 1 (the others 0). The scalar unit has
// no floating point (a scalar product or sum is a soft-float call, ~1 KB of program memory each), so the mean and eps
// go through vector lanes: ss / N exact by the exponent for N a power of two (ldexp; a sum of 0 stays 0), else mulff's
// products (~2^-16). Several sums at once share that chain (8 tokens' norms: ~280 cycles less than 8 scalar calls).
template <unsigned N, unsigned K>
[[clang::always_inline]] inline aie::vector<float, 16> inv_rms(aie::vector<float, 16> ss, float eps)
{
    if constexpr (N == 1)
        return inv_sqrt_eps<K>(aie::accum<accfloat, 16>(ss), eps);
    else if constexpr ((N & (N - 1)) == 0)
        return inv_sqrt_eps<K>(aie::accum<accfloat, 16>(fmax(ldexp<-__builtin_ctz(N)>(ss), 0.0f)), eps);
    else
        return inv_sqrt_eps<K>(aie::accum<accfloat, 16>(mulff<16>(ss, aie::broadcast<float, 16>(1.0f / N))), eps);
}

// inv_rms of a length known at run time: inv_n = 1 / N (as inv_rms<N> for N not a power of two)
template <unsigned K>
[[clang::always_inline]] inline aie::vector<float, 16> inv_rms(aie::vector<float, 16> ss, float inv_n, float eps)
{
    return inv_sqrt_eps<K>(aie::accum<accfloat, 16>(mulff<16>(ss, aie::broadcast<float, 16>(inv_n))), eps);
}

// inv_rms of a run-time length 2^k (as inv_rms<N> for N a power of two)
template <unsigned K>
[[clang::always_inline]] inline aie::vector<float, 16> inv_rms_k(aie::vector<float, 16> ss, int k, float eps)
{
    return inv_sqrt_eps<K>(aie::accum<accfloat, 16>(fmax(ldexp(ss, -k), 0.0f)), eps);
}

// one sum
template <unsigned N>
[[clang::always_inline]] inline float inv_rms(float ss, float eps)
{
    return inv_rms<N, 1>(aie::broadcast<float, 16>(ss), eps)[0];
}

[[clang::always_inline]] inline float inv_rms(float ss, float inv_n, float eps)
{
    return inv_rms<1>(aie::broadcast<float, 16>(ss), inv_n, eps)[0];
}

[[clang::always_inline]] inline float inv_rms_k(float ss, int k, float eps)
{
    return inv_rms_k<1>(aie::broadcast<float, 16>(ss), k, eps)[0];
}

// A row norm's state over T tokens: per token its sum of squares in 32 lanes (ss), then the tokens' 1 / rms as bf16
// hi and lo (inv; lane 8 t + e: token t's), computed from the sums folded to 8 lanes a token in fp32 (fold, in inv's
// place)
template <int T>
struct norm_state {
    float ss[32 * T];
    union {
        float fold[64];
        struct {
            bfloat16 hi[64], lo[64];
        } inv;
    };
};

// ---------------------------------------------------------------------------------------------
// LUT activations (exp2, reciprocal, SiLU, GELU, sigmoid in software: operators/kmath/; the hardware vexp2
// is the chord 2^n (1 + f): up to +6% on bf16 inputs; vtanh is a coarse LUT)
// ---------------------------------------------------------------------------------------------

// vtanh / vexp2 of an fp32 accumulator (16 lanes per instruction; the LUTs take the argument truncated
// to bf16)
template <unsigned N>
[[clang::always_inline]] inline aie::vector<bfloat16, N> tanh_acc(aie::accum<accfloat, N> a)
{
    if constexpr (N == 16) {
        return ::tanh(a.to_native());
    } else {
        return aie::concat(tanh_acc<N / 2>(a.template extract<N / 2>(0)), tanh_acc<N / 2>(a.template extract<N / 2>(1)));
    }
}

template <unsigned N>
[[clang::always_inline]] inline aie::vector<bfloat16, N> exp2_acc(aie::accum<accfloat, N> a)
{
    if constexpr (N == 16) {
        return ::exp2(a.to_native());
    } else {
        return aie::concat(exp2_acc<N / 2>(a.template extract<N / 2>(0)), exp2_acc<N / 2>(a.template extract<N / 2>(1)));
    }
}

// The gather bases of a table's two copies: lanes 4 n, 4 n + 1 hold tab_ab, lanes 4 n + 2, 4 n + 3 tab_cd (the
// pointers stay the callers' values: a gather's memory operand needs a base that traces to a pointer)
[[clang::always_inline]] inline v16int32 table_b16(const uint32_t *tab_ab, const uint32_t *tab_cd)
{
    return ::sel(broadcast_s32((long)tab_ab), broadcast_s32((long)tab_cd), 0xCCCC);
}

}  // namespace al

#include "shuffles.h"  // lane permutations (after the helpers above, which they use)

namespace al {

// ---------------------------------------------------------------------------------------------
// bfp16ebs8 MMUL operands
// ---------------------------------------------------------------------------------------------

using BV = aie::block_vector<bfp16ebs8, 64>;  // one 8x8 panel
using MM8 = aie::mmul<8, 8, 8, bfp16ebs8, bfp16ebs8>;

// One 8x8 panel in memory, as the block streams read and write it: 72 bytes, per row of 8 values a block of 9 bytes
// (the shared exponent, then 8 mantissas). A buffer of panels is an array of panel: p + n is the panel n after p.
// (aie_api's bfp16ebs8 only tags the block vectors and the MMUL's operands; on Peano its sizeof is 9.)
struct panel {
    uint8_t bytes[72];
    // the shared exponent of row r's block
    [[clang::always_inline]] uint8_t &exponent(int r) { return bytes[9 * r]; }
    // row r's block (its exponent, then its 8 mantissas)
    [[clang::always_inline]] uint8_t *block(int r) { return bytes + 9 * r; }
    [[clang::always_inline]] const uint8_t *block(int r) const { return bytes + 9 * r; }
};

// N panels from a 64-byte boundary on (where a panel stream may start), padded to the next one: one slot of a buffer
// that holds groups of panels in turn
template <int N>
struct alignas(64) panels {
    panel p[N];
};

// N panels from src to dst, and N panels of zeros, in vectors of V bytes (V 16 where a panel's address is a multiple of
// 16 bytes only)
template <int N, int V = 32>
[[clang::always_inline]] inline void copy_panels(panel *__restrict dst, const panel *__restrict src)
{
    copy_bytes<72 * N, V>(dst, src);
}
template <int N, int V = 32>
[[clang::always_inline]] inline void zero_panels(panel *__restrict dst)
{
    zero<72 * N, V>(dst->bytes);
}

// One panel from src to dst in 18 words: panels every 72 bytes are 8-byte aligned only (no vectors)
[[clang::always_inline]] inline void copy_panel(panel *__restrict dst, const panel *__restrict src)
{
    uint32_t *__restrict d = reinterpret_cast<uint32_t *>(dst);
    const uint32_t *__restrict s = reinterpret_cast<const uint32_t *>(src);
    AIE_LOOP_UNROLL_FULL
    for (int k = 0; k < 18; k++)
        d[k] = s[k];
}

// Panel streams: BV values popped or pushed in order from a panel pointer on, through bank R (BInR: its loads may move
// across other accesses)
template <aie_dm_resource R = aie_dm_resource::none>
struct BIn : aie::block_vector_input_buffer_stream<bfp16ebs8, 64, R> {
    [[clang::always_inline]] BIn(const panel *p)
        : aie::block_vector_input_buffer_stream<bfp16ebs8, 64, R>(reinterpret_cast<const bfp16ebs8 *>(p)) {}
};
template <aie_dm_resource R = aie_dm_resource::none>
struct BInR : aie::block_vector_restrict_input_buffer_stream<bfp16ebs8, 64, R> {
    [[clang::always_inline]] BInR(const panel *p)
        : aie::block_vector_restrict_input_buffer_stream<bfp16ebs8, 64, R>(reinterpret_cast<const bfp16ebs8 *>(p)) {}
};
template <aie_dm_resource R = aie_dm_resource::none>
struct BOut : aie::block_vector_output_buffer_stream<bfp16ebs8, 64, R> {
    [[clang::always_inline]] BOut(panel *p)
        : aie::block_vector_output_buffer_stream<bfp16ebs8, 64, R>(reinterpret_cast<bfp16ebs8 *>(p)) {}
};

// The 8 block exponents of a panel, all e (a mantissa m then has the value m 2^(e - 133))
[[clang::always_inline]] inline v8int8 e8(int e)
{
    v2int32 v;
    v[0] = e * 0x01010101;
    v[1] = e * 0x01010101;
    return (v8int8)v;
}

// -I as a bfp16 panel (diagonal mantissa -64 at exponent 127: value m 2^(E - 133) = -1). The mantissas are an array
// that a load reads: a v64int8 constant would be built lane by lane (64 vpush).
[[clang::always_inline]] inline BV neg_eye()
{
    alignas(64) static const int8_t d_[64] = {
        -64, 0, 0, 0, 0, 0, 0, 0, 0, -64, 0, 0, 0, 0, 0, 0, 0, 0, -64, 0, 0, 0, 0, 0, 0, 0, 0, -64, 0, 0, 0, 0,
        0, 0, 0, 0, -64, 0, 0, 0, 0, 0, 0, 0, 0, -64, 0, 0, 0, 0, 0, 0, 0, 0, -64, 0, 0, 0, 0, 0, 0, 0, 0, -64,
    };
    static const v8int8 e_ = {127, 127, 127, 127, 127, 127, 127, 127};
    v64bfp16ebs8 n;
    n.mantissa = aie::load_v<64>(d_);
    n.exponent = e_;
    return BV(n);
}

// +I as a bfp16 panel
[[clang::always_inline]] inline BV eye()
{
    alignas(64) static const int8_t d_[64] = {
        64, 0, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 0, 0,
        0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 64,
    };
    static const v8int8 e_ = {127, 127, 127, 127, 127, 127, 127, 127};
    v64bfp16ebs8 n;
    n.mantissa = aie::load_v<64>(d_);
    n.exponent = e_;
    return BV(n);
}

// x -> hi = bfp16(x), lo = bfp16(x - hi); x - hi is exact on the MMUL as x + hi (-I)^T
[[clang::always_inline]] inline void split_hilo(aie::accum<accfloat, 64> x, const BV &nI, BV &hi, BV &lo)
{
    hi = x.template to_vector<bfp16ebs8>();
    MM8 t(x);
    t.mac(hi, aie::op_transpose(nI));
    lo = t.to_accum().template to_vector<bfp16ebs8>();
}

// x (32 lanes: rows 0 .. 3 of 8) -> the MMUL A panel [bfp16(x); bfp16(x - bfp16(x))]: rows 4 .. 7 the lo parts, ~14
// bits below each block's maximum (decode inputs of 4 token slots, attention queries)
[[clang::always_inline]] inline BV hilo4(aie::accum<accfloat, 32> x, const BV &nI)
{
    const aie::accum<accfloat, 64> xx = aie::concat(x, x);
    MM8 t(xx);
    t.mac(xx.template to_vector<bfp16ebs8>(), aie::op_transpose(nI));  // xx - hi exactly
    return aie::concat(x, t.to_accum().template extract<32>(1)).template to_vector<bfp16ebs8>();
}

// ---------------------------------------------------------------------------------------------
// Attention: V records from exact values, partial softmax sums
// ---------------------------------------------------------------------------------------------

// A V record of 8 positions is per d-block a panel of 8 blocks, one per dim over the positions (the K-axis of P V is
// the positions). Re-encoding a record whenever a position joins rounds its earlier positions again with an exponent
// that later values raised: what a position sees would depend on later positions and on rolled-back ones. So an
// open record's values stay exact (bf16 rows [d-block nd][position 8][8]) and its panels are encoded from them, up to
// the position that reads them.

// (nd: the d-blocks of a record. The loops of a run-time nd are pipelined for MIN iterations on (default 32): nd >= MIN;
// a template ND > 0 is the count, known at compile time.)

// 32 scores of a softmax step, then the two passes' P and f in their place (kmath.p_pass1 / p_pass2, layout "inplace"):
// a, then pf.P and pf.f in bf16
union pstep {
    float a[32];
    struct {
        bfloat16 P[32], f[32];
    } pf;
};

// A record's V panels -> its rows (exact: a bfp16 value has 8 significant bits)
[[clang::always_inline]] inline void v_rows(const panel *__restrict rec, bfloat16 *__restrict rows, int nd)
{
    BIn<> vi(rec);
    AIE_LOOP_NO_UNROLL
    for (int db = 0; db < nd; db++) {
        MM8 t(aie::zeros<accfloat, 64>());
        t.mac(eye(), aie::op_transpose(vi.pop()));  // [position][dim]
        aie::store_v(rows + 64 * db, t.to_accum().template to_vector<bfloat16>());
    }
}

// A position's V (src: 8 nd bf16) into its row of a record's rows (dst: the row's first 8 values)
template <int ND = 0, int MIN = 32>
[[clang::always_inline]] inline void v_put(bfloat16 *__restrict dst, const bfloat16 *__restrict src, int nd)
{
    if constexpr (ND > 0) {
        for (int db = 0; db < ND; db++)
            aie::store_v(dst + 64 * db, aie::load_v<8>(src + 8 * db));
    } else {  // (walked pointers: II 1; an index shared by both: II 4. Under minsize the walked loop is not pipelined)
        AIE_PREPARE_FOR_POSTPIPELINING
        AIE_LOOP_MIN_ITERATION_COUNT(MIN)
        for (int db = 0; db < nd; db++, dst += 64, src += 8)
            aie::store_v(dst, aie::load_v<8>(src));
    }
}

// rows, those from position n on as zeros -> the record's V panels
template <int MIN = 32>
[[clang::always_inline]] inline void v_enc(const bfloat16 *__restrict rows, panel *__restrict rec, int nd, int n)
{
    BOut<> o(rec);
    const aie::mask<64> keep = aie::mask<64>::from_uint64(n < 8 ? (1ull << (8 * n)) - 1 : ~0ull);
    AIE_PREPARE_FOR_POSTPIPELINING
    AIE_LOOP_MIN_ITERATION_COUNT(MIN)
    for (int db = 0; db < nd; db++) {
        const aie::vector<bfloat16, 64> pd = aie::select(aie::zeros<bfloat16, 64>(), aie::load_v<64>(rows + 64 * db), keep);
        o.push(aie::accum<accfloat, 64>(aie::transpose(pd, 8, 8)).template to_vector<bfp16ebs8>());
    }
}

// row (ND * 8 fp32) -> row r of the stage [d-block ND][r 8][8]; up to 16 blocks unrolled (64-112 B less than the
// pipelined ZOL; 32 blocks: 32 B more)
template <int ND>
[[clang::always_inline]] inline void stage_row(const float *__restrict row, float *__restrict st, int r)
{
    float *__restrict d = st + 8 * r;
    AIE_LOOP_UNROLL(ND <= 16 ? ND : 1)
    for (int db = 0; db < ND; db++) {
        aie::store_v(d, aie::load_v<8>(row));
        row += 8;
        d += 64;
    }
}

// the stage [d-block ND][r 8][8] -> per d-block the hi panel and the lo panel: one stream (hi, lo per d-block), or
// two ([hi panels ND | lo panels ND], the lo ones at out + ND)
template <int ND, bool INTERLEAVED>
[[clang::always_inline]] inline void encode_hilo(const float *__restrict st, panel *__restrict out)
{
    const BV nI = neg_eye();
    BOut<> ho(out);
    if constexpr (INTERLEAVED) {
        for (int db = 0; db < ND; db++) {
            BV h, l;
            split_hilo(aie::accum<accfloat, 64>(aie::load_v<64>(st)), nI, h, l);
            ho.push(h);
            ho.push(l);
            st += 64;
        }
    } else {
        BOut<> lo(out + ND);
        for (int db = 0; db < ND; db++) {
            BV h, l;
            split_hilo(aie::accum<accfloat, 64>(aie::load_v<64>(st)), nI, h, l);
            ho.push(h);
            lo.push(l);
            st += 64;
        }
    }
}

// the stage [d-block ND][r 8][8] -> per d-block the single bfp16 panel; up to 8 blocks unrolled (16 B and ~30 cycles
// less; 16 blocks: 130-180 B more)
template <int ND>
[[clang::always_inline]] inline void encode_panel(const float *__restrict st, panel *__restrict out)
{
    BOut<> o(out);
    AIE_LOOP_UNROLL(ND <= 8 ? ND : 1)
    for (int db = 0; db < ND; db++) {
        o.push(aie::accum<accfloat, 64>(aie::load_v<64>(st)).template to_vector<bfp16ebs8>());
        st += 64;
    }
}

// The V panel of d-block db of 8 tokens' rows (bf16, HD per row): per dim of the 8 a block over the positions
template <int HD>
[[clang::always_inline]] inline BV vpan(const bfloat16 *__restrict v, int db)
{
    const aie::vector<bfloat16, 64> pd = load_rows<8, 8>(v + 8 * db, HD);  // [position][dim]
    return aie::accum<accfloat, 64>(aie::transpose(pd, 8, 8)).template to_vector<bfp16ebs8>();
}

// C += A (hi + lo) B (hi + lo)^T: three products (a, b: hi and lo panels)
[[clang::always_inline]] inline void mm3(MM8 &c, const BV &ah, const BV &al_, const BV &bh, const BV &bl)
{
    c.mac(ah, aie::op_transpose(bh));
    c.mac(ah, aie::op_transpose(bl));
    c.mac(al_, aie::op_transpose(bh));
}

// x (64 fp32) -> the panels hi, lo (bfp16 of the 8 x 8 block, 8 values per block along the lanes' fast axis) pushed at out
[[clang::always_inline]] inline void push2(aie::accum<accfloat, 64> x, const BV &nI, panel *out)
{
    BV h, l;
    split_hilo(x, nI, h, l);
    BOut<> po(out);
    po.push(h);
    po.push(l);
}

// y = yi + yi (a0 - 1) + yw a1 over n >= MIN blocks of 32 lanes (yi, y: one buffer, read before written; a0 - 1, a1
// per lane as bf16 hi + lo: per term the three products of mulff, all six on yi in one accumulator): two partial
// softmax sums merged, or one rescaled (a1 = 0). A row whose factor is 1 keeps its values exactly (y a0 as a product
// would truncate them to 16 bits: a row's numbers would depend on whether another row of its vector rescaled).
template <int MIN = 32>
[[clang::always_inline]] inline void merge(const float __aie_dm_resource_a *__restrict yi, float *__restrict y,
                                           const float __aie_dm_resource_b *__restrict yw, aie::vector<float, 32> a0,
                                           aie::vector<float, 32> a1, int n)
{
    aie::vector<bfloat16, 32> a0h, a0l, a1h, a1l;
    split2<32>(aie::sub(a0, aie::broadcast<float, 32>(1.0f)), a0h, a0l);
    split2<32>(a1, a1h, a1l);
    AIE_PREPARE_FOR_POSTPIPELINING
    AIE_LOOP_MIN_ITERATION_COUNT(MIN)
    for (int db = 0; db < n; db++) {
        const aie::vector<float, 32> u = aie::load_v<32>(yi), w = aie::load_v<32>(yw);
        yi += 32;
        yw += 32;
        aie::vector<bfloat16, 32> uh, ul, wh, wl;
        split2<32>(u, uh, ul);
        split2<32>(w, wh, wl);
        aie::accum<accfloat, 32> acc(u);
        acc = aie::mac(acc, uh, a0h);
        acc = aie::mac(acc, uh, a0l);
        acc = aie::mac(acc, ul, a0h);
        acc = aie::mac(acc, wh, a1h);
        acc = aie::mac(acc, wh, a1l);
        acc = aie::mac(acc, wl, a1h);
        aie::store_v(y, acc.template to_vector<float>());
        y += 32;
    }
}

// Flash attention's rows whose maximum grew (64 lanes: 8 rows of 8): mn = max(m, rm) (rm: the rows' group maxima),
// m := mn, o (ND blocks of 64 fp32) and l scaled by 2^(m - mn) (exp2: the kernel's 2^x of 64 fp32). mn is stored and l
// scaled before o's loop, so nothing stays live across it (II 8; 14 with mn held for a store after it).
template <int ND, typename E>
[[clang::always_inline]] inline void rescale(float *__restrict o, float *__restrict pl, float *__restrict pm,
                                             const float *__restrict prm, E exp2)
{
    const aie::vector<float, 64> m = aie::load_v<64>(pm);
    const aie::vector<float, 64> mn = fmax(m, aie::load_v<64>(prm));
    aie::store_v(pm, mn);
    const aie::vector<float, 64> a = exp2(aie::sub(m, mn));
    aie::store_v(pl, mulff<64>(aie::load_v<64>(pl), a));
    scale<ND>(o, o, a);
}

// fp32 c broadcast where it is used: its bits pass through a volatile scalar, so the compiler sees no constant. Peano's
// GlobalISel materializes every constant at a function's entry (it runs no Localizer pass), so a constant used after a
// call stays live across the call and is spilled: 4 stores and 4 loads per call for a 16-lane fp32 constant in
// accumulator form. This costs one scalar store and load instead. For out-of-line functions only: in a loop it is
// rebuilt every iteration.
template <unsigned N>
[[clang::always_inline]] inline aie::vector<float, N> late(float c)
{
    volatile int k = __builtin_bit_cast(int, c);
    return aie::broadcast<float, N>(__builtin_bit_cast(float, int(k)));
}

}  // namespace al
