// fp32 on the bf16 vector unit (namespace al): compares and maxima from the bits, products through bf16 hi / lo parts,
// 1 / rms, the native LUTs. Functions with variants (exp2, reciprocal, expm1, softplus, sigmoid, SiLU, GELU) are generated per
// contract in operators/kmath/.
#pragma once

#include <aie_api/aie.hpp>

namespace al {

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
        return aie::concat(fmax(a.template extract<N / 2>(0), b.template extract<N / 2>(0)),
                           fmax(a.template extract<N / 2>(1), b.template extract<N / 2>(1)));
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
    split2(x, hi, lo);
    return aie::mac(aie::mul(hi, c), lo, c);
}

// x * C for an fp32 constant C = Hi + Lo given as its bf16 parts (three products)
template <float Hi, float Lo, unsigned N>
[[clang::always_inline]] inline aie::vector<float, N> mul_hilo(aie::vector<float, N> x)
{
    const aie::vector<bfloat16, N> l_hi = aie::broadcast<bfloat16, N>(Hi);
    const aie::vector<bfloat16, N> l_lo = aie::broadcast<bfloat16, N>(Lo);
    aie::vector<bfloat16, N> hi, lo;
    split2(x, hi, lo);
    return aie::mac(aie::mac(aie::mul(hi, l_hi), lo, l_hi), hi, l_lo).template to_vector<float>();
}

// x * log2(e)
template <unsigned N>
[[clang::always_inline]] inline aie::vector<float, N> log2e(aie::vector<float, N> x)
{
    return mul_hilo<1.4453125f, -0.00262451171875f>(x);
}

// a * b for fp32 a, b via bf16 hi / lo splits (~2^-16 relative error)
template <unsigned N>
[[clang::always_inline]] inline aie::vector<float, N> mulff(aie::vector<float, N> a, aie::vector<float, N> b)
{
    aie::vector<bfloat16, N> a_hi, a_lo, b_hi, b_lo;
    split2(a, a_hi, a_lo);
    split2(b, b_hi, b_lo);
    return aie::mac(aie::mac(aie::mul(a_hi, b_hi), a_hi, b_lo), a_lo, b_hi).template to_vector<float>();
}

// ... of a b that a loop keeps, split (split2) before it: the compiler repeats an invariant operand's conversions in the
// loop (gemma4's o / l: II 14, here 8)
template <unsigned N>
[[clang::always_inline]] inline aie::vector<float, N> mulff(aie::vector<float, N> a, aie::vector<bfloat16, N> b_hi,
                                                            aie::vector<bfloat16, N> b_lo)
{
    aie::vector<bfloat16, N> a_hi, a_lo;
    split2(a, a_hi, a_lo);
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
        aie::store_v(out, mulff(aie::load_v<L>(in), a));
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
    split2(a, ah, al);
    split2(b, bh, bl);
    split2(c, ch, cl);
    split2(s, sh, sl);
    o0 = aie::msc(aie::msc(aie::msc(aie::mac(aie::mac(aie::mul(ah, ch), ah, cl), al, ch), bh, sh), bh, sl), bl, sh);
    o1 = aie::mac(aie::mac(aie::mac(aie::mac(aie::mac(aie::mul(ah, sh), ah, sl), al, sh), bh, ch), bh, cl), bl, ch);
}

// The bf16 hi / lo parts of an fp32 value, in every lane: x * v = x * hi + x * lo to ~2^-16 for a
// bf16 x. (A scale rounded to bf16 alone is off by up to 0.4% in every element at once: a 1 / rms
// that way shifts the scores of a whole K vector.)
template <unsigned N>
[[clang::always_inline]] inline void bf16_hilo(float v, aie::vector<bfloat16, N> &hi, aie::vector<bfloat16, N> &lo)
{
    split2(aie::broadcast<float, N>(v), hi, lo);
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
        return inv_sqrt_eps<K>(aie::accum<accfloat, 16>(mulff(ss, aie::broadcast<float, 16>(1.0f / N))), eps);
}

// inv_rms of a length known at run time: inv_n = 1 / N (as inv_rms<N> for N not a power of two)
template <unsigned K>
[[clang::always_inline]] inline aie::vector<float, 16> inv_rms(aie::vector<float, 16> ss, float inv_n, float eps)
{
    return inv_sqrt_eps<K>(aie::accum<accfloat, 16>(mulff(ss, aie::broadcast<float, 16>(inv_n))), eps);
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
        return aie::concat(tanh_acc(a.template extract<N / 2>(0)), tanh_acc(a.template extract<N / 2>(1)));
    }
}

template <unsigned N>
[[clang::always_inline]] inline aie::vector<bfloat16, N> exp2_acc(aie::accum<accfloat, N> a)
{
    if constexpr (N == 16) {
        return ::exp2(a.to_native());
    } else {
        return aie::concat(exp2_acc(a.template extract<N / 2>(0)), exp2_acc(a.template extract<N / 2>(1)));
    }
}

// The gather bases of a table's two copies: lanes 4 n, 4 n + 1 hold tab_ab, lanes 4 n + 2, 4 n + 3 tab_cd (the
// pointers stay the callers' values: a gather's memory operand needs a base that traces to a pointer)
[[clang::always_inline]] inline v16int32 table_b16(const uint32_t *tab_ab, const uint32_t *tab_cd)
{
    return ::sel(broadcast_s32((long)tab_ab), broadcast_s32((long)tab_cd), 0xCCCC);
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
