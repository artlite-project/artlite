// fp32 on the bf16 vector unit (namespace al): maxima and compares from the bits, products through bf16 hi / lo parts,
// 1 / rms, the native LUTs. Functions with variants (exp2, reciprocal, expm1, softplus, sigmoid, SiLU, GELU) are generated per
// contract in operators/kmath/.
#pragma once

#include "arith.h"
#include "loops.h"

namespace al {

// ---------------------------------------------------------------------------------------------
// fp32 maxima, compares, signs and powers of two from the bits
// ---------------------------------------------------------------------------------------------

// The vector unit compares integers and bf16, not fp32. An fp32 compare through the accumulators (a subtraction rounded to
// bf16, then a bf16 compare) takes 4 mv-slot ops, a vec op, a conversion and ~10 cycles per 16 lanes, and takes a
// difference below the normals for 0. The bits order fp32 values instead: as signed integers like the floats except where
// both are negative (reversed there), as unsigned ones the non-negative values below the negative ones, each by magnitude.
// Against a scalar c one integer op is exact: for c >= 0 the signed order (a negative x lies below c in both), for c < 0 the
// unsigned one reversed (c a compile-time constant: fconst). No NaNs; -0 equals +0 in the compares, max(-0, +0) = +0.

// An fp32 scalar known at compile time (its bits, -0 as +0): the consteval constructor makes a run-time value a compile
// error where c's sign picks the op (a run-time c would branch)
struct fconst {
    int k;
    consteval fconst(float c)
        : k(__builtin_bit_cast(int, c) == int(0x80000000u) ? 0 : __builtin_bit_cast(int, c))
    {
    }
};

namespace detail {
// max(a, b) of two vectors' bits in 3 ops: vmax_lt.32's cmp (a < b), flipped where its maximum is negative (both are),
// selects
AL_INLINE v16int32 fmax(v16int32 a, v16int32 b)
{
    unsigned int cmp;
    const v16int32 hi = ::max_lt(a, b, cmp);
    return ::sel(a, b, cmp ^ ::lt(hi, broadcast_zero_to_v16int32()));
}

// 4 ops and a cycle shorter (the minimum beside the compare, no scalar xor after it)
AL_INLINE v16int32 fmax_chain(v16int32 a, v16int32 b)
{
    const v16int32 hi = ::max(a, b), lo = ::min(a, b);
    return ::sel(hi, lo, ::lt(hi, broadcast_zero_to_v16int32()));
}
}  // namespace detail

// elementwise
template <unsigned N>
AL_INLINE vec<float, N> max(vec<float, N> a, vec<float, N> b)
{
    return detail::zip_regs(a, b, [](v16float x, v16float y) AL_LAMBDA { return (v16float)detail::fmax((v16int32)x, (v16int32)y); });
}
// ... for the steps of a reduction, where the chain is the cost
template <unsigned N>
AL_INLINE vec<float, N> max_chain(vec<float, N> a, vec<float, N> b)
{
    return detail::zip_regs(a, b, [](v16float x, v16float y) AL_LAMBDA { return (v16float)detail::fmax_chain((v16int32)x, (v16int32)y); });
}

// max(x, c), min(x, c) for a constant c: one op (c's sign picks the order)
template <unsigned N>
AL_INLINE vec<float, N> max(vec<float, N> x, fconst c)
{
    return c.k >= 0 ? cast<float>(max(cast<int32>(x), c.k)) : cast<float>(min(cast<uint32>(x), c.k));
}
template <unsigned N>
AL_INLINE vec<float, N> min(vec<float, N> x, fconst c)
{
    return c.k >= 0 ? cast<float>(min(cast<int32>(x), c.k)) : cast<float>(max(cast<uint32>(x), c.k));
}

// min(max(x, -c), c) for c >= 0 (any value: no branch): two ops
template <unsigned N>
AL_INLINE vec<float, N> clamp(vec<float, N> x, float c)
{
    const int k = __builtin_bit_cast(int, c) & 0x7FFFFFFF;
    return cast<float>(min(cast<uint32>(min(cast<int32>(x), k)), uint32(k) | 0x80000000u));
}

// x < c, x > c, x >= c for a constant c: one compare
template <unsigned N>
AL_INLINE mask<N> lt(vec<float, N> x, fconst c)
{
    return c.k > 0 ? lt(cast<int32>(x), c.k) : lt(broadcast<uint32, N>(uint32(c.k) | 0x80000000u), cast<uint32>(x));
}
template <unsigned N>
AL_INLINE mask<N> gt(vec<float, N> x, fconst c)
{
    return c.k >= 0 ? lt(broadcast<int32, N>(c.k), cast<int32>(x)) : lt(cast<uint32>(x), c.k);
}
template <unsigned N>
AL_INLINE mask<N> ge(vec<float, N> x, fconst c)
{
    return c.k > 0 ? ge(cast<int32>(x), c.k) : ge(broadcast<uint32, N>(uint32(c.k) | 0x80000000u), cast<uint32>(x));
}

// x == c for a constant c: two ops (x + x is 0 as an integer for both zeros)
template <unsigned N>
AL_INLINE mask<N> eq(vec<float, N> x, fconst c)
{
    const vec<int32, N> k = cast<int32>(x);
    return c.k ? eq(k, c.k) : detail::compare(k, k, [](auto a, auto b) AL_LAMBDA { return ::eqz(::add(a, b)); });
}

// -|x|: the sign bit set, one op
template <unsigned N>
AL_INLINE vec<float, N> neg_abs(vec<float, N> x)
{
    return cast<float>(bit_or(cast<int32>(x), broadcast<int32, N>(int(0x80000000u))));
}

// x 2^k: k added to the exponent bits (one integer add), exact while x and x 2^k are normal. For x >= 0 and k < 0,
// max(ldexp(x, k), 0.0f) also takes 0 and results up to 2^-127 to +0, and those between 2^-127 and the normals to some value
// below 2^-126.
template <unsigned N>
AL_INLINE vec<float, N> ldexp(vec<float, N> x, int k)
{
    return cast<float>(add(cast<int32>(x), broadcast<int32, N>(k * (1 << 23))));
}

// ---------------------------------------------------------------------------------------------
// fp32 arithmetic through bf16 hi / lo splits (the vector unit multiplies bf16 into fp32)
// ---------------------------------------------------------------------------------------------

// The bf16 hi / lo parts of fp32 x: x = hi + lo to ~2^-16. split2_msc: the lo part as one msc(x, hi, 1), where that schedules
// better. The two differ in lo's last bit for an x that hi rounds up to a power of two: the adder aligns x to hi's exponent and
// drops x's last bit, the product's lies lower and keeps it
template <unsigned N>
AL_INLINE void split2(acc<N> x, vec<bfloat16, N> &hi, vec<bfloat16, N> &lo)
{
    hi = to_bf16(x);
    lo = to_bf16(sub(x, hi));
}
template <unsigned N>
AL_INLINE void split2(vec<float, N> x, vec<bfloat16, N> &hi, vec<bfloat16, N> &lo)
{
    split2(to_acc(x), hi, lo);
}
// ... of one value, in every lane: x * v = x * hi + x * lo to ~2^-16 for a bf16 x. (A scale rounded to bf16 alone is off by up
// to 0.4% in every element at once: a 1 / rms that way shifts the scores of a whole K vector.)
template <unsigned N>
AL_INLINE void split2(float v, vec<bfloat16, N> &hi, vec<bfloat16, N> &lo)
{
    split2(broadcast<float, N>(v), hi, lo);
}

template <unsigned N>
AL_INLINE void split2_msc(acc<N> x, vec<bfloat16, N> &hi, vec<bfloat16, N> &lo)
{
    hi = to_bf16(x);
    lo = to_bf16(msc(x, hi, broadcast<bfloat16, N>(1.0f)));
}

// x * c for an exact bf16 c without the emulated fp32 multiply (~2^-16 rel. error)
template <unsigned N>
AL_INLINE acc<N> mulc(vec<float, N> x, vec<bfloat16, N> c)
{
    vec<bfloat16, N> hi, lo;
    split2(x, hi, lo);
    return mac(mul(hi, c), lo, c);
}

// x * C for an fp32 constant C = Hi + Lo given as its bf16 parts (three products)
template <float Hi, float Lo, unsigned N>
AL_INLINE vec<float, N> mul_hilo(vec<float, N> x)
{
    const vec<bfloat16, N> l_hi = broadcast<bfloat16, N>(Hi);
    const vec<bfloat16, N> l_lo = broadcast<bfloat16, N>(Lo);
    vec<bfloat16, N> hi, lo;
    split2(x, hi, lo);
    return to_f32(mac(mac(mul(hi, l_hi), lo, l_hi), hi, l_lo));
}

// x * log2(e)
template <unsigned N>
AL_INLINE vec<float, N> log2e(vec<float, N> x)
{
    return mul_hilo<1.4453125f, -0.00262451171875f>(x);
}

// a * b for fp32 a, b via bf16 hi / lo splits (~2^-16 relative error)
template <unsigned N>
AL_INLINE vec<float, N> mulff(vec<float, N> a, vec<float, N> b)
{
    vec<bfloat16, N> a_hi, a_lo, b_hi, b_lo;
    split2(a, a_hi, a_lo);
    split2(b, b_hi, b_lo);
    return to_f32(mac(mac(mul(a_hi, b_hi), a_hi, b_lo), a_lo, b_hi));
}

template <unsigned N>
AL_INLINE vec<float, N> mulff(vec<float, N> a, float b)
{
    return mulff(a, broadcast<float, N>(b));
}

// ... of a b that a loop keeps, split (split2) before it: the compiler repeats an invariant operand's conversions in the
// loop (gemma4's o / l: II 14, here 8)
template <unsigned N>
AL_INLINE vec<float, N> mulff(vec<float, N> a, vec<bfloat16, N> b_hi, vec<bfloat16, N> b_lo)
{
    vec<bfloat16, N> a_hi, a_lo;
    split2(a, a_hi, a_lo);
    return to_f32(mac(mac(mul(a_hi, b_hi), a_hi, b_lo), a_lo, b_hi));
}

// c + a b (mulff's products in c's accumulator)
template <unsigned N>
AL_INLINE acc<N> macff(acc<N> c, vec<float, N> a, vec<float, N> b)
{
    vec<bfloat16, N> a_hi, a_lo, b_hi, b_lo;
    split2(a, a_hi, a_lo);
    split2(b, b_hi, b_lo);
    return mac(mac(mac(c, a_hi, b_hi), a_hi, b_lo), a_lo, b_hi);
}

// out = in a for N vectors of L fp32 (mulff), walked. in and out may be one buffer (each vector is read before it is
// written): as distinct parameters a store and the next iteration's load are independent (II 8, the bound; through one
// pointer the store holds back the next load)
template <int N, unsigned L>
AL_INLINE void scale(const float *__restrict in, float *__restrict out, vec<float, L> a)
{
    AIE_PREPARE_FOR_POSTPIPELINING
    for (int i = 0; i < N; i++) {
        store(out, mulff(load<L>(in), a));
        in += L;
        out += L;
    }
}

// A rotation of fp32 pairs: o0 = a c - b s, o1 = a s + b c, each the six products of two mulff in one accumulator
// (each operand split once)
template <unsigned N>
AL_INLINE void rot2(vec<float, N> a, vec<float, N> b, vec<float, N> c, vec<float, N> s, acc<N> &o0, acc<N> &o1)
{
    vec<bfloat16, N> ah, al, bh, bl, ch, cl, sh, sl;
    split2(a, ah, al);
    split2(b, bh, bl);
    split2(c, ch, cl);
    split2(s, sh, sl);
    o0 = msc(msc(msc(mac(mac(mul(ah, ch), ah, cl), al, ch), bh, sh), bh, sl), bl, sh);
    o1 = mac(mac(mac(mac(mac(mul(ah, sh), ah, sl), al, sh), bh, ch), bh, cl), bl, ch);
}

// 1 / sqrt(ms + eps) in lanes 0 .. K - 1 (the others 0): one scalar invsqrt per lane
template <unsigned K>
AL_INLINE vec<float, 16> inv_sqrt_eps(vec<float, 16> ms, float eps)
{
    const vec<float, 16> m = add(ms, broadcast<float, 16>(eps));
    vec<float, 16> r = zeros<float, 16>();
    detail::each<K>([&](auto i) AL_LAMBDA { r.set(i, ::invsqrt(m[i])); });
    return r;
}

// 1 / sqrt(ss / N + eps) of the sums of squares ss of N values, lanes 0 .. K - 1 (the others 0). The scalar unit has
// no floating point (a scalar product or sum is a soft-float call, ~1 KB of program memory each), so the mean and eps
// go through vector lanes: ss / N exact by the exponent for N a power of two (ldexp; a sum of 0 stays 0), else mulff's
// products (~2^-16). Several sums at once share that chain (8 tokens' norms: ~280 cycles less than 8 scalar calls).
template <unsigned N, unsigned K>
AL_INLINE vec<float, 16> inv_rms(vec<float, 16> ss, float eps)
{
    if constexpr (N == 1)
        return inv_sqrt_eps<K>(ss, eps);
    else if constexpr ((N & (N - 1)) == 0)
        return inv_sqrt_eps<K>(max(ldexp(ss, -__builtin_ctz(N)), 0.0f), eps);
    else
        return inv_sqrt_eps<K>(mulff(ss, broadcast<float, 16>(1.0f / N)), eps);
}

// inv_rms of a length known at run time: inv_n = 1 / N (as inv_rms<N> for N not a power of two)
template <unsigned K>
AL_INLINE vec<float, 16> inv_rms_n(vec<float, 16> ss, float inv_n, float eps)
{
    return inv_sqrt_eps<K>(mulff(ss, broadcast<float, 16>(inv_n)), eps);
}

// inv_rms of a run-time length 2^k (as inv_rms<N> for N a power of two)
template <unsigned K>
AL_INLINE vec<float, 16> inv_rms_k(vec<float, 16> ss, int k, float eps)
{
    return inv_sqrt_eps<K>(max(ldexp(ss, -k), 0.0f), eps);
}

// one sum
template <unsigned N>
AL_INLINE float inv_rms(float ss, float eps)
{
    return inv_rms<N, 1>(broadcast<float, 16>(ss), eps)[0];
}

AL_INLINE float inv_rms_n(float ss, float inv_n, float eps)
{
    return inv_rms_n<1>(broadcast<float, 16>(ss), inv_n, eps)[0];
}

AL_INLINE float inv_rms_k(float ss, int k, float eps)
{
    return inv_rms_k<1>(broadcast<float, 16>(ss), k, eps)[0];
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
AL_INLINE vec<bfloat16, N> tanh_acc(acc<N> a)
{
    if constexpr (N == 16)
        return ::tanh(a.a);
    else
        return concat(tanh_acc(extract<N / 2>(a, 0)), tanh_acc(extract<N / 2>(a, 1)));
}

template <unsigned N>
AL_INLINE vec<bfloat16, N> exp2_acc(acc<N> a)
{
    if constexpr (N == 16)
        return ::exp2(a.a);
    else
        return concat(exp2_acc(extract<N / 2>(a, 0)), exp2_acc(extract<N / 2>(a, 1)));
}

// fp32 c broadcast where it is used: its bits pass through a volatile scalar, so the compiler sees no constant. Peano's
// GlobalISel materializes every constant at a function's entry (it runs no Localizer pass), so a constant used after a
// call stays live across the call and is spilled: 4 stores and 4 loads per call for a 16-lane fp32 constant in
// accumulator form. This costs one scalar store and load instead. For out-of-line functions only: in a loop it is
// rebuilt every iteration.
template <unsigned N>
AL_INLINE vec<float, N> late(float c)
{
    volatile int k = __builtin_bit_cast(int, c);
    return broadcast<float, N>(__builtin_bit_cast(float, int(k)));
}

}  // namespace al
