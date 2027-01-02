// Arithmetic on vectors and accumulators (namespace al): sums, products into accumulators, maxima, compares and selections, bits
// and shifts, reductions. One op per 512-bit register (a 2048-bit accumulator for fp32 sums and products) where not said.
//
// bf16 and fp32 add on the accumulator unit: a sum of bf16 vectors is an fp32 one, rounded to bf16 once. Products go into
// accumulators: mul, mac and msc of bf16 into fp32 lanes, of 8-bit and 16-bit integers into int32 ones. Two products or sums
// on an accumulator in one instruction (addmac, mac2): panels.h. fp32 maxima, compares and products: fp32.h.
#pragma once

#include "vec.h"

namespace al {

namespace detail {
// op(a, b) per register, narrower vectors in the low lanes of one
template <typename T, unsigned N, typename F>
AL_INLINE vec<T, N> zip_regs(vec<T, N> a, vec<T, N> b, F op)
{
    constexpr unsigned L = lanes<T>;
    if constexpr (N < L) {
        return extract<N>(vec<T, L>(op(grow<L>(a).r[0], grow<L>(b).r[0])), 0);
    } else {
        vec<T, N> y;
        each<y.K>([&](auto k) AL_LAMBDA { y.r[k] = op(a.r[k], b.r[k]); });
        return y;
    }
}

// the lanes' mask of a compare cmp(a, b) per register
template <typename T, unsigned N, typename F>
AL_INLINE mask<N> compare(vec<T, N> a, vec<T, N> b, F cmp)
{
    constexpr unsigned L = lanes<T>;
    if constexpr (N < L) {
        return mask<N>(typename mask<N>::word(cmp(grow<L>(a).r[0], grow<L>(b).r[0])) & mask<N>::ALL);
    } else if constexpr (N == L) {
        return mask<N>(cmp(a.r[0], b.r[0]));
    } else {
        const auto word = [&](unsigned k) AL_LAMBDA -> uint32_t {  // (32 lanes from register k on)
            if constexpr (L == 32)
                return cmp(a.r[k], b.r[k]);
            else
                return uint32_t(cmp(a.r[k], b.r[k])) | uint32_t(cmp(a.r[k + 1], b.r[k + 1])) << 16;
        };
        if constexpr (N == 32)
            return mask<32>(word(0));
        else
            return mask<64>(word(0), word(64 / L / 2));
    }
}
}  // namespace detail

// ---------------------------------------------------------------------------------------------
// Sums
// ---------------------------------------------------------------------------------------------

template <unsigned N>
AL_INLINE acc<N> add(acc<N> a, acc<N> b)
{
    return extract<N>(acc<64>(::add(grow<64>(a).a, grow<64>(b).a)), 0);
}
template <unsigned N>
AL_INLINE acc<N> sub(acc<N> a, acc<N> b)
{
    return extract<N>(acc<64>(::sub(grow<64>(a).a, grow<64>(b).a)), 0);
}
template <typename T, unsigned N>
AL_INLINE acc<N> add(acc<N> a, vec<T, N> b)
{
    return add(a, acc<N>(b));
}
template <typename T, unsigned N>
AL_INLINE acc<N> sub(acc<N> a, vec<T, N> b)
{
    return sub(a, acc<N>(b));
}

template <typename T, unsigned N>
AL_INLINE vec<T, N> add(vec<T, N> a, vec<T, N> b)
{
    if constexpr (detail::integer<T>)
        return detail::zip_regs(a, b, [](auto x, auto y) AL_LAMBDA { return ::add(x, y); });
    else if constexpr (N < 8)
        return extract<N>(add(grow<8>(a), grow<8>(b)), 0);
    else if constexpr (std::is_same_v<T, float>)
        return to_f32(add(acc<N>(a), acc<N>(b)));
    else
        return to_bf16(add(acc<N>(a), acc<N>(b)));
}
template <typename T, unsigned N>
AL_INLINE vec<T, N> sub(vec<T, N> a, vec<T, N> b)
{
    if constexpr (detail::integer<T>)
        return detail::zip_regs(a, b, [](auto x, auto y) AL_LAMBDA { return ::sub(x, y); });
    else if constexpr (N < 8)
        return extract<N>(sub(grow<8>(a), grow<8>(b)), 0);
    else if constexpr (std::is_same_v<T, float>)
        return to_f32(sub(acc<N>(a), acc<N>(b)));
    else
        return to_bf16(sub(acc<N>(a), acc<N>(b)));
}

// a - b where m is set, a + b elsewhere
template <detail::integer T, unsigned N>
AL_INLINE vec<T, N> addsub(vec<T, N> a, vec<T, N> b, mask<N> m)
{
    static_assert(N == a.L, "whole registers");
    return ::addsub(a.r[0], b.r[0], m.bits);
}

// ... and one value in every lane
template <typename T, unsigned N>
AL_INLINE vec<T, N> add(vec<T, N> a, std::type_identity_t<T> b)
{
    return add(a, broadcast<T, N>(b));
}
template <typename T, unsigned N>
AL_INLINE vec<T, N> sub(vec<T, N> a, std::type_identity_t<T> b)
{
    return sub(a, broadcast<T, N>(b));
}
template <unsigned N>
AL_INLINE acc<N> add(acc<N> a, float b)
{
    return add(a, broadcast<float, N>(b));
}

// ---------------------------------------------------------------------------------------------
// Products
// ---------------------------------------------------------------------------------------------

// x y, -x y, c + x y and c - x y per lane, of bf16
template <unsigned N>
AL_INLINE acc<N> mul(vec<bfloat16, N> x, vec<bfloat16, N> y)
{
    if constexpr (N == 64)
        return mul_elem_64(v64bfloat16(x), v64bfloat16(y));
    else
        return extract<N>(acc<32>(mul_elem_32(grow<32>(x), grow<32>(y))), 0);
}
template <unsigned N>
AL_INLINE acc<N> negmul(vec<bfloat16, N> x, vec<bfloat16, N> y)
{
    if constexpr (N == 64)
        return negmul_elem_64(v64bfloat16(x), v64bfloat16(y));
    else
        return extract<N>(acc<32>(negmul_elem_32(grow<32>(x), grow<32>(y))), 0);
}
template <unsigned N>
AL_INLINE acc<N> mac(acc<N> c, vec<bfloat16, N> x, vec<bfloat16, N> y)
{
    if constexpr (N == 64)
        return mac_elem_64(v64bfloat16(x), v64bfloat16(y), c);
    else
        return extract<N>(acc<32>(mac_elem_32(grow<32>(x), grow<32>(y), grow<32>(c))), 0);
}
template <unsigned N>
AL_INLINE acc<N> msc(acc<N> c, vec<bfloat16, N> x, vec<bfloat16, N> y)
{
    if constexpr (N == 64)
        return msc_elem_64(v64bfloat16(x), v64bfloat16(y), c);
    else
        return extract<N>(acc<32>(msc_elem_32(grow<32>(x), grow<32>(y), grow<32>(c))), 0);
}

template <unsigned N>
AL_INLINE acc<N> mul(vec<bfloat16, N> x, bfloat16 y)
{
    return mul(x, broadcast<bfloat16, N>(y));
}
template <unsigned N>
AL_INLINE acc<N> mac(acc<N> c, vec<bfloat16, N> x, bfloat16 y)
{
    return mac(c, x, broadcast<bfloat16, N>(y));
}
template <unsigned N>
AL_INLINE acc<N> msc(acc<N> c, vec<bfloat16, N> x, bfloat16 y)
{
    return msc(c, x, broadcast<bfloat16, N>(y));
}

// x^2 and c + x^2 per lane
template <unsigned N>
AL_INLINE acc<N> mul_square(vec<bfloat16, N> x)
{
    return mul(x, x);
}
template <unsigned N>
AL_INLINE acc<N> mac_square(acc<N> c, vec<bfloat16, N> x)
{
    return mac(c, x, x);
}

// ... of integers: 64 lanes of 8 bits, 32 of 16
template <detail::integer X, detail::integer Y, unsigned N>
AL_INLINE iacc<N> mul(vec<X, N> x, vec<Y, N> y)
{
    static_assert(sizeof(X) == sizeof(Y) && sizeof(X) * N == 64);
    return extract<N>(iacc<64>(mul_elem_64(x, y)), 0);  // (16-bit operands: into lanes 0 .. 31)
}
template <detail::integer X, detail::integer Y, unsigned N>
AL_INLINE iacc<N> mac(iacc<N> c, vec<X, N> x, vec<Y, N> y)
{
    static_assert(sizeof(X) == sizeof(Y) && sizeof(X) * N == 64);
    return extract<N>(iacc<64>(mac_elem_64(x, y, grow<64>(c))), 0);
}
template <detail::integer X, detail::integer Y, unsigned N>
AL_INLINE iacc<N> msc(iacc<N> c, vec<X, N> x, vec<Y, N> y)
{
    static_assert(sizeof(X) == sizeof(Y) && sizeof(X) * N == 64);
    return extract<N>(iacc<64>(msc_elem_64(x, y, grow<64>(c))), 0);
}
template <detail::integer T, unsigned N>
AL_INLINE iacc<N> mul(vec<T, N> x, std::type_identity_t<T> y)
{
    return mul(x, broadcast<T, N>(y));
}
template <detail::integer T, unsigned N>
AL_INLINE iacc<N> mac(iacc<N> c, vec<T, N> x, std::type_identity_t<T> y)
{
    return mac(c, x, broadcast<T, N>(y));
}

// ---------------------------------------------------------------------------------------------
// Maxima, compares, selections
// ---------------------------------------------------------------------------------------------

// (bf16: -0 below +0)
template <typename T, unsigned N>
AL_INLINE vec<T, N> max(vec<T, N> a, vec<T, N> b)
    requires(!std::is_same_v<T, float>)
{
    return detail::zip_regs(a, b, [](auto x, auto y) AL_LAMBDA { return ::max(x, y); });
}
template <typename T, unsigned N>
AL_INLINE vec<T, N> min(vec<T, N> a, vec<T, N> b)
    requires(!std::is_same_v<T, float>)
{
    return detail::zip_regs(a, b, [](auto x, auto y) AL_LAMBDA { return ::min(x, y); });
}

// a < b, a >= b per lane, by the instruction's order: of bf16 -0 lies below +0 (x < 0 is lt(x, -0.0f))
template <typename T, unsigned N>
AL_INLINE mask<N> lt(vec<T, N> a, vec<T, N> b)
    requires(!std::is_same_v<T, float>)
{
    return detail::compare(a, b, [](auto x, auto y) AL_LAMBDA { return ::lt(x, y); });
}
template <typename T, unsigned N>
AL_INLINE mask<N> ge(vec<T, N> a, vec<T, N> b)
    requires(!std::is_same_v<T, float>)
{
    return detail::compare(a, b, [](auto x, auto y) AL_LAMBDA { return ::ge(x, y); });
}
template <detail::integer T, unsigned N>
AL_INLINE mask<N> eq(vec<T, N> a, vec<T, N> b)
{
    return detail::compare(a, b, [](auto x, auto y) AL_LAMBDA { return ::eqz(::sub(x, y)); });
}

// ... against one value in every lane
template <typename T, unsigned N>
AL_INLINE vec<T, N> max(vec<T, N> a, std::type_identity_t<T> b)
    requires(!std::is_same_v<T, float>)
{
    return max(a, broadcast<T, N>(b));
}
template <typename T, unsigned N>
AL_INLINE vec<T, N> min(vec<T, N> a, std::type_identity_t<T> b)
    requires(!std::is_same_v<T, float>)
{
    return min(a, broadcast<T, N>(b));
}
template <typename T, unsigned N>
AL_INLINE mask<N> lt(vec<T, N> a, std::type_identity_t<T> b)
    requires(!std::is_same_v<T, float>)
{
    return lt(a, broadcast<T, N>(b));
}
template <typename T, unsigned N>
AL_INLINE mask<N> ge(vec<T, N> a, std::type_identity_t<T> b)
    requires(!std::is_same_v<T, float>)
{
    return ge(a, broadcast<T, N>(b));
}
template <detail::integer T, unsigned N>
AL_INLINE mask<N> eq(vec<T, N> a, std::type_identity_t<T> b)
{
    return eq(a, broadcast<T, N>(b));
}

// b's lanes where m is set, a's elsewhere
template <typename T, unsigned N>
AL_INLINE vec<T, N> select(vec<T, N> a, vec<T, N> b, mask<N> m)
{
    constexpr unsigned L = detail::lanes<T>;
    if constexpr (N <= L) {
        return extract<N>(vec<T, L>(::sel(grow<L>(a).r[0], grow<L>(b).r[0], typename mask<L>::word(m.bits))), 0);
    } else {
        vec<T, N> y;
        detail::each<y.K>([&](auto k) AL_LAMBDA { y.r[k] = ::sel(a.r[k], b.r[k], uint32_t(m.bits >> (k * L))); });
        return y;
    }
}

// ---------------------------------------------------------------------------------------------
// Signs, bits, shifts
// ---------------------------------------------------------------------------------------------

template <detail::integer T, unsigned N>
AL_INLINE vec<T, N> bit_and(vec<T, N> a, vec<T, N> b)
{
    return detail::zip_regs(a, b, [](auto x, auto y) AL_LAMBDA { return ::band(x, y); });
}
template <detail::integer T, unsigned N>
AL_INLINE vec<T, N> bit_or(vec<T, N> a, vec<T, N> b)
{
    return detail::zip_regs(a, b, [](auto x, auto y) AL_LAMBDA { return ::bor(x, y); });
}
template <detail::integer T, unsigned N>
AL_INLINE vec<T, N> bit_and(vec<T, N> a, std::type_identity_t<T> b)
{
    return bit_and(a, broadcast<T, N>(b));
}
template <detail::integer T, unsigned N>
AL_INLINE vec<T, N> bit_or(vec<T, N> a, std::type_identity_t<T> b)
{
    return bit_or(a, broadcast<T, N>(b));
}

// a ^ b (the operator: three operations; ::bxor takes five)
template <detail::integer T, unsigned N>
AL_INLINE vec<T, N> bit_xor(vec<T, N> a, vec<T, N> b)
{
    return detail::zip_regs(a, b, [](auto x, auto y) AL_LAMBDA { return x ^ y; });
}

// |x| and -x of bf16 or fp32: the sign bit cleared, flipped (by an add that the optimizer cannot read as an fneg, which the
// backend expands to three ops). A product takes the negation for free: negmul, msc
template <detail::real T, unsigned N>
AL_INLINE vec<T, N> abs(vec<T, N> x)
{
    using U = std::conditional_t<sizeof(T) == 2, int16, int32>;
    return cast<T>(bit_and(cast<U>(x), broadcast<U, N>(sizeof(T) == 2 ? 0x7FFF : 0x7FFFFFFF)));
}
template <detail::real T, unsigned N>
AL_INLINE vec<T, N> neg(vec<T, N> x)
{
    using U = std::conditional_t<sizeof(T) == 2, int16, int32>;
    const vec<U, N> sign = broadcast<U, N>(U(1u << (8 * sizeof(T) - 1)));
    return cast<T>(detail::zip_regs(cast<U>(x), sign, [](auto a, auto b) AL_LAMBDA { return ::addsub(a, b, 0); }));
}

// -x where m is set, x elsewhere, of integers
template <detail::integer T, unsigned N>
AL_INLINE vec<T, N> neg(vec<T, N> x, mask<N> m)
{
    return addsub(zeros<T, N>(), x, m);
}

namespace detail {
// x << l, then >> r, per register through an accumulator
template <typename T, unsigned N>
AL_INLINE vec<T, N> shift(vec<T, N> v, int l, int r)
{
    constexpr int sign = std::is_signed_v<T>;
    if constexpr (sizeof(T) == 1 && N == 32)
        return srs<T>(ups(v, l), r);
    const auto one = [&](auto x) AL_LAMBDA {
        using R = decltype(x);
        if constexpr (std::is_same_v<R, v64int8>)
            return to_v64int8(ups_to_v64acc32(x, l, sign), r, sign);
        else if constexpr (std::is_same_v<R, v64uint8>)
            return to_v64uint8(ups_to_v64acc32(x, l, sign), r, sign);
        else if constexpr (std::is_same_v<R, v32int16>)
            return to_v32int16(ups_to_v32acc32(x, l, sign), r, sign);
        else if constexpr (std::is_same_v<R, v32uint16>)
            return to_v32uint16(ups_to_v32acc32(x, l, sign), r, sign);
        else if constexpr (std::is_same_v<R, v16int32>)
            return to_v16int32(ups_to_v16acc64(x, l, sign), r, sign);
        else
            return to_v16uint32(ups_to_v16acc64(x, l, sign), r, sign);
    };
    return zip_regs(v, v, [&](auto x, auto) AL_LAMBDA { return one(x); });
}
}  // namespace detail

// x << k (the bits above the lane are lost where the core does not saturate), x >> k rounded down: an accumulator op each way
template <detail::integer T, unsigned N>
AL_INLINE vec<T, N> shl(vec<T, N> v, int k)
{
    return detail::shift(v, k, 0);
}
// (the bits below k cleared first: no rounding mode changes the result)
template <detail::integer T, unsigned N>
AL_INLINE vec<T, N> shr(vec<T, N> v, int k)
{
    return detail::shift(bit_and(v, broadcast<T, N>(T(~0u << k))), 0, k);
}

// ---------------------------------------------------------------------------------------------
// Conversions through the adder, scalar functions per lane, reductions
// ---------------------------------------------------------------------------------------------

// Integers of up to 16 bits times 2^-shift as bf16 (one rounding): x added to the bits of M = 1.5 2^(23 - shift) gives
// M + x 2^-shift, exact in fp32, and M comes off again
template <detail::integer T, unsigned N>
AL_INLINE vec<bfloat16, N> to_bf16(vec<T, N> x, int shift = 0)
{
    static_assert(sizeof(T) <= 2 && (N == 32 || N == 64));
    const acc<64> m = to_acc(broadcast<bfloat16, 64>(__builtin_bit_cast(bfloat16, short(0x4B40 - (shift << 7)))));
    const v64acc32 bits = ::add(grow<64>(ups(x)).a, (v64acc32)m.a);
    return to_bf16(extract<N>(acc<64>(::sub((v64accfloat)bits, m.a)), 0));
}

// 1 / x and 1 / sqrt(x), of one value or per lane: a scalar op each (within 1 ulp)
AL_INLINE float inv(float x)
{
    return ::inv(x);
}
AL_INLINE float invsqrt(float x)
{
    return ::invsqrt(x);
}
template <unsigned N>
AL_INLINE vec<float, N> inv(vec<float, N> x)
{
    detail::each<N>([&](auto i) AL_LAMBDA { x.set(i, ::inv(x[i])); });
    return x;
}
template <unsigned N>
AL_INLINE vec<float, N> invsqrt(vec<float, N> x)
{
    detail::each<N>([&](auto i) AL_LAMBDA { x.set(i, ::invsqrt(x[i])); });
    return x;
}

namespace detail {
// op over the halves, quarters, ... of a register's low M lanes, down to lane 0 (the vshuffle of 2, 4, ... 64 bytes puts their
// upper half first)
template <unsigned M, typename T, typename F>
AL_INLINE vec<T, lanes<T>> fold(vec<T, lanes<T>> x, F op)
{
    constexpr int HI[] = {T8_64x2_hi, T16_32x2_hi, T32_16x2_hi, T64_8x2_hi, T128_4x2_hi, T256_2x2_hi};
    if constexpr (M == 1)
        return x;
    else
        return fold<M / 2>(op(x, vec<T, lanes<T>>((typename decltype(x)::reg)::shuffle(
                                     words(x.r[0]), words(x.r[0]), HI[__builtin_ctz(M * sizeof(T)) - 1]))), op);
}
}  // namespace detail

// The sum of all lanes, by halves: lanes i and i + N / 2 first (bf16: every step rounds to bf16; reduce_add(to_f32(v)) sums
// in fp32)
template <typename T, unsigned N>
AL_INLINE T reduce_add(vec<T, N> v)
{
    if constexpr (N > v.L)
        return reduce_add(add(extract<N / 2>(v, 0), extract<N / 2>(v, 1)));
    else
        return detail::fold<N>(grow<v.L>(v), [](auto a, auto b) AL_LAMBDA { return add(a, b); })[0];
}

// The maximum of all lanes (fp32's in every lane: lanes_max, shuffles.h)
template <typename T, unsigned N>
AL_INLINE T reduce_max(vec<T, N> v)
{
    if constexpr (N > v.L)
        return reduce_max(max(extract<N / 2>(v, 0), extract<N / 2>(v, 1)));
    else
        return detail::fold<N>(grow<v.L>(v), [](auto a, auto b) AL_LAMBDA { return max(a, b); })[0];
}

}  // namespace al
