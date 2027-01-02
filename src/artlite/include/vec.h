// Vectors, accumulators and masks of N lanes (namespace al), on the intrinsics of Peano's AIE2P headers: memory, pieces, casts,
// broadcasts and the conversions between number formats.
//
// A vec<T, N> is one register of 128, 256 or 512 bits, or an array of 512-bit registers; an accum<Tag, N> one accumulator of up to
// 2048 bits (acc<N>: fp32, iacc<N>: int32). Both convert from and to the native type of Peano's headers, so intrinsics take them
// and give them. Only access to a vector's lanes is a member ([], set, insert); all others are free functions, which deduce
// the element type and the lanes from their arguments: a size in <> is the result's.
//
// Every op has the 512-bit register's form (or the 1024 / 2048-bit accumulator's); narrower vectors go through the low lanes of
// one (grow), which costs nothing.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <type_traits>
#include <utility>

#define AL_INLINE [[clang::always_inline]] inline
#define AL_LAMBDA __attribute__((always_inline))  // (after a lambda's parameters)

// 4-bit integers: the element types of packed nibbles (two in a byte; a pointer to them counts bytes)
using int4 = _BitInt(4);
using uint4 = unsigned _BitInt(4);

namespace al {

// ---------------------------------------------------------------------------------------------
// Native types
// ---------------------------------------------------------------------------------------------

namespace detail {
template <typename T, unsigned N>
struct native {
    struct type;  // (none of that size)
};

template <typename V>
struct native_of {  // (the element type and the lanes of V, none where V is no native type)
    static constexpr unsigned size = 0;
};
#define AL_NATIVE(T, N, V)                   \
    template <>                              \
    struct native<T, N> {                    \
        using type = V;                      \
    };                                       \
    template <>                              \
    struct native_of<V> {                    \
        using type = T;                      \
        static constexpr unsigned size = N; \
    };
#define AL_NATIVE_INT(B, N)             \
    AL_NATIVE(int##B, N, v##N##int##B)  \
    AL_NATIVE(uint##B, N, v##N##uint##B)
AL_NATIVE_INT(4, 32)
AL_NATIVE_INT(4, 64)
AL_NATIVE_INT(4, 128)
AL_NATIVE_INT(8, 16)
AL_NATIVE_INT(8, 32)
AL_NATIVE_INT(8, 64)
AL_NATIVE_INT(16, 8)
AL_NATIVE_INT(16, 16)
AL_NATIVE_INT(16, 32)
AL_NATIVE_INT(32, 4)
AL_NATIVE_INT(32, 8)
AL_NATIVE_INT(32, 16)
AL_NATIVE(bfloat16, 8, v8bfloat16)
AL_NATIVE(bfloat16, 16, v16bfloat16)
AL_NATIVE(bfloat16, 32, v32bfloat16)
AL_NATIVE(float, 4, v4float)
AL_NATIVE(float, 8, v8float)
AL_NATIVE(float, 16, v16float)
AL_NATIVE(accfloat, 8, v8accfloat)
AL_NATIVE(accfloat, 16, v16accfloat)
AL_NATIVE(accfloat, 32, v32accfloat)
AL_NATIVE(accfloat, 64, v64accfloat)
AL_NATIVE(acc32, 8, v8acc32)
AL_NATIVE(acc32, 16, v16acc32)
AL_NATIVE(acc32, 32, v32acc32)
AL_NATIVE(acc32, 64, v64acc32)
AL_NATIVE(acc64, 8, v8acc64)
AL_NATIVE(acc64, 16, v16acc64)
AL_NATIVE(acc64, 32, v32acc64)
AL_NATIVE(bfloat16, 64, v64bfloat16)
AL_NATIVE(float, 32, v32float)
AL_NATIVE_INT(8, 128)
AL_NATIVE_INT(16, 64)
AL_NATIVE_INT(32, 32)
#undef AL_NATIVE_INT
#undef AL_NATIVE

// f(0), ..., f(K - 1), each index a constant: straight-line code (a loop of constant trips stays one in minsize code)
template <unsigned K, typename F>
AL_INLINE void each(F f)
{
    [&]<unsigned... k>(std::integer_sequence<unsigned, k...>) AL_LAMBDA {
        (f(std::integral_constant<unsigned, k>()), ...);
    }(std::make_integer_sequence<unsigned, K>());
}

// lanes of T in a 512-bit register
template <typename T>
constexpr unsigned lanes = 512 / (std::is_same_v<T, int4> || std::is_same_v<T, uint4> ? 4 : 8 * sizeof(T));

// (4-bit lanes have no arithmetic: loads, pieces, cast and unpack only)
template <typename T>
concept integer = std::is_integral_v<T> && lanes<T> <= 64;
template <typename T>
concept real = std::is_same_v<T, bfloat16> || std::is_same_v<T, float>;
}  // namespace detail

// the native type of N lanes of T, up to 1024 bits (an accumulator's: up to 2048)
template <typename T, unsigned N>
using native_t = typename detail::native<T, N>::type;

// ---------------------------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------------------------

template <typename T, unsigned N>
struct vec;

// piece i of M lanes, N / M of them
template <unsigned M, typename T, unsigned N>
AL_INLINE vec<T, M> extract(vec<T, N> v, unsigned i);

template <typename T, unsigned N>
struct vec {
    static constexpr unsigned L = detail::lanes<T>;     // (lanes of a register)
    static constexpr unsigned K = N <= L ? 1 : N / L;  // (registers)
    using reg = native_t<T, N / K>;
    reg r[K];

    vec() = default;
    AL_INLINE vec(reg x)
        requires(K == 1)
        : r{x}
    {
    }
    AL_INLINE operator reg() const
        requires(K == 1)
    {
        return r[0];
    }
    // (two registers: as the native 1024-bit operand of some products)
    AL_INLINE vec(native_t<T, 2 * N / K> x)
        requires(K == 2)
        : r{(reg)extract_v16int32((v32int32)x, 0), (reg)extract_v16int32((v32int32)x, 1)}
    {
    }
    AL_INLINE operator native_t<T, 2 * N / K>() const
        requires(K == 2)
    {
        return ::concat(r[0], r[1]);
    }

    static constexpr unsigned size() { return N; }

    AL_INLINE T operator[](unsigned i) const;
    AL_INLINE void set(unsigned i, T x);
    // piece i of M lanes := x
    template <unsigned M>
    AL_INLINE void insert(unsigned i, vec<T, M> x);
};

// (al::vec(x) of a native x: its element type and lanes)
template <typename R>
vec(R) -> vec<typename detail::native_of<R>::type, detail::native_of<R>::size>;

// An accumulator: Tag accfloat (fp32), acc32 or acc64
template <typename Tag, unsigned N>
struct accum {
    using reg = native_t<Tag, N>;
    reg a;

    accum() = default;
    AL_INLINE accum(reg x) : a(x) {}
    AL_INLINE operator reg() const { return a; }
    // the values of fp32 or bf16 lanes (exact)
    AL_INLINE accum(vec<float, N> v)
        requires(std::is_same_v<Tag, accfloat>);
    AL_INLINE accum(vec<bfloat16, N> v)
        requires(std::is_same_v<Tag, accfloat>);
};
template <unsigned N>
using acc = accum<accfloat, N>;
template <unsigned N>
using iacc = accum<acc32, N>;

// A bit per lane (the bits above N are 0)
template <unsigned N>
struct mask {
    using word = std::conditional_t<N <= 32, uint32_t, unsigned long long>;
    static constexpr word ALL = N % 32 == 0 ? ~word(0) : (word(1) << N % 32) - 1;
    word bits;

    mask() = default;
    AL_INLINE explicit constexpr mask(word b) : bits(b) {}
    AL_INLINE constexpr mask(uint32_t lo, uint32_t hi)
        requires(N == 64)
        : bits(word(hi) << 32 | lo)
    {
    }
    AL_INLINE friend mask operator&(mask a, mask b) { return mask(a.bits & b.bits); }
    AL_INLINE friend mask operator|(mask a, mask b) { return mask(a.bits | b.bits); }
    AL_INLINE mask operator~() const { return mask(bits ^ ALL); }
    AL_INLINE bool all() const { return bits == ALL; }
    AL_INLINE bool none() const { return bits == 0; }
};

// ---------------------------------------------------------------------------------------------
// Pieces
// ---------------------------------------------------------------------------------------------

namespace detail {
// a register of up to 512 bits as 32-bit words in the low lanes of a full one, and the low lanes of one as V
template <typename V>
AL_INLINE v16int32 words(V x)
{
    if constexpr (sizeof(V) == 64)
        return (v16int32)x;
    else if constexpr (sizeof(V) == 32)
        return set_v16int32(0, (v8int32)x);
    else
        return set_v16int32(0, set_v8int32(0, (v4int32)x));
}
template <typename V>
AL_INLINE V low(v16int32 x)
{
    if constexpr (sizeof(V) == 64)
        return (V)x;
    else if constexpr (sizeof(V) == 32)
        return (V)extract_v8int32(x, 0);
    else
        return (V)extract_v4int32(x, 0);
}
}  // namespace detail

// v in the low lanes of M (the others undefined)
template <unsigned M, typename T, unsigned N>
AL_INLINE vec<T, M> grow(vec<T, N> v)
{
    static_assert(M >= N);
    vec<T, M> y;
    if constexpr (N == M)
        return v;
    else if constexpr (y.K == 1)
        y.r[0] = detail::low<typename vec<T, M>::reg>(detail::words(v.r[0]));
    else if constexpr (N < v.L)
        y.r[0] = grow<v.L>(v);
    else
        detail::each<v.K>([&](auto k) AL_LAMBDA { y.r[k] = v.r[k]; });
    return y;
}

template <unsigned M, typename Tag, unsigned N>
AL_INLINE accum<Tag, M> grow(accum<Tag, N> x)
{
    static_assert(M >= N);
    constexpr bool FP = std::is_same_v<Tag, accfloat>;
    if constexpr (N == M)
        return x;
    else if constexpr (M == 64 && FP)
        return set_v64accfloat(0, grow<32>(x).a);
    else if constexpr (M == 32 && FP)
        return set_v32accfloat(0, grow<16>(x).a);
    else if constexpr (M == 16 && FP)
        return set_v16accfloat(0, x.a);
    else if constexpr (M == 16)
        return set_v16acc32(0, x.a);
    else if constexpr (M == 64)
        return set_v64acc32(0, grow<32>(x).a);
    else
        return set_v32acc32(0, x.a);
}

// (a run-time i takes the piece of one or two registers by a byte shift, a constant one costs nothing)
template <unsigned M, typename T, unsigned N>
AL_INLINE vec<T, M> extract(vec<T, N> v, unsigned i)
{
    static_assert(N % M == 0);
    constexpr unsigned L = detail::lanes<T>;
    if constexpr (M == N) {
        return v;
    } else if constexpr (M >= L) {
        vec<T, M> y;
        detail::each<y.K>([&](auto k) AL_LAMBDA { y.r[k] = v.r[i * y.K + k]; });
        return y;
    } else if constexpr (N > L) {
        using R = typename vec<T, M>::reg;
        if (N == 2 * L && !__builtin_constant_p(i))
            return detail::low<R>(shift_bytes((v16int32)v.r[0], (v16int32)v.r[1], i * sizeof(R)));
        return extract<M>(vec<T, L>(v.r[i / (L / M)]), i % (L / M));
    } else {
        using R = typename vec<T, M>::reg;
        const v16int32 x = detail::words(v.r[0]);
        if (!__builtin_constant_p(i))
            return detail::low<R>(shift_bytes(x, x, i * sizeof(R)));
        if constexpr (sizeof(R) == 32)
            return (R)extract_v8int32(x, i);
        else
            return (R)extract_v4int32(x, i);
    }
}

template <unsigned M, typename Tag, unsigned N>
AL_INLINE accum<Tag, M> extract(accum<Tag, N> x, unsigned i)
{
    static_assert(N % M == 0);
    constexpr bool FP = std::is_same_v<Tag, accfloat>;
    if constexpr (M == N)
        return x;
    else if constexpr (M == 32 && FP)
        return extract_v32accfloat(x.a, i);
    else if constexpr (M == 16 && FP)
        return extract_v16accfloat(x.a, i);
    else if constexpr (M == 8 && N > 16)
        return extract<8>(extract<16>(x, i / 2), i % 2);
    else if constexpr (M == 8 && FP)
        return extract_v8accfloat(x.a, i);
    else if constexpr (M == 8)
        return extract_v8acc32(x.a, i);
    else if constexpr (M == 32)
        return extract_v32acc32(x.a, i);
    else
        return extract_v16acc32(x.a, i);
}

// Pieces joined, the first in the low lanes: 2, 4 or 8 of one size. 128-bit ones (8 bf16 / int16, 16 int8, 4 fp32 / int32) by
// vshuffles: T128_2x4_lo of two pieces holds [a b] in its low 256 bits and T256_2x2_lo of two such pairs [a b c d], so 2
// pieces take 1 vshuffle, 4 take 3 and 8 take 6 (a vshift per piece: 2, 4 and 8; 8 pieces joined as pairs and then as
// register halves: 4 vshuffles and 2 vmovs). All are move-slot ops.
template <typename T, unsigned N, typename... V>
AL_INLINE auto concat(vec<T, N> a, V... v)
{
    constexpr unsigned K = 1 + sizeof...(V), L = detail::lanes<T>;
    const vec<T, N> p[K] = {a, v...};
    vec<T, K * N> y;
    if constexpr (K == 1) {
        return a;
    } else if constexpr (N >= L) {
        detail::each<K * a.K>([&](auto i) AL_LAMBDA { y.r[i] = p[i / a.K].r[i % a.K]; });
    } else if constexpr (2 * N == L) {
        detail::each<K / 2>([&](auto k) AL_LAMBDA {
            y.r[k] = (typename decltype(y)::reg)::concat((v8int32)p[2 * k].r[0], (v8int32)p[2 * k + 1].r[0]);
        });
    } else {
        static_assert(K == 2 || K == 4 || K == 8, "2, 4 or 8 pieces");
        const auto pair = [&](unsigned k) AL_LAMBDA {
            return ::shuffle(detail::words(p[k].r[0]), detail::words(p[k + 1].r[0]), T128_2x4_lo);
        };
        if constexpr (K == 2)
            y.r[0] = detail::low<typename decltype(y)::reg>(pair(0));
        else
            detail::each<K / 4>([&](auto k) AL_LAMBDA {
                y.r[k] = (typename decltype(y)::reg)::shuffle(pair(4 * k), pair(4 * k + 2), T256_2x2_lo);
            });
    }
    return y;
}

template <typename Tag, unsigned N>
AL_INLINE accum<Tag, 2 * N> concat(accum<Tag, N> a, accum<Tag, N> b)
{
    return ::concat(a.a, b.a);
}

// The 64-bit piece i of a register of masks
AL_INLINE mask<64> mask64(vec<int32, 16> v, int i)
{
    return mask<64>((unsigned long long)ext_v2int32(v.r[0], i));
}

// (a run-time i: x in every piece of a register, then a select)
template <typename T, unsigned N>
template <unsigned M>
AL_INLINE void vec<T, N>::insert(unsigned i, vec<T, M> x)
{
    static_assert(N % M == 0);
    if constexpr (M == N) {
        *this = x;
    } else if constexpr (M >= L) {
        detail::each<x.K>([&](auto k) AL_LAMBDA { r[i * x.K + k] = x.r[k]; });
    } else if constexpr (N > L) {
        vec<T, L> y = r[i / (L / M)];
        y.insert(i % (L / M), x);
        r[i / (L / M)] = y;
    } else if (!__builtin_constant_p(i)) {
        constexpr unsigned W = sizeof(x) / 4;  // (words)
        const v16int32 one = detail::words(x.r[0]);
        const v16int32 all = W == 8 ? ::shuffle(one, one, T256_2x2_lo) : broadcast_elem_128(one, 0);
        r[0] = detail::low<reg>(::sel(detail::words(r[0]), all, ((1u << W) - 1) << (W * i)));
    } else if constexpr (sizeof(x) == 32) {
        r[0] = (reg)::insert((v16int32)r[0], i, (v8int32)x.r[0]);
    } else if constexpr (sizeof(reg) == 32) {
        r[0] = (reg)::insert((v8int32)r[0], i, (v4int32)x.r[0]);
    } else {
        r[0] = (reg)::insert((v16int32)r[0], i, (v4int32)x.r[0]);
    }
}

// (a run-time lane of several registers: a byte shift to lane 0)
template <typename T, unsigned N>
AL_INLINE T vec<T, N>::operator[](unsigned i) const
{
    if constexpr (N == L) {
        return ::extract_elem(r[0], i);
    } else if constexpr (N < L) {
        return ::extract_elem(grow<L>(*this).r[0], i);
    } else {
        if (__builtin_constant_p(i) || K != 2)
            return ::extract_elem(r[i / L], i % L);
        return ::extract_elem(::shift_bytes(r[0], r[1], i * sizeof(T)), 0);
    }
}

template <typename T, unsigned N>
AL_INLINE void vec<T, N>::set(unsigned i, T x)
{
    static_assert(L <= 64, "lanes of 8 bits or more");
    if constexpr (N < L)
        r[0] = detail::low<reg>((v16int32)::insert(grow<L>(*this).r[0], i, x));
    else if constexpr (N == L)
        r[0] = ::insert(r[0], i, x);
    else
        r[i / L] = ::insert(r[i / L], i % L, x);
}

// ---------------------------------------------------------------------------------------------
// The bits as another type
// ---------------------------------------------------------------------------------------------

template <typename U, typename T, unsigned N>
AL_INLINE auto cast(vec<T, N> v)
{
    vec<U, N * detail::lanes<U> / detail::lanes<T>> y;
    detail::each<v.K>([&](auto k) AL_LAMBDA { y.r[k] = (typename decltype(y)::reg)v.r[k]; });
    return y;
}

// ... an accumulator's lanes: cast<accfloat>(x) the fp32 of x's int32, cast<acc32>(x) the reverse
template <typename Tag, typename From, unsigned N>
AL_INLINE accum<Tag, N> cast(accum<From, N> x)
{
    return (native_t<Tag, N>)x.a;
}

// ---------------------------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------------------------

// N lanes at p (aligned to the vector's size, up to 64 bytes); p's memory bank goes to the loads and stores
template <unsigned N, typename P>
AL_INLINE auto load(const P *p)
{
    using T = aie_dm_resource_remove_t<P>;
    vec<T, N> y;
    const auto *q = (const aie_dm_resource_set_t<typename decltype(y)::reg, aie_dm_resource_get_v<P>> *)p;
    detail::each<y.K>([&](auto k) AL_LAMBDA { y.r[k] = q[k]; });
    return y;
}

template <typename P, unsigned N>
AL_INLINE void store(P *p, vec<aie_dm_resource_remove_t<P>, N> v)
{
    auto *q = (aie_dm_resource_set_t<typename decltype(v)::reg, aie_dm_resource_get_v<P>> *)p;
    detail::each<v.K>([&](auto k) AL_LAMBDA { q[k] = v.r[k]; });
}

// ---------------------------------------------------------------------------------------------
// One value in every lane
// ---------------------------------------------------------------------------------------------

template <typename T, unsigned N>
AL_INLINE vec<T, N> broadcast(T x)
{
    constexpr unsigned L = detail::lanes<T>;
    static_assert(L <= 64, "lanes of 8 bits or more");
    native_t<T, L> v;
    if constexpr (std::is_same_v<T, bfloat16>)
        v = broadcast_to_v32bfloat16(x);
    else if constexpr (std::is_same_v<T, float>)
        v = broadcast_to_v16float(x);
    else if constexpr (sizeof(T) == 4)
        v = (native_t<T, L>)broadcast_to_v16int32((int)x);
    else if constexpr (sizeof(T) == 2)
        v = (native_t<T, L>)broadcast_to_v32int16((short)x);
    else
        v = (native_t<T, L>)broadcast_to_v64int8((char)x);
    vec<T, N> y;
    detail::each<y.K>([&](auto k) AL_LAMBDA { y.r[k] = detail::low<typename vec<T, N>::reg>((v16int32)v); });
    return y;
}

// 0 in every lane, of a vector or (Tag accfloat, acc32) an accumulator
template <typename T, unsigned N>
AL_INLINE auto zeros()
{
    if constexpr (std::is_same_v<T, accfloat> || std::is_same_v<T, acc32>) {
        using R = native_t<T, N>;
        if constexpr (N == 64)
            return accum<T, N>((R)broadcast_zero_to_v64accfloat());
        else if constexpr (N == 32)
            return accum<T, N>((R)broadcast_zero_to_v32accfloat());
        else if constexpr (N == 16)
            return accum<T, N>((R)broadcast_zero_to_v16accfloat());
        else
            return extract<N>(zeros<T, 16>(), 0);
    } else {
        vec<T, N> y;
        detail::each<y.K>([&](auto k) AL_LAMBDA { y.r[k] = detail::low<typename vec<T, N>::reg>(broadcast_zero_to_v16int32()); });
        return y;
    }
}

// ---------------------------------------------------------------------------------------------
// Number formats
// ---------------------------------------------------------------------------------------------

template <typename Tag, unsigned N>
AL_INLINE accum<Tag, N>::accum(vec<float, N> v)
    requires(std::is_same_v<Tag, accfloat>)
{
    if constexpr (N <= 8)
        a = (v8accfloat)v.r[0];
    else if constexpr (N == 16)
        a = (v16accfloat)v.r[0];
    else if constexpr (N == 32)
        a = ::concat((v16accfloat)v.r[0], (v16accfloat)v.r[1]);
    else
        a = ::concat(::concat((v16accfloat)v.r[0], (v16accfloat)v.r[1]), ::concat((v16accfloat)v.r[2], (v16accfloat)v.r[3]));
}

template <typename Tag, unsigned N>
AL_INLINE accum<Tag, N>::accum(vec<bfloat16, N> v)
    requires(std::is_same_v<Tag, accfloat>)
{
    if constexpr (N == 64)
        a = ::concat(ups_to_v32accfloat(v.r[0]), ups_to_v32accfloat(v.r[1]));
    else if constexpr (N == 32)
        a = ups_to_v32accfloat(v.r[0]);
    else if constexpr (N == 16)
        a = ups_to_v16accfloat(v.r[0]);
    else
        a = extract_v8accfloat(ups_to_v16accfloat(grow<16>(v).r[0]), 0);
}

// fp32 or bf16 lanes in an accumulator (exact)
template <typename T, unsigned N>
AL_INLINE acc<N> to_acc(vec<T, N> v)
{
    return acc<N>(v);
}

// an accumulator's or bf16 lanes' values as fp32 (exact)
template <unsigned N>
AL_INLINE vec<float, N> to_f32(acc<N> x)
{
    vec<float, N> y;
    if constexpr (N <= 16)
        y.r[0] = (typename vec<float, N>::reg)x.a;
    else
        detail::each<y.K>([&](auto k) AL_LAMBDA { y.r[k] = (v16float)extract_v16accfloat(x.a, k); });
    return y;
}
template <unsigned N>
AL_INLINE vec<float, N> to_f32(vec<bfloat16, N> v)
{
    return to_f32(acc<N>(v));
}

// ... as bf16 (rounded by the core's mode, set_rnd)
template <unsigned N>
AL_INLINE vec<bfloat16, N> to_bf16(acc<N> x)
{
    if constexpr (N == 64) {
        vec<bfloat16, 64> y;
        y.r[0] = to_v32bfloat16(extract_v32accfloat(x.a, 0));
        y.r[1] = to_v32bfloat16(extract_v32accfloat(x.a, 1));
        return y;
    } else if constexpr (N == 32) {
        return to_v32bfloat16(x.a);
    } else if constexpr (N == 16) {
        return to_v16bfloat16(x.a);
    } else {
        return extract<8>(to_bf16(grow<16>(x)), 0);
    }
}
template <unsigned N>
AL_INLINE vec<bfloat16, N> to_bf16(vec<float, N> v)
{
    return to_bf16(acc<N>(v));
}

// Integer lanes << shift in an accumulator of 32-bit lanes (int32 ones: no shift)
template <detail::integer T, unsigned N>
AL_INLINE iacc<N> ups(vec<T, N> v, int shift = 0)
{
    constexpr int sign = std::is_signed_v<T>;
    constexpr unsigned LEAST = sizeof(T) == 1 ? 32 : 16;  // (the lanes of the smallest register ups and srs have)
    if constexpr (N < LEAST)
        return extract<N>(ups(grow<LEAST>(v), shift), 0);
    else if constexpr (sizeof(T) == 1 && N == 64)
        return ups_to_v64acc32(v.r[0], shift, sign);
    else if constexpr (N == 64 && sizeof(T) == 2)
        return ::concat(ups_to_v32acc32(v.r[0], shift, sign), ups_to_v32acc32(v.r[1], shift, sign));
    else if constexpr (N == 64)
        return ::concat(::concat((v16acc32)v.r[0], (v16acc32)v.r[1]), ::concat((v16acc32)v.r[2], (v16acc32)v.r[3]));
    else if constexpr (N == 32 && sizeof(T) < 4)
        return ups_to_v32acc32(v.r[0], shift, sign);
    else if constexpr (N == 32)
        return ::concat((v16acc32)v.r[0], (v16acc32)v.r[1]);
    else if constexpr (sizeof(T) == 2)
        return ups_to_v16acc32(v.r[0], shift, sign);
    else
        return (v16acc32)v.r[0];
}

// An accumulator's lanes >> shift as T (rounded and saturated by the core's modes, set_rnd and set_sat; int32: no shift)
template <detail::integer T, unsigned N>
AL_INLINE vec<T, N> srs(iacc<N> x, int shift = 0)
{
    constexpr int sign = std::is_signed_v<T>;
    constexpr unsigned LEAST = sizeof(T) == 1 ? 32 : 16;
    vec<T, N> y;
    const auto half = [&](v32acc32 a) AL_LAMBDA {
        if constexpr (std::is_same_v<T, int16>)
            return to_v32int16(a, shift, sign);
        else
            return to_v32uint16(a, shift, sign);
    };
    if constexpr (N < LEAST) {
        y = extract<N>(srs<T>(grow<LEAST>(x), shift), 0);
    } else if constexpr (sizeof(T) == 4) {
        if constexpr (N == 16)
            y.r[0] = (native_t<T, 16>)x.a;
        else
            detail::each<y.K>([&](auto k) AL_LAMBDA { y.r[k] = (native_t<T, 16>)extract_v16acc32(x.a, k); });
    } else if constexpr (sizeof(T) == 2 && N == 64) {
        y.r[0] = half(extract_v32acc32(x.a, 0));
        y.r[1] = half(extract_v32acc32(x.a, 1));
    } else if constexpr (std::is_same_v<T, int16> && N == 16) {
        y.r[0] = to_v16int16(x.a, shift, sign);
    } else if constexpr (std::is_same_v<T, uint16> && N == 16) {
        y.r[0] = to_v16uint16(x.a, shift, sign);
    } else if constexpr (sizeof(T) == 2) {
        y.r[0] = half(x.a);
    } else if constexpr (std::is_same_v<T, int8>) {
        if constexpr (N == 64)
            y.r[0] = to_v64int8(x.a, shift, sign);
        else
            y.r[0] = to_v32int8(x.a, shift, sign);
    } else {
        if constexpr (N == 64)
            y.r[0] = to_v64uint8(x.a, shift, sign);
        else
            y.r[0] = to_v32uint8(x.a, shift, sign);
    }
    return y;
}

// floor(v 2^shift) of bf16 lanes as int32
template <unsigned N>
AL_INLINE vec<int32, N> to_int32(vec<bfloat16, N> v, int shift = 0)
{
    static_assert(N >= 16);
    vec<int32, N> y;
    detail::each<y.K>([&](auto k) AL_LAMBDA { y.r[k] = bfloat16_to_int(extract<16>(v, k), shift); });
    return y;
}

// Integer lanes of twice the bits: 4 -> 8 -> 16 -> 32
namespace detail {
template <typename T>
struct twice;
template <>
struct twice<uint4> {
    using type = uint8;
};
template <>
struct twice<int4> {
    using type = int8;
};
template <>
struct twice<uint8> {
    using type = uint16;
};
template <>
struct twice<int8> {
    using type = int16;
};
template <>
struct twice<int16> {
    using type = int32;
};
template <>
struct twice<uint16> {
    using type = uint32;
};
}  // namespace detail

template <typename T, unsigned N>
AL_INLINE auto unpack(vec<T, N> v)
{
    using U = typename detail::twice<T>::type;
    constexpr unsigned H = detail::lanes<U>;  // (lanes a 512-bit result takes)
    const auto one = [](vec<T, H> x) AL_LAMBDA {
        if constexpr (std::is_same_v<T, uint16>)
            return (v16uint32)::shuffle(detail::words(x.r[0]), broadcast_zero_to_v16int32(), T16_2x32_lo);
        else if constexpr (std::is_same_v<T, int16>)
            return (v16int32)ups_to_v16acc32(x.r[0], 0, 1);
        else
            return ::unpack(x.r[0]);
    };
    vec<U, N> y;
    if constexpr (N < H)
        y = extract<N>(vec<U, H>(one(grow<H>(v))), 0);
    else
        detail::each<y.K>([&](auto k) AL_LAMBDA { y.r[k] = one(extract<H>(v, k)); });
    return y;
}

// N nibbles at p, a byte each (T int4: signed)
template <unsigned N, typename T = uint4, typename P>
AL_INLINE auto load_nibbles(const P *p)
{
    return unpack(load<N>((const aie_dm_resource_set_t<T, aie_dm_resource_get_v<P>> *)p));
}

// 0, 1, 2, ...: of the bytes i % 8 and i / 8 * 8, 64 bits broadcast each, widened (no table: a code page has no data of its own)
template <detail::integer T, unsigned N>
    requires(N <= 64)
AL_INLINE vec<T, N> iota()
{
    const auto eight = [](unsigned long long b) AL_LAMBDA { return (v64uint8)broadcast_to_v32bfloat16((v4bfloat16)b); };
    const vec<uint8, 64> b = ::add(eight(0x0706050403020100), (v64uint8)::shuffle(eight(0x3830282018100800), undef_v64uint8(), T8_8x8));
    if constexpr (sizeof(T) == 1)
        return cast<T>(extract<N>(b, 0));
    else if constexpr (N < 32)
        return extract<N>(iota<T, 32>(), 0);
    else if constexpr (sizeof(T) == 2)
        return cast<T>(unpack(extract<N>(b, 0)));
    else
        return cast<T>(unpack(iota<uint16, N>()));
}

}  // namespace al
