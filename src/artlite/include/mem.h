// Kernel helpers for memory (namespace al): copies, pitched rows, banks and addresses, and integers known at compile time.
#pragma once

#include "loops.h"
#include "vec.h"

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
AL_INLINE int div_small(int t)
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
AL_INLINE void copy(TD *__restrict dst, const TS *__restrict src)
{
    static_assert(N % V == 0, "whole vectors");
    constexpr int LOADS = N / V * ((V * int(sizeof(TS)) + 63) / 64);
    AIE_LOOP_UNROLL(LOADS <= 8 ? N / V : 1)
    for (int i = 0; i < N / V; i++) {
        store(dst, load<V>(src));
        src += V;
        dst += V;
    }
}

// N bytes of whatever src holds to dst, in vectors of V bytes (``copy``)
template <int N, int V>
AL_INLINE void copy_bytes(void *__restrict dst, const void *__restrict src)
{
    copy<N, V>(static_cast<uint8_t *>(dst), static_cast<const uint8_t *>(src));
}

// dst[0 .. N) = 0 in vectors of V elements: walked, II 1 per 64-byte store (indexed dst + i: II 3-4); up to 16 stores
// unrolled (Peano keeps a short constant loop rolled, a ZOL whose setup pads the body to 112 B: 9 stores' loop 148 B)
template <int N, int V, typename T>
AL_INLINE void zero(T *__restrict dst)
{
    static_assert(N % V == 0, "whole vectors");
    constexpr int STORES = N / V * ((V * int(sizeof(T)) + 63) / 64);
    AIE_LOOP_UNROLL(STORES <= 16 ? N / V : 1)
    for (int i = 0; i < N / V; i++) {
        store(dst, zeros<T, V>());
        dst += V;
    }
}

// ---------------------------------------------------------------------------------------------
// Pitched rows
// ---------------------------------------------------------------------------------------------

namespace detail {
template <int E, typename T, int... I>
AL_INLINE auto load_rows(const T *p, int pitch, std::integer_sequence<int, I...>)
{
    return al::concat(load<E>(p + I * pitch)...);
}
}  // namespace detail

// K pieces of E elements at p, p + pitch, ..., p + (K - 1) pitch (pitch in elements, a constant: the loads' offsets;
// K rows of a panel) -> lanes [piece K][E]
template <int K, int E, typename T>
AL_INLINE auto load_rows(const T *p, iconst pitch)
{
    return detail::load_rows<E>(p, pitch.v, std::make_integer_sequence<int, K>());
}

// v's K pieces to p, p + pitch, ..., p + (K - 1) pitch
template <int K, typename T, unsigned N>
AL_INLINE void store_rows(T *p, vec<aie_dm_resource_remove_t<T>, N> v, iconst pitch)
{
    detail::each<K>([&](auto k) AL_LAMBDA { store(p + k * pitch.v, extract<N / K>(v, k)); });
}

// ---------------------------------------------------------------------------------------------
// Banks and addresses
// ---------------------------------------------------------------------------------------------

// p accessed through data-memory bank R: the __aie_dm_resource qualifier, an address space that the scheduler pairs
// loads and stores by. The data and its type stay the same. (C++ has no named cast between address spaces.)
template <aie_dm_resource R, typename T>
AL_INLINE aie_dm_resource_set_t<T, R> *bank(T *p)
{
    return (aie_dm_resource_set_t<T, R> *)p;
}

// The pointer whose address a 32-bit word holds (a command's or a state word: the host or another core wrote it), and
// a pointer's address as such a word
template <typename T>
AL_INLINE T *addr(int32_t w)
{
    return reinterpret_cast<T *>(static_cast<intptr_t>(w));
}
template <typename T>
AL_INLINE int32_t word(T *p)
{
    return static_cast<int32_t>(reinterpret_cast<intptr_t>(p));
}

// The A-byte-aligned block that holds p (A a power of 2), and p's lane in it (in elements of T): an aligned vector load
// or store at down(p) covers p at lane(p). (Peano folds the & -A into such loads, which ignore an address's low bits.
// Take the lane from lane(p), not as p - down(p): Peano does not fold that difference back to p's low bits)
template <int A, typename T>
AL_INLINE T *down(T *p)
{
    static_assert(A > 0 && (A & (A - 1)) == 0);
    return addr<T>(word(p) & -A);
}
template <int A, typename T>
AL_INLINE int lane(T *p)
{
    static_assert(A > 0 && (A & (A - 1)) == 0);
    return (word(p) & (A - 1)) / static_cast<int>(sizeof(T));
}

// p + C n: group n of the groups of C elements from p on, the offset in one multiplication by C sizeof(T). (Peano
// scales an index by sizeof(T) after computing it, and does not fold the two constants of p + C n: a multiplication or
// shift by C, then one by sizeof(T). Use step where C or sizeof(T) is not a power of 2, e.g. panels.)
template <int C, typename T>
AL_INLINE T *step(T *p, int n)
{
    return reinterpret_cast<T (*)[C]>(p)[n];
}

}  // namespace al
