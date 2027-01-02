// Parallel table lookups (namespace al): entries of 16, 32 or 64 bits at addresses taken from a register's lanes, 4 a cycle.
//
// The table has every 32 bytes twice, once in each half of a 64-byte line: the lane's parity chooses the half, not the address. So
// entry i of B bits has the address table + i B / 4, and the address bits below B / 4 are not read: a fixed-point index may
// keep its fraction there. Lanes 4 n, 4 n + 1 and lanes 4 n + 2, 4 n + 3 should read two copies of the table in two memory regions
// of 16 KB (``table_bases``): in one region each lookup waits a cycle.
#pragma once

#include "vec.h"

namespace al {

// The lanes' base addresses for a table's two copies ab and cd, each less bias bytes. (Both stay the caller's pointers: a
// lookup's memory operand needs a base that traces to one)
template <typename T>
AL_INLINE vec<int32, 16> table_bases(const T *ab, const T *cd, int bias = 0)
{
    return ::sel(broadcast_s32((long)ab - bias), broadcast_s32((long)cd - bias), 0xCCCC);
}

// The B-bit entries at addresses at (8 or more), lane r's in the low bits of 64-bit lane r, as lanes of T. The bits above it are
// the table's next ones (zeros past its 32 bytes)
template <unsigned B, typename T = int32, unsigned N>
AL_INLINE vec<T, N / 8 * detail::lanes<T>> lookup(vec<int32, N> at)
{
    static_assert(B == 16 || B == 32 || B == 64);
    if constexpr (N > 8) {
        return concat(lookup<B, T>(extract<N / 2>(at, 0)), lookup<B, T>(extract<N / 2>(at, 1)));
    } else {
        using R = native_t<T, detail::lanes<T>>;
        if constexpr (B == 16)
            return (R)::concat(load_4x16_lo(at), load_4x16_hi(at));
        else if constexpr (B == 32)
            return (R)::concat(load_4x32_lo(at), load_4x32_hi(at));
        else
            return (R)::concat(load_4x64_lo(at), load_4x64_hi(at));
    }
}

}  // namespace al
