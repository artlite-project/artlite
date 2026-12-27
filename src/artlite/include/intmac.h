// The integer multiplier where aie_api has no form for it (namespace al): a MMUL of bytes and nibbles, and products put
// into the low bits of an fp32.
//
// A scale S = +- m 2^e (m: 8 bits, a bf16's significand) times a small integer v needs no conversion of v: with M =
// +- 1.5 2^(e + s) the bits of M plus the integer m v are the bits of M + S v 2^(s - 23), as long as m v leaves M's
// binade neither way, and - M in fp32 leaves that product exactly. Two values of M fit one accumulator, in the upper
// and the lower 16 bits of a lane, the lower one read shifted up (mac_up16, sub_up16).
#pragma once

#include <aie_api/aie.hpp>

namespace al {

// acc + the 4x16x16 MMUL of bytes and nibbles (configuration 0): lane 16 r + t += sum over j < 16 of x[16 r + j]
// y[16 j + t]
[[clang::always_inline]] inline v64acc32 mac_4x16x16(v64acc32 acc, v64uint8 x, v128uint8 y)
{
    return __builtin_aie2p_I512_I1024_ACC2048_mac_conf(x, y, acc, 0);
}

// (m << 16) + x y per lane
template <typename X, typename Y>
[[clang::always_inline]] inline v64acc32 mac_up16(v64acc32 m, X x, Y y)
{
    return mac_elem_64_conf(x, y, m, 0, 1, 0, 0);
}

// f - the fp32 of the bits m << 16 (add_conf, which has no argument for the shift: lanes of fp32, the first input
// shifted and negated)
[[clang::always_inline]] inline v64accfloat sub_up16(v64accfloat f, v64acc32 m)
{
    return __builtin_aie2p_ACC2048_accfloat_add_conf((v64accfloat)m, f,
                                                     aie2p_compute_control(0, 0, 2, 3, 1, 0, 1, 0, 1, 0, 0));
}

}  // namespace al
