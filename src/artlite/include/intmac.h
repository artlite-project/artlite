// The integer multiplier where aie_api has no form for it (namespace al): products put into the low bits of an fp32.
//
// A scale S = +- m 2^e (m: 8 bits, a bf16's significand) times a small integer v needs no conversion of v: with M =
// +- 1.5 2^(e + s) the bits of M plus the integer m v are the bits of M + S v 2^(s - 23), as long as m v leaves M's
// binade neither way, and - M in fp32 leaves that product exactly. Two values of M fit one accumulator, in the upper
// and the lower 16 bits of a lane, the lower one read shifted up (mac_up16, sub_up16).
#pragma once

#include <aie_api/aie.hpp>

#include "shuffles.h"

namespace al {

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

// 16 rows' bf16 scales d = +- m 2^e (m: 8 bits) -> M, whose lanes [r 8][k 8] hold row r's +- 1.5 2^(e + 23) in the upper and row r + 8's
// in the lower 16 bits, and the rows' m as bytes, each 8 times (s0: rows 0 .. 7, s1: 8 .. 15). For bytes v, mac_elem_64(v, s0, M)
// is then the bits of M + d v of rows 0 .. 7, mac_up16(M, v, s1) those of rows 8 .. 15. (The 0.5 of M's mantissa keeps both in its
// binade: H_r 65535 + (H_r + H_r+8), a sum of 16 bits, is one less in the upper half where it wraps. d = 0 gives products of 2^-124.)
[[clang::always_inline]] inline void row_scales(aie::vector<bfloat16, 16> d16, v64acc32 &M, v64uint8 &s0, v64uint8 &s1)
{
    using V = aie::vector<uint16, 32>;
    const v32uint16 d = (v32uint16)(v32bfloat16)d16.template grow<32>();
    const V h = aie::add(aie::bit_and(V(d), aie::broadcast<uint16, 32>(0xFF80)), aie::broadcast<uint16, 32>(16 << 7 | 0x40));
    const V h8(::shuffle((v32uint16)h, (v32uint16)h, T128_4x2_hi));
    const V k = aie::concat(aie::broadcast<uint16, 8>(65535), aie::broadcast<uint16, 8>(1)).template grow<32>();
    M = mul_8x2_2x8((v32uint16)V(::shuffle((v32uint16)h, (v32uint16)aie::add(h, h8), T16_2x32_lo)), (v32uint16)k);
    const aie::vector<uint8, 64> m =
        aie::bit_or(aie::vector<uint8, 64>(::shuffle((v64uint8)d, (v64uint8)d, T8_64x2_lo)), aie::broadcast<uint8, 64>(0x80));
    s0 = (v64uint8)bcst_shuffle<64>((v16int32)(v64uint8)m, 0, T8_8x8);
    s1 = (v64uint8)bcst_shuffle<64>((v16int32)(v64uint8)m, 1, T8_8x8);
}

// the fp32 of the bits m << 16, minus f
[[clang::always_inline]] inline v64accfloat up16_sub(v64acc32 m, v64accfloat f)
{
    return __builtin_aie2p_ACC2048_accfloat_add_conf((v64accfloat)m, f,
                                                     aie2p_compute_control(0, 0, 2, 3, 1, 0, 1, 0, 0, 1, 0));
}

}  // namespace al
