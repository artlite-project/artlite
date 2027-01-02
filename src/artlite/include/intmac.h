// The integer multiplier on fp32 (namespace al): products put into the low bits of an fp32.
//
// A scale S = +- m 2^e (m: 8 bits, a bf16's significand) times a small integer v needs no conversion of v: with M =
// +- 1.5 2^(e + s) the bits of M plus the integer m v are the bits of M + S v 2^(s - 23), as long as m v leaves M's
// binade neither way, and - M in fp32 leaves that product exactly. Two values of M fit one accumulator, in the upper
// and the lower 16 bits of a lane, the lower one read shifted up (mac_up16, sub_up16).
#pragma once

#include "shuffles.h"

namespace al {

// (m << 16) + x y per lane
template <detail::integer X, detail::integer Y>
AL_INLINE iacc<64> mac_up16(iacc<64> m, vec<X, 64> x, vec<Y, 64> y)
{
    return mac_elem_64_conf(x, y, m, 0, 1, 0, 0);
}

// f - the fp32 of the bits m << 16 (add_conf, which has no argument for the shift: lanes of fp32, the first input
// shifted and negated)
AL_INLINE acc<64> sub_up16(acc<64> f, iacc<64> m)
{
    return __builtin_aie2p_ACC2048_accfloat_add_conf(cast<accfloat>(m), f,
                                                     aie2p_compute_control(0, 0, 2, 3, 1, 0, 1, 0, 1, 0, 0));
}

// 16 rows' bf16 scales d = +- m 2^e (m: 8 bits) -> M, whose lanes [r 8][k 8] hold row r's +- 1.5 2^(e + 23) in the upper and row r + 8's
// in the lower 16 bits, and the rows' m as bytes, each 8 times (s0: rows 0 .. 7, s1: 8 .. 15). For bytes v, mac(M, v, s0)
// is then the bits of M + d v of rows 0 .. 7, mac_up16(M, v, s1) those of rows 8 .. 15. (The 0.5 of M's mantissa keeps both in its
// binade: H_r 65535 + (H_r + H_r+8), a sum of 16 bits, is one less in the upper half where it wraps. d = 0 gives products of 2^-124.)
AL_INLINE void row_scales(vec<bfloat16, 16> d16, iacc<64> &M, vec<uint8, 64> &s0, vec<uint8, 64> &s1)
{
    using V = vec<uint16, 32>;
    const V d = cast<uint16>(grow<32>(d16));
    const V h = add(bit_and(d, broadcast<uint16, 32>(0xFF80)), broadcast<uint16, 32>(16 << 7 | 0x40));
    const V h8 = ::shuffle(h.r[0], h.r[0], T128_4x2_hi);
    const V k = grow<32>(concat(broadcast<uint16, 8>(65535), broadcast<uint16, 8>(1)));
    M = mul_8x2_2x8(::shuffle(h.r[0], add(h, h8).r[0], T16_2x32_lo), k.r[0]);
    const vec<uint8, 64> b = cast<uint8>(d);
    const vec<uint8, 64> m = bit_or(vec<uint8, 64>(::shuffle(b.r[0], b.r[0], T8_64x2_lo)), broadcast<uint8, 64>(0x80));
    s0 = bcst_shuffle<64>(m, 0, T8_8x8);
    s1 = bcst_shuffle<64>(m, 1, T8_8x8);
}

// the fp32 of the bits m << 16, minus f
AL_INLINE acc<64> up16_sub(iacc<64> m, acc<64> f)
{
    return __builtin_aie2p_ACC2048_accfloat_add_conf(cast<accfloat>(m), f,
                                                     aie2p_compute_control(0, 0, 2, 3, 1, 0, 1, 0, 0, 1, 0));
}

}  // namespace al
