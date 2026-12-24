// bfp16 panels, the operands of the 8x8x8 MMULs (namespace al): in memory, as streams, encoded from fp32, and their sums.
#pragma once

#include <aie_api/aie.hpp>

#include "mem.h"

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
// A panel stream whose pops name their bank, and so their load port, one by one (``pop<R>()``). BInR's take one port, and where
// other loads need it too the loop is bound by it with the other port half idle: accumulators load on port A only, so an
// fp32 C's loads there and every panel pop on port B are 36 loads for 32 MMULs. Some of one stream's pops on port A go out
// beside the other stream's on port B, whose panels must then lie in another 16 KB region (or that cycle stalls)
struct BInP {
    using P = BV::native_pointer_type;
    P *__restrict p;
    fifo_state_t s;
    unsigned n = 0;  // (pops since the start, a compile-time constant in the loops: a pop fills one 64-byte line, 8 panels are 9)
    [[clang::always_inline]] explicit BInP(const panel *from) : p((P *)from) { s.pos = 0; }
    template <aie_dm_resource R>
    [[clang::always_inline]] BV pop()
    {
        using Q = aie::detail::add_memory_bank_t<R, P>;
        Q *__restrict q = (Q *)p;
        if (n == 0)
            fifo_ld_fill(q, s);
        n = (n + 1) % 8;
        const BV v = fifo_ld_pop(q, s);
        p = (P *)q;
        return v;
    }
    // (aie_api's seeks: seek in panels, seek_byte in bytes; to a 64-byte boundary)
    [[clang::always_inline]] void seek(int panels) { start(byte_incr(p, panels * int(sizeof(panel)))); }
    [[clang::always_inline]] void seek(dims_2d_t &d)
    {
        constexpr int N = sizeof(panel);
        start(add_2d_byte(p, d.inc2 * N, d.num1, d.count1, d.inc1 * N));
    }
    [[clang::always_inline]] void seek_byte(dims_3d_t &d) { start(add_3d_byte(p, d)); }

private:
    [[clang::always_inline]] void start(P *at)
    {
        p = at;
        n = 0;
        s.pos = 0;
    }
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

// ---------------------------------------------------------------------------------------------
// Sums with one instruction on a loop's accumulator (``vaddmac.f``)
// ---------------------------------------------------------------------------------------------

// c + t + x y^T, or per lane c + t + x y, in one instruction and one rounding. A MAC reads its accumulator 3 cycles before
// it writes it, so a loop of k MACs a step on c starts a step every 3 k cycles at best; with the first products summed in t
// (mul, mac) and this for the last one, every 3. t's products start 3 cycles apart: an operand that two of them share stays
// in its register that much longer, which can hold the II up instead (then an accumulator per product, summed after the
// loop)
[[clang::always_inline]] inline aie::accum<accfloat, 64> addmac(aie::accum<accfloat, 64> c, aie::accum<accfloat, 64> t, const BV &x,
                                                                const BV &y)
{
    return addmac_8x8_8x8T(x, y, c, t);
}
template <unsigned N>
[[clang::always_inline]] inline aie::accum<accfloat, N> addmac(aie::accum<accfloat, N> c, aie::accum<accfloat, N> t,
                                                               aie::vector<bfloat16, N> x, aie::vector<bfloat16, N> y)
{
    static_assert(N == 16 || N == 32 || N == 64);
    if constexpr (N == 64)
        return addmac_elem_64(x, y, c, t);
    else if constexpr (N == 32)
        return addmac_elem_32(x, y, c, t);
    else  // (the instruction has 32 lanes)
        return aie::accum<accfloat, 32>(addmac_elem_32(x.template grow<32>(), y.template grow<32>(), c.template grow<32>(),
                                                       t.template grow<32>())).template extract<16>(0);
}

// c + x0 y0^T + x1 y1^T, or per lane c + x0 y0 + x1 y1
[[clang::always_inline]] inline aie::accum<accfloat, 64> mac2(aie::accum<accfloat, 64> c, const BV &x0, const BV &y0, const BV &x1,
                                                              const BV &y1)
{
    return addmac(c, mul_8x8_8x8T(x0, y0), x1, y1);
}
template <unsigned N>
[[clang::always_inline]] inline aie::accum<accfloat, N> mac2(aie::accum<accfloat, N> c, aie::vector<bfloat16, N> x0,
                                                             aie::vector<bfloat16, N> y0, aie::vector<bfloat16, N> x1,
                                                             aie::vector<bfloat16, N> y1)
{
    return addmac(c, aie::mul(x0, y0), x1, y1);
}

}  // namespace al
