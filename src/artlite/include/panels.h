// bfp16 panels, the operands of the 8x8x8 matrix products (namespace al): in memory, as streams, encoded from fp32, multiplied,
// and their sums.
#pragma once

#include "mem.h"
#include "vec.h"

namespace al {

// ---------------------------------------------------------------------------------------------
// Panels
// ---------------------------------------------------------------------------------------------

// One 8x8 panel in registers: 8 blocks of 8 values (bfp16ebs8), a block per row: an exponent, 8 mantissas
using BV = v64bfp16ebs8;

// 64 fp32 or bf16 lanes as a panel, lanes 8 r .. 8 r + 7 its row r (rounded by the core's mode, set_rnd)
AL_INLINE BV to_bfp16(acc<64> x)
{
    return to_v64bfp16ebs8(x);
}
template <typename T>
AL_INLINE BV to_bfp16(vec<T, 64> v)
{
    return to_bfp16(to_acc(v));
}

// One whose mantissas are unsigned bytes (a weight's codes): the second operand of mac and mul
struct UBV {
    BV v;
};

// An exponent for all 8 blocks of a panel
AL_INLINE v8int8 e8(int e)
{
    v2int32 v;
    v[0] = v[1] = int(unsigned(e) * 0x01010101u);
    return (v8int8)v;
}

// The panel of mantissas m and exponents e (one a row, or one for all): lane 8 r + i holds m 2^(e - 133)
AL_INLINE BV bfp(vec<int8, 64> m, v8int8 e)
{
    BV x;
    x.mantissa = m;
    x.exponent = e;
    return x;
}
AL_INLINE UBV bfp(vec<uint8, 64> m, v8int8 e)
{
    return {bfp(cast<int8>(m), e)};
}
template <typename T>
AL_INLINE auto bfp(vec<T, 64> m, int e)
{
    return bfp(m, e8(e));
}

// One 8x8 panel in memory, as the block streams read and write it: 72 bytes, per row of 8 values a block of 9 bytes
// (the shared exponent, then 8 mantissas). A buffer of panels is an array of panel: p + n is the panel n after p.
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

// N panels from src to dst, in vectors of V bytes (V 16 where a panel's address is a multiple of 16 bytes only)
template <int N, int V = 32>
AL_INLINE void copy_panels(panel *__restrict dst, const panel *__restrict src)
{
    copy_bytes<72 * N, V>(dst, src);
}

// One panel from src to dst in 18 words: panels every 72 bytes are 8-byte aligned only (no vectors)
AL_INLINE void copy_panel(panel *__restrict dst, const panel *__restrict src)
{
    uint32_t *__restrict d = reinterpret_cast<uint32_t *>(dst);
    const uint32_t *__restrict s = reinterpret_cast<const uint32_t *>(src);
    AIE_LOOP_UNROLL_FULL
    for (int k = 0; k < 18; k++)
        d[k] = s[k];
}

// ---------------------------------------------------------------------------------------------
// Panel streams
// ---------------------------------------------------------------------------------------------

namespace detail {
// A panel stream's state: 72-byte panels through 64-byte accesses of memory bank R. RESTRICT: its accesses may move across
// others
template <aie_dm_resource R, bool RESTRICT>
struct stream {
    using E = aie_dm_resource_set_t<v64bfp16ebs8_unaligned, R>;
    using P = std::conditional_t<RESTRICT, E *__restrict, E *>;
    static constexpr int SIZE = sizeof(panel);
    P p;
    fifo_state_t s;
    AL_INLINE explicit stream(const panel *at) : p((P)at) { s.pos = 0; }
};
}  // namespace detail

// Panels popped in order from a pointer on, by loads through bank R; a pop may name another bank, and so its load port,
// itself (``pop<Q>()``). One port per stream leaves the other half idle where other loads need it too: accumulators load on
// port A only, so an fp32 C's loads there and every panel pop on port B are 36 loads for 32 products. Some of one stream's
// pops on port A go out beside the other stream's on port B, whose panels must then lie in another 16 KB region (or that
// cycle stalls). BInR: its loads may move across other accesses.
template <aie_dm_resource R = aie_dm_resource::none, bool RESTRICT = false>
struct BIn : detail::stream<R, RESTRICT> {
    using S = detail::stream<R, RESTRICT>;
    using S::p, S::s, S::SIZE, typename S::P;
    unsigned n = 0;  // (pops since the start; 8 panels are 9 lines of 64 bytes: a pop whose count is a constant other than 0 needs
                     // no fill of its own)

    AL_INLINE BIn(const panel *at) : S(at) {}

    template <aie_dm_resource Q = R>
    AL_INLINE BV pop()
    {
        using E = aie_dm_resource_set_t<v64bfp16ebs8_unaligned, Q>;
        std::conditional_t<RESTRICT, E *__restrict, E *> q = (E *)p;
        if (fills())
            fifo_ld_fill(q, s);
        n = (n + 1) % 8;
        const BV v = fifo_ld_pop(q, s);
        p = (P)q;
        return v;
    }
    // ... then on by panels (to a 64-byte boundary)
    AL_INLINE BV pop_seek(int panels)
    {
        if (fills())
            fifo_ld_fill(p, s);
        n = 0;
        return fifo_ld_pop_1d_byte(p, s, panels * SIZE);
    }

    // to another panel, which starts at a 64-byte boundary: by panels, or by the next step of a 2-D or 3-D walk in panels;
    // seek_byte: of a walk in bytes
    AL_INLINE void seek(int panels) { start(byte_incr(p, panels * SIZE)); }
    AL_INLINE void seek(dims_2d_t &d) { start(add_2d_byte(p, d.inc2 * SIZE, d.num1, d.count1, d.inc1 * SIZE)); }
    AL_INLINE void seek(dims_3d_t &d)
    {
        start(add_3d_byte(p, d.inc3 * SIZE, d.num1, d.count1, d.inc1 * SIZE, d.num2, d.count2, d.inc2 * SIZE));
    }
    AL_INLINE void seek_byte(dims_2d_t &d) { start(add_2d_byte(p, d)); }
    AL_INLINE void seek_byte(dims_3d_t &d) { start(add_3d_byte(p, d)); }

private:
    AL_INLINE bool fills() const { return !(__builtin_constant_p(n != 0) && n != 0); }
    AL_INLINE void start(P at)
    {
        p = at;
        n = 0;
        s.pos = 0;
    }
};
template <aie_dm_resource R = aie_dm_resource::none>
using BInR = BIn<R, true>;

// Panels pushed in order from a pointer on, by stores to bank R
template <aie_dm_resource R = aie_dm_resource::none>
struct BOut : detail::stream<R, false> {
    using S = detail::stream<R, false>;
    using S::p, S::s, S::SIZE;

    AL_INLINE BOut(panel *at) : S(at) {}

    AL_INLINE void push(BV v)
    {
        put(v);
        flush();
    }
    // Several panels and then one flush for all of them (pushes and flushes share a port): up to 8 panels, whose bytes past
    // whole lines of 64 wait in the stream
    AL_INLINE void put(BV v)
    {
        fifo_st_push(p, v, s);
    }
    AL_INLINE void flush()
    {
        fifo_st_flush(p, s);
    }
    // ... then on by panels, or by the next step of a 2-D walk in panels
    AL_INLINE void push_seek(BV v, int panels)
    {
        fifo_st_push(p, v, s);
        fifo_st_flush_1d_byte(p, s, panels * SIZE);
    }
    AL_INLINE void push_seek(BV v, dims_2d_t &d)
    {
        fifo_st_push(p, v, s);
        fifo_st_flush_2d_byte(p, s, d.inc2 * SIZE, d.num1, d.count1, d.inc1 * SIZE);
    }
};

// ---------------------------------------------------------------------------------------------
// Matrix products
// ---------------------------------------------------------------------------------------------

// c + x y^T and x y^T of 8x8 panels: lane 8 i + j gains the products of x's row i and y's row j
AL_INLINE acc<64> mac(acc<64> c, BV x, BV y)
{
    return mac_8x8_8x8T(x, y, c);
}
AL_INLINE acc<64> mul(BV x, BV y)
{
    return mul_8x8_8x8T(x, y);
}
AL_INLINE acc<64> mac(acc<64> c, BV x, UBV y)
{
    return mac_8x8_8x8T(x, 1, y.v, 0, c);
}
AL_INLINE acc<64> mul(BV x, UBV y)
{
    return mul_8x8_8x8T(x, 1, y.v, 0);
}

// c + t + x y^T, or per lane c + t + x y, in one instruction (``vaddmac.f``) and one rounding. A MAC reads its accumulator
// 3 cycles before it writes it, so a loop of k MACs a step on c starts a step every 3 k cycles at best; with the first products
// summed in t (mul, mac) and this for the last one, every 3. t's products start 3 cycles apart: an operand that two of them
// share stays in its register that much longer, which can hold the II up instead (then an accumulator per product, summed
// after the loop)
AL_INLINE acc<64> addmac(acc<64> c, acc<64> t, BV x, BV y)
{
    return addmac_8x8_8x8T(x, y, c, t);
}
template <unsigned N>
AL_INLINE acc<N> addmac(acc<N> c, acc<N> t, vec<bfloat16, N> x, vec<bfloat16, N> y)
{
    if constexpr (N == 64)
        return addmac_elem_64(v64bfloat16(x), v64bfloat16(y), c, t);
    else
        return extract<N>(acc<32>(addmac_elem_32(grow<32>(x), grow<32>(y), grow<32>(c), grow<32>(t))), 0);
}

// c + x0 y0^T + x1 y1^T, or per lane c + x0 y0 + x1 y1 (by addmac)
template <typename X>
AL_INLINE auto mac2(auto c, X x0, X y0, X x1, X y1)
{
    return addmac(c, mul(x0, y0), x1, y1);
}

// ---------------------------------------------------------------------------------------------
// Panels of two parts: hi + lo
// ---------------------------------------------------------------------------------------------

// -I as a bfp16 panel (diagonal mantissa -64 at exponent 127: value m 2^(E - 133) = -1). The mantissas are an array
// that a load reads: a v64int8 constant would be built lane by lane (64 vpush).
AL_INLINE BV neg_eye()
{
    alignas(64) static const int8_t d_[64] = {
        -64, 0, 0, 0, 0, 0, 0, 0, 0, -64, 0, 0, 0, 0, 0, 0, 0, 0, -64, 0, 0, 0, 0, 0, 0, 0, 0, -64, 0, 0, 0, 0,
        0, 0, 0, 0, -64, 0, 0, 0, 0, 0, 0, 0, 0, -64, 0, 0, 0, 0, 0, 0, 0, 0, -64, 0, 0, 0, 0, 0, 0, 0, 0, -64,
    };
    static const v8int8 e_ = {127, 127, 127, 127, 127, 127, 127, 127};
    return {load<64>(d_), e_};
}

// +I as a bfp16 panel
AL_INLINE BV eye()
{
    alignas(64) static const int8_t d_[64] = {
        64, 0, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 0, 0,
        0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 64,
    };
    static const v8int8 e_ = {127, 127, 127, 127, 127, 127, 127, 127};
    return {load<64>(d_), e_};
}

// x -> hi = bfp16(x), lo = bfp16(x - hi); x - hi is exact in the matrix product x + hi (-I)^T
AL_INLINE void split_hilo(acc<64> x, BV nI, BV &hi, BV &lo)
{
    hi = to_bfp16(x);
    lo = to_bfp16(mac(x, hi, nI));
}

// x (32 lanes: rows 0 .. 3 of 8) -> the A panel [bfp16(x); bfp16(x - bfp16(x))]: rows 4 .. 7 the lo parts, ~14
// bits below each block's maximum (decode inputs of 4 token slots, attention queries)
AL_INLINE BV hilo4(acc<32> x, BV nI)
{
    const acc<64> xx = concat(x, x);
    return to_bfp16(concat(x, extract<32>(mac(xx, to_bfp16(xx), nI), 1)));
}

// ... of x0 and of x1, one matrix product for both lo parts
AL_INLINE void hilo4x2(acc<32> x0, acc<32> x1, BV nI, BV &p0, BV &p1)
{
    const acc<64> x = concat(x0, x1), lo = mac(x, to_bfp16(x), nI);
    p0 = to_bfp16(concat(x0, extract<32>(lo, 0)));
    p1 = to_bfp16(concat(x1, extract<32>(lo, 1)));
}

// c + A (hi + lo) B (hi + lo)^T: three products (a, b: hi and lo panels)
AL_INLINE acc<64> mm3(acc<64> c, BV ah, BV al, BV bh, BV bl)
{
    return mac(mac(mac(c, ah, bh), ah, bl), al, bh);
}

// x (64 fp32) -> the panels hi, lo (bfp16 of the 8 x 8 block, 8 values per block along the lanes' fast axis) pushed at out
AL_INLINE void push2(acc<64> x, BV nI, panel *out)
{
    BV h, l;
    split_hilo(x, nI, h, l);
    BOut<> po(out);
    po.push(h);
    po.push(l);
}

}  // namespace al
