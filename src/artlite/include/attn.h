// What the attention kernels share (namespace al): V records, the preps' stage rows and panels, softmax sums.
#pragma once

#include "fp32.h"
#include "mem.h"
#include "panels.h"
#include "shuffles.h"

namespace al {

// A V record of 8 positions is per d-block a panel of 8 blocks, one per dim over the positions (the K-axis of P V is
// the positions). Re-encoding a record whenever a position joins rounds its earlier positions again with an exponent
// that later values raised: what a position sees would depend on later positions and on rolled-back ones. So an
// open record's values stay exact (bf16 rows [d-block nd][position 8][8]) and its panels are encoded from them, up to
// the position that reads them.

// (nd: the d-blocks of a record. The loops of a run-time nd are pipelined for MIN iterations on (default 32): nd >= MIN;
// a template ND > 0 is the count, known at compile time.)

// 32 scores of a softmax step, then the two passes' P and f in their place (kmath.p_pass1 / p_pass2, layout "inplace"):
// a, then pf.P and pf.f in bf16
union pstep {
    float a[32];
    struct {
        bfloat16 P[32], f[32];
    } pf;
};

// A record's V panels -> its rows (exact: a bfp16 value has 8 significant bits)
AL_INLINE void v_rows(const panel *__restrict rec, bfloat16 *__restrict rows, int nd)
{
    BIn<> vi(rec);
    AIE_LOOP_NO_UNROLL
    for (int db = 0; db < nd; db++) {
        store(rows + 64 * db, to_bf16(mul(eye(), vi.pop())));  // ([position][dim])
    }
}

// A position's V (src: 8 nd bf16) into its row of a record's rows (dst: the row's first 8 values)
template <int ND = 0, int MIN = 32>
AL_INLINE void v_put(bfloat16 *__restrict dst, const bfloat16 *__restrict src, int nd)
{
    if constexpr (ND > 0) {
        for (int db = 0; db < ND; db++)
            store(dst + 64 * db, load<8>(src + 8 * db));
    } else {  // (walked pointers: II 1; an index shared by both: II 4. Under minsize the walked loop is not pipelined)
        AIE_PREPARE_FOR_POSTPIPELINING
        AIE_LOOP_MIN_ITERATION_COUNT(MIN)
        for (int db = 0; db < nd; db++, dst += 64, src += 8)
            store(dst, load<8>(src));
    }
}

// rows, those from position n on as zeros -> the record's V panels
template <int MIN = 32>
AL_INLINE void v_enc(const bfloat16 *__restrict rows, panel *__restrict rec, int nd, int n)
{
    BOut<> o(rec);
    const mask<64> keep(n < 8 ? (1ull << (8 * n)) - 1 : ~0ull);
    AIE_PREPARE_FOR_POSTPIPELINING
    AIE_LOOP_MIN_ITERATION_COUNT(MIN)
    for (int db = 0; db < nd; db++) {
        const vec<bfloat16, 64> pd = select(zeros<bfloat16, 64>(), load<64>(rows + 64 * db), keep);
        o.push(to_bfp16(transpose<8, 8>(pd)));
    }
}

// row (ND * 8 fp32) -> row r of the stage [d-block ND][r 8][8]; up to 16 blocks unrolled (64-112 B less than the
// pipelined ZOL; 32 blocks: 32 B more)
template <int ND>
AL_INLINE void stage_row(const float *__restrict row, float *__restrict st, int r)
{
    float *__restrict d = st + 8 * r;
    AIE_LOOP_UNROLL(ND <= 16 ? ND : 1)
    for (int db = 0; db < ND; db++) {
        store(d, load<8>(row));
        row += 8;
        d += 64;
    }
}

// the stage [d-block ND][r 8][8] -> per d-block the hi panel and the lo panel: one stream (hi, lo per d-block), or
// two ([hi panels ND | lo panels ND], the lo ones at out + ND)
template <int ND, bool INTERLEAVED>
AL_INLINE void encode_hilo(const float *__restrict st, panel *__restrict out)
{
    const BV nI = neg_eye();
    BOut<> ho(out);
    if constexpr (INTERLEAVED) {
        for (int db = 0; db < ND; db++) {
            BV h, l;
            split_hilo(load<64>(st), nI, h, l);
            ho.push(h);
            ho.push(l);
            st += 64;
        }
    } else {
        BOut<> lo(out + ND);
        for (int db = 0; db < ND; db++) {
            BV h, l;
            split_hilo(load<64>(st), nI, h, l);
            ho.push(h);
            lo.push(l);
            st += 64;
        }
    }
}

// the stage [d-block ND][r 8][8] -> per d-block the single bfp16 panel; up to 8 blocks unrolled (16 B and ~30 cycles
// less; 16 blocks: 130-180 B more)
template <int ND>
AL_INLINE void encode_panel(const float *__restrict st, panel *__restrict out)
{
    BOut<> o(out);
    AIE_LOOP_UNROLL(ND <= 8 ? ND : 1)
    for (int db = 0; db < ND; db++) {
        o.push(to_bfp16(load<64>(st)));
        st += 64;
    }
}

// The V panel of d-block db of 8 tokens' rows (bf16, HD per row): per dim of the 8 a block over the positions
template <int HD>
AL_INLINE BV vpan(const bfloat16 *__restrict v, int db)
{
    return to_bfp16(transpose<8, 8>(load_rows<8, 8>(v + 8 * db, HD)));  // ([position][dim] -> [dim][position])
}

// y = yi + yi (a0 - 1) + yw a1 over n >= MIN blocks of 32 lanes (yi, y: one buffer, read before written; a0 - 1, a1
// per lane as bf16 hi + lo: per term the three products of mulff, all six on yi in one accumulator): two partial
// softmax sums merged, or one rescaled (a1 = 0). A row whose factor is 1 keeps its values exactly (y a0 as a product
// would truncate them to 16 bits: a row's numbers would depend on whether another row of its vector rescaled).
template <int MIN = 32>
AL_INLINE void merge(const float __aie_dm_resource_a *__restrict yi, float *__restrict y,
                                           const float __aie_dm_resource_b *__restrict yw, vec<float, 32> a0,
                                           vec<float, 32> a1, int n)
{
    vec<bfloat16, 32> a0h, a0l, a1h, a1l;
    split2(sub(a0, broadcast<float, 32>(1.0f)), a0h, a0l);
    split2(a1, a1h, a1l);
    AIE_PREPARE_FOR_POSTPIPELINING
    AIE_LOOP_MIN_ITERATION_COUNT(MIN)
    for (int db = 0; db < n; db++) {
        const vec<float, 32> u = load<32>(yi), w = load<32>(yw);
        yi += 32;
        yw += 32;
        vec<bfloat16, 32> uh, ul, wh, wl;
        split2(u, uh, ul);
        split2(w, wh, wl);
        acc<32> sum = mac(to_acc(u), uh, a0h);
        sum = mac(sum, uh, a0l);
        sum = mac(sum, ul, a0h);
        sum = mac(sum, wh, a1h);
        sum = mac(sum, wh, a1l);
        sum = mac(sum, wl, a1h);
        store(y, to_f32(sum));
        y += 32;
    }
}

// Flash attention's rows whose maximum grew (64 lanes: 8 rows of 8): mn = max(m, rm) (rm: the rows' group maxima),
// m := mn, o (ND blocks of 64 fp32) and l scaled by 2^(m - mn) (exp2: the kernel's 2^x of 64 fp32). mn is stored and l
// scaled before o's loop, so nothing stays live across it (II 8; 14 with mn held for a store after it).
template <int ND, typename E>
AL_INLINE void rescale(float *__restrict o, float *__restrict pl, float *__restrict pm,
                                             const float *__restrict prm, E exp2)
{
    const vec<float, 64> m = load<64>(pm);
    const vec<float, 64> mn = max(m, load<64>(prm));
    store(pm, mn);
    const vec<float, 64> a = exp2(sub(m, mn));
    store(pl, mulff(load<64>(pl), a));
    scale<ND>(o, o, a);
}

}  // namespace al
