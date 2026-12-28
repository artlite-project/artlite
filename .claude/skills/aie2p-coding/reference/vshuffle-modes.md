# Lane permutations (AIE2P)

Every instruction that moves lanes between or within registers, how Peano emits it and what it returns, as measured on
the NPU (byte-labelled inputs, every mode, shift and index a runtime value); then aie_api's permutations by cost, and
the shorter forms `shuffles.h` (namespace `al`) uses.

## Instructions

All but the last three issue on the move (mv) slot, one per bundle, and give their result 2 cycles later; those that
read a scalar register (a mode, shift, mask or runtime index) also take an `L_RM_PORT` cycle. Peano's calls are the
`aie2p` intrinsics of llvm-aie's clang headers.

| instruction | Peano | what it returns |
|---|---|---|
| `vshuffle` | `shuffle(a, b, mode)`, one input: `shuffle(a, mode)` | the mode's permutation of `a \|\| b` (table below); only mode bits 5..0 count (64..127 = 0..63); the unnamed 56..63 return `a`'s 16-bit lane 0, zeros elsewhere |
| `vshift` | `shift_bytes(a, b, s)` | `(a \|\| b \|\| zeros)[s : s + 64]` for s < 128: s >= 64 shifts `b` down with zero fill (`shift_bytes(x, v, 64 + k)` = v down by k bytes, no zero register); s >= 128 as unsigned (negative values too): zeros |
| `vshift.align` | `shiftx(a, b, step, s)` | step 1 .. 4: x = `a` down by 2^(step+1) bytes (4, 8, 16, 32) with zero fill, then `x[0 : 64 - s] \|\| b[0 : s]`; only bits 2..0 of the step count (9 .. 12 act as 1 .. 4); the steps 0 and 5 .. 7 act as `vshift` |
| `vsel.8/16/32` | `sel(a, b, m)` | lane i = `b`'s where mask bit i is set, else `a`'s; `vsel.8`'s mask is 64 bits (low word: lanes 0 .. 31) |
| `vbcst.8/16/32/64` | `broadcast_to_v64int8(c)` .. `broadcast_s32(c)`, aie::broadcast | a scalar in every lane; from a vector's lane the compiler adds a `vextract` (`vextbcst` does both) |
| `vextbcst.16/32/64/128` | `broadcast_elem(x, i)`, `broadcast_elem_128(x, i)`; an immediate index needs no port | element i of x in every lane; i wraps modulo the elements (`.32`: 16 -> 0; `.128`: 4 -> 0, -1 -> 3). `broadcast_elem(v32bfloat16, i)` is `.32`: it repeats the bf16 pair 2 i, 2 i + 1 (the int16 form repeats lane i) |
| `vbcstshfl.8/16/32/64` | `shuffle_s8 / s16 / s32 / v2s32(c, mode)` (`__builtin_aie2p_vbcst_shuffleN`) | `shuffle(bcst(c), zeros, mode)`: the second input is zeros in every mode |
| `vextbcstshfl.16/32/64/128` | the forms below | `shuffle(vextbcst(x, i), zeros, mode)`, one op; the index wraps as `vextbcst`'s |
| `vextract.8/16/32/64` / `vinsert` | `extract_elem(x, i)`, `insert(x, i, c)` | a lane to a scalar register / a scalar into a lane |
| `vpush.hi.8/16/32` | (a vector built from scalars) | the register shifted down one lane, the scalar in its top lane: Peano builds every lane-wise vector this way (no pattern makes `vpush.lo`) |
| `vldb.4x16/32/64.lo/hi` | `load_4x*` (ldb slot) | the LUT gathers: `operators/kmath/gather.py`'s docstring |
| `vst.pack` / `vunpack` | `pack(v)` (a packing store, st slot: the size in `crpacksize`), `unpack(v)` (ldb slot, 7 cycles) | narrowed / widened lanes (int16 <-> int8, int8 <-> int4) in lane order: `pack` truncates without saturation mode (128 -> -128, 300 -> 44), lane 2 k of int4 in byte k's low nibble; `unpack` sign-extends |

`vextbcstshfl` is selected only from these forms, each with the one-input `shuffle(v, mode)` (an undefined second
input; `shuffle(b, b, mode)` does not fuse):

- `.16`: `shuffle((v16int32)broadcast_to_v32bfloat16(extract_elem(x, i)), mode)` (or the int16 form), any index;
- `.32`: `shuffle(.., broadcast_to_v32bfloat16(extract_v2bfloat16(x, i)), mode)`; the int32
  `broadcast_to_v16int32(extract_elem(x, i))` gives `vextbcst.32` + `vshuffle`;
- `.64`: `shuffle((v16int32)broadcast_to_v32bfloat16(extract_v4bfloat16(x, i)), mode)` (`al::bcst_shuffle<64>`), a
  constant index only (a runtime one: 4 ops); without the shuffle the int form `broadcast_to_v16int32(extract_v2int32(x,
  i))` is one `vextbcst.64` but the bf16 one `vextract.64` + `vbcst.64`;
- `.128`: `shuffle(broadcast_elem_128(x, i), mode)` (`al::bcst_shuffle<128>`), any index.

Its second input being zeros, only one-input modes are useful (`T16_8x8_lo` of a repeated 128-bit element returns 4 of
its 8 copies, the rest 0). Its destination is an x register: a result wanted in an accumulator (fp32 arithmetic)
compiles to `vextract` + `vbcst` + `vshuffle`, where `vextbcst.128` and two shuffles stay shorter (`al::rep8_t`). A
source vector passed by pointer can become a scalar load and `vbcst`.

## vshuffle modes

Lanes count `a`'s first, then `b`'s (a 512-bit input holds 16 lanes of 32 bits, 32 of 16, 64 of 8); the last column
lists the first 16 source lanes of the result, in the lane width the mode moves. The headers (`aie2p_enums.h`) name the
modes without saying what they do; aie_api uses a few of them (`T32_1x16_flip`, `T16_1x2_flip`, `T8_1x4_flip` in
`reverse.hpp`).

| mode | name | bits | result | source lanes |
|---|---|---|---|---|
| 0 | T8_64x2_lo | 8 | even bytes of a, b | 0 2 4 6 8 10 12 14 16 18 20 22 24 26 28 30 .. |
| 1 | T8_64x2_hi | 8 | odd bytes of a, b | 1 3 5 7 9 11 13 15 17 19 21 23 25 27 29 31 .. |
| 2 | T16_32x2_lo | 16 | even lanes of a, b | 0 2 4 6 8 10 12 14 16 18 20 22 24 26 28 30 .. |
| 3 | T16_32x2_hi | 16 | odd lanes of a, b | 1 3 5 7 9 11 13 15 17 19 21 23 25 27 29 31 .. |
| 4 | T32_16x2_lo | 32 | even lanes of a, b | 0 2 4 6 8 10 12 14 16 18 20 22 24 26 28 30 |
| 5 | T32_16x2_hi | 32 | odd lanes of a, b | 1 3 5 7 9 11 13 15 17 19 21 23 25 27 29 31 |
| 6 | T64_8x2_lo | 32 | even 64-bit pieces of a, b | 0 1 4 5 8 9 12 13 16 17 20 21 24 25 28 29 |
| 7 | T64_8x2_hi | 32 | odd 64-bit pieces | 2 3 6 7 10 11 14 15 18 19 22 23 26 27 30 31 |
| 8 | T128_4x2_lo | 32 | even 128-bit pieces of a, b | 0 1 2 3 8 9 10 11 16 17 18 19 24 25 26 27 |
| 9 | T128_4x2_hi | 32 | odd 128-bit pieces | 4 5 6 7 12 13 14 15 20 21 22 23 28 29 30 31 |
| 10 | T256_2x2_lo | 32 | a's low half, b's low half | 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23 |
| 11 | T256_2x2_hi | 32 | a's high half, b's high half | 8 9 10 11 12 13 14 15 24 25 26 27 28 29 30 31 |
| 12 | T128_2x4_lo | 32 | 128-bit pieces of a, b interleaved (low halves) | 0 1 2 3 16 17 18 19 4 5 6 7 20 21 22 23 |
| 13 | T128_2x4_hi | 32 | the same, high halves | 8 9 10 11 24 25 26 27 12 13 14 15 28 29 30 31 |
| 14 | T64_2x8_lo | 32 | 64-bit pieces interleaved (low halves) | 0 1 16 17 2 3 18 19 4 5 20 21 6 7 22 23 |
| 15 | T64_2x8_hi | 32 | the same, high halves | 8 9 24 25 10 11 26 27 12 13 28 29 14 15 30 31 |
| 16 | T32_2x16_lo | 32 | lanes interleaved (low halves) | 0 16 1 17 2 18 3 19 4 20 5 21 6 22 7 23 |
| 17 | T32_2x16_hi | 32 | the same, high halves | 8 24 9 25 10 26 11 27 12 28 13 29 14 30 15 31 |
| 18 | T16_2x32_lo | 16 | lanes interleaved (low halves) | 0 32 1 33 2 34 3 35 4 36 5 37 6 38 7 39 .. |
| 19 | T16_2x32_hi | 16 | the same, high halves | 16 48 17 49 18 50 19 51 20 52 21 53 22 54 23 55 .. |
| 20 | T8_2x64_lo | 8 | bytes interleaved (low halves) | 0 64 1 65 2 66 3 67 4 68 5 69 6 70 7 71 .. |
| 21 | T8_2x64_hi | 8 | the same, high halves | 32 96 33 97 34 98 35 99 36 100 37 101 38 102 39 103 .. |
| 22 | T512_1x2_lo | 32 | a | 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 |
| 23 | T512_1x2_hi | 32 | b | 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 |
| 24 | T16_16x4_lo | 16 | a, b as 16 rows x 4: columns 0, 1 (transpose) | 0 4 8 12 16 20 24 28 32 36 40 44 48 52 56 60 .. |
| 25 | T16_16x4_hi | 16 | columns 2, 3 | 2 6 10 14 18 22 26 30 34 38 42 46 50 54 58 62 .. |
| 26 | T16_4x16_lo | 16 | a, b as 4 rows x 16: lane 4 c + r = row r, column c < 8 (transpose) | 0 16 32 48 1 17 33 49 2 18 34 50 3 19 35 51 .. |
| 27 | T16_4x16_hi | 16 | columns 8 .. 15 | 8 24 40 56 9 25 41 57 10 26 42 58 11 27 43 59 .. |
| 28 | T16_8x4 | 16 | one input, 8x4 -> 4x8: lane 8 k + i = in[4 i + k] | 0 4 8 12 16 20 24 28 1 5 9 13 17 21 25 29 .. |
| 29 | T16_4x8 | 16 | one input, 4x8 transpose: lane 4 c + r = in[8 r + c] | 0 8 16 24 1 9 17 25 2 10 18 26 3 11 19 27 .. |
| 30 | T32_8x4_lo | 32 | a, b as 8 rows x 4: lane 8 k + i = in[4 i + k], k = 0, 1 | 0 4 8 12 16 20 24 28 1 5 9 13 17 21 25 29 |
| 31 | T32_8x4_hi | 32 | k = 2, 3 | 2 6 10 14 18 22 26 30 3 7 11 15 19 23 27 31 |
| 32 | T32_4x8_lo | 32 | a, b as 4 rows x 8: lane 4 c + r = in[8 r + c], c < 4 | 0 8 16 24 1 9 17 25 2 10 18 26 3 11 19 27 |
| 33 | T32_4x8_hi | 32 | c = 4 .. 7 | 4 12 20 28 5 13 21 29 6 14 22 30 7 15 23 31 |
| 34 | T32_4x4 | 32 | one input, 4x4 transpose | 0 4 8 12 1 5 9 13 2 6 10 14 3 7 11 15 |
| 35 | T8_8x8 | 8 | one input, bytes 8x8 transpose | 0 8 16 24 32 40 48 56 1 9 17 25 33 41 49 57 .. |
| 36 | T8_16x4 | 8 | one input, bytes 16x4 -> 4x16 | 0 4 8 12 16 20 24 28 32 36 40 44 48 52 56 60 .. |
| 37 | T8_4x16 | 8 | one input, bytes 4x16 -> 16x4 | 0 16 32 48 1 17 33 49 2 18 34 50 3 19 35 51 .. |
| 38 | T16_1x2_flip | 16 | one input, swap of adjacent lanes | 1 0 3 2 5 4 7 6 9 8 11 10 13 12 15 14 .. |
| 39 | T16_4x4 | 16 | one input, 4x4 transpose per half | 0 4 8 12 1 5 9 13 2 6 10 14 3 7 11 15 .. |
| 40 | T16_4x2 | 16 | one input, per 8 lanes: evens, odds | 0 2 4 6 1 3 5 7 8 10 12 14 9 11 13 15 .. |
| 41 | T16_2x4 | 16 | one input, per 8 lanes: halves interleaved | 0 4 1 5 2 6 3 7 8 12 9 13 10 14 11 15 .. |
| 42 | T16_8x2 | 16 | one input, per 16 lanes: evens, odds | 0 2 4 6 8 10 12 14 1 3 5 7 9 11 13 15 .. |
| 43 | T16_2x8 | 16 | one input, per 16 lanes: halves interleaved | 0 8 1 9 2 10 3 11 4 12 5 13 6 14 7 15 .. |
| 44 | T16_16x2 | 16 | one input: evens, odds | 0 2 4 6 8 10 12 14 16 18 20 22 24 26 28 30 .. |
| 45 | T16_2x16 | 16 | one input: halves interleaved | 0 16 1 17 2 18 3 19 4 20 5 21 6 22 7 23 .. |
| 46 | T8_8x4 | 8 | one input, per 32 bytes: 8x4 -> 4x8 | 0 4 8 12 16 20 24 28 1 5 9 13 17 21 25 29 .. |
| 47 | T8_4x8 | 8 | one input, per 32 bytes: 4x8 transpose | 0 8 16 24 1 9 17 25 2 10 18 26 3 11 19 27 .. |
| 48 | T32_8x2 | 32 | one input: evens, odds | 0 2 4 6 8 10 12 14 1 3 5 7 9 11 13 15 |
| 49 | T32_2x8 | 32 | one input: halves interleaved | 0 8 1 9 2 10 3 11 4 12 5 13 6 14 7 15 |
| 50 | T64_4x2 | 32 | one input, 64-bit pieces: evens, odds | 0 1 4 5 8 9 12 13 2 3 6 7 10 11 14 15 |
| 51 | T64_2x4 | 32 | one input, 64-bit pieces: halves interleaved | 0 1 8 9 2 3 10 11 4 5 12 13 6 7 14 15 |
| 52 | T16_8x8_lo | 16 | a, b as 8 rows x 8: lane 8 k + i = in[8 i + k], k < 4 (transpose) | 0 8 16 24 32 40 48 56 1 9 17 25 33 41 49 57 .. |
| 53 | T16_8x8_hi | 16 | k = 4 .. 7 | 4 12 20 28 36 44 52 60 5 13 21 29 37 45 53 61 .. |
| 54 | T32_1x16_flip | 32 | one input, reverse of the 16 lanes | 15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0 |
| 55 | T8_1x4_flip | 8 | one input, bytes reversed within each 32-bit lane | 3 2 1 0 7 6 5 4 11 10 9 8 15 14 13 12 .. |

- Rows of 8 (`shuffles.h` `row8_max`, `row8_sum`, `rep8_t`): 29 / 32-33 put row r, column c in lane 4 c + r; 28 /
  30-31 are their inverses, and with 4 values repeated (`broadcast_elem_128`) they broadcast each to 8 lanes; 52-53
  (`T16_8x8`) do the same for 16-bit rows of 8 (`al::rep8_t`, `al::row8_reduce` of 64 bf16 lanes).
- Only 38 (a pair swap) and 40 / 41 (lane 0 fixed) keep every 16-bit lane in its 8-lane group, and every
  `shift_bytes` rotation crosses groups: no single op moves each lane of a row of 8 to another pair.

## aie_api and the compiler

Generic code lowers to these instructions unevenly (mv-slot ops of one call, from the assembly):

- `__builtin_shufflevector` maps to subvector copies, broadcasts and `vsel` only, never a `vshuffle` mode: any other
  mask goes lane by lane (`vextract` + `vpush.hi` per lane; a reverse of 32 bf16: 64 ops).
- `aie::interleave_zip` / `interleave_unzip` of 128-bit vectors (8 bf16, 4 fp32) go lane by lane too: an unzip tree of
  64 bf16 lanes down to 8 took 39 ops (16 `vextract` + 16 `vpush.hi`; `al::row8_reduce`: 4), its vision step 61 cycles
  with the negation and the repeat (23 with `al::rep8`), the same over 32 fp32 lanes in a loop 1748 cycles a call (a
  transpose and two rotations: 492).
- `aie::interleave_zip` of two 8-lane 32-bit vectors and `aie::concat`: 4 ops by value, 3 with `filter_even` /
  `filter_odd` after it on loaded vectors (one `T32_2x16_lo`, one `T16_16x2`: `al::zip8_halves`).
- `aie::transpose(v.grow_replicate<64>(), 8, 8)` of 8 bf16: 3 ops (`vextbcst.128` + `T16_8x8_lo / hi`), of 16 bf16 4
  x 16: 3; `grow_replicate<32>`, 4 x 8: one `vextbcstshfl.128` (Peano fuses it).
- `v.extract<P>(e).grow_replicate<N>()` (a 128-bit piece of a register, e > 0): the piece moved to the low lanes first
  (a `vshift` or `vmov`s of register halves) before its `vextbcst.128`; `al::bcst128` broadcasts it in place (IQ2's
  scale loop II 8 -> 6). Of 8 fp32 (a 256-bit half): a `vmov` and `T256_2x2_lo`, where `T256_2x2_hi` of `(x, x)` is
  one op (no gain in the GDN scan's setup, which keeps aie_api's form).
- `aie::filter_even` three times on 64 fp32 lanes: 4 shuffles.
- `aie::shuffle_up_fill` / `shuffle_down_fill(v, zeros, k)`: a zero `vbcst` + `vshift` (down: `shift_bytes(any, v, 64 +
  bytes)` needs no zeros); `aie::reverse`: 2 shuffles for bf16, 1 for fp32; `filter_even(shuffle_down(v, s))`: 2.
- `aie::concat` of 128-bit pieces: of two, one `vshuffle` (unless a piece is the low part of a wider register: two
  `vshift`); of more, a `vshift` per piece: 8 rows into 64 lanes 8 `vshift` (`al::concat`: 6 shuffles).

## Shorter forms (`shuffles.h`)

Op counts are mv-slot ops per call; where a loop is bound by its registers' reuse, a form that reads its source once
can win over a shorter one (`rep8` vs `rep8_t`; ParoQuant's 16-token `u0`: II 29 with `rep8_t`, 30 with `rep8`; on bf16
blocks 24 against 46), and a form that holds more registers can spill (`bcst128` in IQ1's scale prep: 231 -> 242
cycles; `rep4` in AWQ's decode scales: stack 128 -> 256 B, no cycles gained), so measure each site. The 8x8 transpose
of `rep4(v16)` (v's even lanes repeated 4 times, then its odd ones) takes 3 ops: `T16_2x32_lo` of `(x, x)`, then
`T16_16x4_lo / hi` (zips and `aie::transpose`: 5); AWQ's scale tables measured no faster with it.

| helper | replaces | ops |
|---|---|---|
| `concat`, `load_rows` (128-bit pieces) | `aie::concat` | 6 vs 8 per 64 lanes |
| `bcst128<N>(v, e)` | `v.extract<P>(e).grow_replicate<N>()` | 1 vs 2 - 3 |
| `rep8(v8)` (bf16), `rep8(v, e)` | transpose of `grow_replicate<64>`, zips | 2 vs 3 - 4 |
| `rep8(v8)` (fp32, into x registers) | `rep8_t`: `vextbcst.128` + `T32_8x4_lo / hi` per 32 lanes | 4 vs 6 |
| `rep4(v16)` | transpose of `grow_replicate<64>`, two zips | 2 vs 3 |
| `zip8_halves(a, b)` | `interleave_zip` + `concat` + `filter_even` / `filter_odd` | 2 vs 3 |
| `row8_reduce<true>` (64 bf16 lanes) | an `interleave_unzip` tree | 4 vs 39 |
| `row8_first(v64)` | `filter_even` three times | 3 vs 4 |
| `row8_max`, `row8_sum` | rotations of a whole register + per-row `vextbcst` / `vsel` | bf16: 8 vs 14 |
| `pair_sums(a, b)` (fp32 lane pairs summed) | a scalar loop over the pairs (soft-float, 71 spills); `::shuffle` with T32_16x2_lo / hi | 2 + an add; GemmQ's pairs epilogue 17087 -> 681 cycles a call (705 with `::shuffle`: more mode moves) |
