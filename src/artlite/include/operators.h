// What every kernel includes: Peano's intrinsics (built in), the loop pragmas and the kernel helpers of namespace al, a header
// per subject. It is the precompiled header of each build. Everything is inline: a helper costs nothing unless a kernel calls it,
// and a fused ELF (one translation unit for all its operators) has one copy.
#pragma once

#include "arith.h"     // elementwise arithmetic, compares, bits, reductions
#include "attn.h"      // what the attention kernels share
#include "fp32.h"      // fp32 on the bf16 vector unit
#include "intmac.h"    // products put into the bits of an fp32
#include "lookup.h"    // parallel table lookups
#include "loops.h"     // pragmas
#include "mem.h"       // copies, pitched rows, banks, addresses
#include "panels.h"    // bfp16 panels: memory, streams, matrix products
#include "shuffles.h"  // lane permutations, rows of 8 reduced (row8_*), pair_sums, lanes_max
#include "vec.h"       // vectors, accumulators, masks: memory, pieces, conversions
