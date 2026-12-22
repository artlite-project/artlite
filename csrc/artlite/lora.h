#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace artlite {

/// A LoRA's pair for a matrix of R rows and C columns: the change scale up down, ``up`` (R, rank), ``down`` (rank, C)
/// fp32.
struct LoraPair {
  const float* up;
  const float* down;
  int64_t rank;
  float scale;
};

/// The bf16 matrix w (R, C) (C a multiple of 16) with LoRAs merged for bfp16ebs8 weights: per block of 8 columns of a
/// row bfp16(w) (``pack::bfp16_blocks``) plus the summed change, the pairs' and ``dense``'s (R, C) (null: none), in units
/// of the block's grid step, rounded up or down at random with the fraction as the probability (a hash of ``seed``, the
/// row and the column: the same result for any number of threads). out (R, C) bf16: values the packer keeps exactly, so
/// that the packed weights without the change are w's own (a mantissa of -128, which a second packing does not keep,
/// becomes -127). A LoRA's change is a small part of a grid step (MOSS-Image's 4-step LoRA: a twentieth), and bf16
/// weights often lie on bfp16's rounding ties: rounding w + change to the nearest would turn a tie either way by the
/// change's sign, which amplifies the change 2-10 times; the random rounding keeps its mean. A block whose change
/// reaches two steps has no such ties: w + change to the nearest, with 0.6 of the random rounding's error. A block whose
/// sums leave the mantissas' range is rounded the same way at the next exponent (sums barely past it are clamped),
/// a block of zeros takes the change alone. Threads: 0 = one per physical core. Throws Error for a geometry it does not
/// take.
void lora_merge(uint16_t* out, const uint16_t* w, int64_t R, int64_t C, const std::vector<LoraPair>& pairs, uint32_t seed,
                unsigned threads = 0, const float* dense = nullptr);

}  // namespace artlite
