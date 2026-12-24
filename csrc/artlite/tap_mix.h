#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace artlite {

/// A drafter's taps of a chunk's rows (``tap_mix``): the last state ``x`` (bf16 words, [rows][H]), which is RMS-normed
/// (``eps``) and scaled by ``norm`` [H] on the way in, and the earlier taps' states ([rows][H] fp32 each).
struct Taps {
  const uint16_t* x;
  std::span<const float* const> states;
  const float* norm;
  float eps;
  size_t H;
};

/// The mixes of rows 0 .. n - 1 of ``taps`` into ``out`` ([L][pitch rows][H] bf16 words): mix l's row is
/// ``alpha[l][k]`` of the normed x, then plus ``alpha[l][j]`` of state j for j = 0 .. k - 1 (k states; alpha
/// [L][k + 1]), in fp32 and in that order, rounded to bf16 (to nearest even): numpy's arithmetic bit for bit (the
/// norm's sum is numpy's pairwise one). ``kept``: rows ``rows[r]`` of the states and of the normed x
/// ([rows][k + 1][H]).
/// The rows' whole lines go straight to DRAM (no flush before the NPU reads them); by ``threads`` threads (0: half
/// the hardware threads), one per 256 rows at least.
void tap_mix(const Taps& taps, const float* alpha, size_t L, size_t n, size_t pitch, uint16_t* out,
             std::span<const int64_t> rows, float* kept, unsigned threads);

}  // namespace artlite
