#pragma once

#include <cstddef>
#include <cstdint>

namespace artlite {

/// Rows for ``dit_panels``: x's T tokens of C channels (C a multiple of 16), token t's channel c at x[t C + c] or
/// (channels_first) x[c T + t]; bf16: rounded to bf16 first (to nearest even; finite values).
struct PanelRows {
  const float* x;
  int64_t T, C;
  bool channels_first, bf16;
};

/// The DiT overlay GEMM's A panels (``artlite.dit.gemm.panels``) of rows into out: token t's blocks of 8 channels at
/// band t / 16, k-step c / 8, half (t / 8) % 2, row t % 8 ([band][C / 8][half 2][8][9 B] bfp16ebs8 blocks), a band
/// ``pitch`` bytes apart. With ``lo`` the panels of [x | x - bfp16(x)] (2 C channels: x's bfp16 values, then the
/// rest, which a GEMM over [W | W] sums back to nearly x). Only the T tokens' blocks are written (a band's other bytes
/// keep theirs).
void dit_panels(const PanelRows& rows, uint8_t* out, size_t pitch, bool lo);

/// The prefill GEMMs' A panels (``artlite.operators.bfp16.to_panels``: bit for bit) of rows (not channels_first) into
/// out: token t's blocks of 8 channels at [t / 8][C / 8][t % 8][9 B] (only the T tokens' blocks are written).
void row_panels(const PanelRows& rows, uint8_t* out);

}  // namespace artlite
