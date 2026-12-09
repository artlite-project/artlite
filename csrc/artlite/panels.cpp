#include "artlite/panels.h"

#include <immintrin.h>

#include "artlite/bfp16_simd.h"

namespace artlite {

namespace {

/// fp32 -> its nearest bf16 value (ties to even), as fp32 (finite values: ml_dtypes' rounding, subnormals included)
__m512 round_bf16(__m512 v) {
  const __m512i b = _mm512_castps_si512(v);
  const __m512i odd = _mm512_and_si512(_mm512_srli_epi32(b, 16), _mm512_set1_epi32(1));
  const __m512i r = _mm512_add_epi32(b, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), odd));
  return _mm512_castsi512_ps(_mm512_and_si512(r, _mm512_set1_epi32(int32_t(0xFFFF0000u))));
}

}  // namespace

void dit_panels(const PanelRows& rows, uint8_t* out, size_t pitch, bool lo) {
  const int64_t T = rows.T, C = rows.C;
  const size_t lo_k = size_t(C) / 8 * 144;  // (the lo half's first k-step)
  // (channels first: a token's 16 channels gathered T apart; the tokens innermost, so each gather's lines serve 16)
  const __m512i idx = _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                                         _mm512_set1_epi32(int32_t(T)));
  for (int64_t c = 0; c < C; c += 16) {
    for (int64_t t = 0; t < T; t++) {
      __m512 v = rows.channels_first ? _mm512_i32gather_ps(idx, rows.x + c * T + t, 4)
                                     : _mm512_loadu_ps(rows.x + t * C + c);
      if (rows.bf16) v = round_bf16(v);
      uint8_t* b0 = out + size_t(t / 16) * pitch + size_t(c / 8) * 144 + size_t((t / 8) % 2) * 72 + size_t(t % 8) * 9;
      pack::bfp16_blocks(v, b0, b0 + 144);
      if (lo) pack::bfp16_blocks(_mm512_sub_ps(v, pack::bfp16_values(b0, b0 + 144)), b0 + lo_k, b0 + lo_k + 144);
    }
  }
}

void row_panels(const PanelRows& rows, uint8_t* out) {
  const int64_t T = rows.T, C = rows.C;
  const size_t group = size_t(C) / 8 * 72;  // (a token group's row of panels)
  for (int64_t t = 0; t < T; t++) {
    uint8_t* row = out + size_t(t / 8) * group + size_t(t % 8) * 9;
    for (int64_t c = 0; c < C; c += 16) {
      __m512 v = _mm512_loadu_ps(rows.x + t * C + c);
      if (rows.bf16) v = round_bf16(v);
      uint8_t* b0 = row + size_t(c / 8) * 72;
      pack::bfp16_blocks(v, b0, b0 + 72);
    }
  }
}

}  // namespace artlite
