#include "artlite/tap_mix.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

#include "artlite/memory.h"
#include "artlite/platform.h"

namespace artlite {
namespace {

// numpy's pairwise sum of n (a multiple of 8) floats: 8 running sums up to 128 elements, halves (of multiples of 8) past
// them
float pairwise(const float* a, size_t n) {
  if (n <= 128) {
    __m256 r = _mm256_loadu_ps(a);
    for (size_t i = 8; i < n; i += 8) r = _mm256_add_ps(r, _mm256_loadu_ps(a + i));
    alignas(32) float s[8];
    _mm256_store_ps(s, r);
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
  }
  const size_t half = n / 2 - n / 2 % 8;
  return pairwise(a, half) + pairwise(a + half, n - half);
}

// The low halves of 16 floats rounded to bf16 (to nearest even, subnormals as they are)
inline __m256i to_bf16(__m512 v) {
  const __m512i u = _mm512_castps_si512(v);
  const __m512i up = _mm512_add_epi32(_mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1)),
                                      _mm512_set1_epi32(0x7fff));
  return _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(u, up), 16));
}

// Rows t0 .. t1 - 1 (module header)
ARTLITE_STREAM_FN void mix_rows(const Taps& taps, const float* alpha, size_t L, size_t t0, size_t t1, size_t pitch,
                                uint16_t* out, std::span<const int64_t> rows, float* kept) {
  const size_t H = taps.H, k = taps.states.size();
  std::vector<float> fin(H), sq(H);
  std::vector<uint16_t> row(H);
  for (size_t t = t0; t < t1; t++) {
    const uint16_t* x = taps.x + t * H;
    for (size_t c = 0; c < H; c += 16) {
      const __m512 v = _mm512_castsi512_ps(
          _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + c))), 16));
      _mm512_storeu_ps(&fin[c], v);
      _mm512_storeu_ps(&sq[c], _mm512_mul_ps(v, v));
    }
    const __m512 s = _mm512_set1_ps(1.0f / std::sqrt(pairwise(sq.data(), H) / float(H) + taps.eps));
    for (size_t c = 0; c < H; c += 16)
      _mm512_storeu_ps(&fin[c], _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(&fin[c]), s),
                                              _mm512_loadu_ps(taps.norm + c)));
    for (size_t l = 0; l < L; l++) {
      const float* a = alpha + l * (k + 1);
      for (size_t c = 0; c < H; c += 16) {
        __m512 m = _mm512_mul_ps(_mm512_set1_ps(a[k]), _mm512_loadu_ps(&fin[c]));
        for (size_t j = 0; j < k; j++)
          m = _mm512_add_ps(m, _mm512_mul_ps(_mm512_set1_ps(a[j]), _mm512_loadu_ps(taps.states[j] + t * H + c)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(&row[c]), to_bf16(m));
      }
      memory::stream_copy(out + (l * pitch + t) * H, row.data(), 2 * H);
    }
    for (size_t r = 0; r < rows.size(); r++) {
      if (size_t(rows[r]) != t) continue;
      float* dst = kept + r * (k + 1) * H;
      for (size_t j = 0; j < k; j++) std::memcpy(dst + j * H, taps.states[j] + t * H, 4 * H);
      std::memcpy(dst + k * H, fin.data(), 4 * H);
    }
  }
  _mm_sfence();
}

}  // namespace

void tap_mix(const Taps& taps, const float* alpha, size_t L, size_t n, size_t pitch, uint16_t* out,
             std::span<const int64_t> rows, float* kept, unsigned threads) {
  const size_t want = threads ? threads : std::max(1u, std::thread::hardware_concurrency() / 2);
  const size_t nt = std::clamp<size_t>(n / 256, 1, want);
  std::vector<std::thread> pool;
  for (size_t i = 1; i < nt; i++)
    pool.emplace_back(platform::unpinned([&, i] {
      mix_rows(taps, alpha, L, n * i / nt, n * (i + 1) / nt, pitch, out, rows, kept);
    }));
  mix_rows(taps, alpha, L, 0, n / nt, pitch, out, rows, kept);
  for (auto& th : pool) th.join();
}

}  // namespace artlite
