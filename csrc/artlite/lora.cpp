// LoRAs merged into bf16 matrices for bfp16 weights (lora.h). Items of kBand rows; in an item, per chunk of 64 columns the
// down matrices' chunk (packed: rank x 64 fp32, 32 KB at rank 128: L1) times 6 rows of the up matrices at a time, then
// the rows' blocks. Compiled with -march=znver5 (CMakeLists.txt).

#include "artlite/lora.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <format>
#include <new>
#include <thread>
#include <utility>
#include <vector>

#include "artlite/bfp16_simd.h"
#include "artlite/error.h"
#include "artlite/platform.h"

namespace artlite {

namespace {

constexpr int kChunk = 64;  // (columns)
constexpr int kTile = 6;    // (rows of a product: 24 accumulators)
constexpr int kBand = 96;   // (rows of an item)
constexpr float kWide = 2;  // (steps of a block's grid: a change that reaches them is rounded to the nearest)

/// d (N rows, kChunk) += scale up (N rows of ``rank``, ``rank`` apart) x (rank, kChunk).
template <int N>
void product(float* d, const float* up, const float* x, int64_t rank, float scale) {
  __m512 acc[N][4];
  for (auto& row : acc)
    for (auto& a : row) a = _mm512_setzero_ps();
  for (int64_t r = 0; r < rank; r++, x += kChunk) {
    const __m512 x0 = _mm512_load_ps(x), x1 = _mm512_load_ps(x + 16), x2 = _mm512_load_ps(x + 32),
                 x3 = _mm512_load_ps(x + 48);
#pragma GCC unroll 6
    for (int i = 0; i < N; i++) {
      const __m512 u = _mm512_set1_ps(up[i * rank + r]);
      acc[i][0] = _mm512_fmadd_ps(u, x0, acc[i][0]);
      acc[i][1] = _mm512_fmadd_ps(u, x1, acc[i][1]);
      acc[i][2] = _mm512_fmadd_ps(u, x2, acc[i][2]);
      acc[i][3] = _mm512_fmadd_ps(u, x3, acc[i][3]);
    }
  }
  const __m512 s = _mm512_set1_ps(scale);
  for (int i = 0; i < N; i++)
    for (int k = 0; k < 4; k++) {
      float* p = d + i * kChunk + 16 * k;
      _mm512_store_ps(p, _mm512_fmadd_ps(acc[i][k], s, _mm512_load_ps(p)));
    }
}

template <int... N>
constexpr auto products(std::integer_sequence<int, N...>) {
  return std::array{&product<N + 1>...};
}
constexpr auto kProducts = products(std::make_integer_sequence<int, kTile>());

/// Uniform fp32 in [0, 1) of 16 counters (a bijective mix of 32 bits, its top 23).
__m512 uniform(__m512i x) {
  x = _mm512_mullo_epi32(_mm512_xor_si512(x, _mm512_srli_epi32(x, 16)), _mm512_set1_epi32(0x7FEB352D));
  x = _mm512_mullo_epi32(_mm512_xor_si512(x, _mm512_srli_epi32(x, 15)), _mm512_set1_epi32(int32_t(0x846CA68Bu)));
  x = _mm512_xor_si512(x, _mm512_srli_epi32(x, 16));
  const __m512i one = _mm512_set1_epi32(0x3F800000);
  return _mm512_sub_ps(_mm512_castsi512_ps(_mm512_or_si512(_mm512_srli_epi32(x, 9), one)), _mm512_castsi512_ps(one));
}

__m512 floor_ps(__m512 x) { return _mm512_roundscale_ps(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC); }

/// Two blocks of 8 columns: w's 16 bf16 values and their change d -> the merged values as fp32 (bf16's).
__m512 merged(__m256i w, __m512 d, __m512 u) {
  const __m512 v = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(w), 16));
  alignas(16) uint8_t b[32];
  pack::bfp16_blocks(v, b, b + 16);
  int64_t m0, m1;
  std::memcpy(&m0, b + 1, 8);
  std::memcpy(&m1, b + 17, 8);
  __m512 m = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_set_epi64x(m1, m0)));
  // (a block's exponent: of a step of its mantissas; a block of zeros: from the change's maximum)
  auto exponent = [&](uint8_t e, __mmask16 lanes) {
    if (e) return float(e) - 133.0f;
    const float mx = _mm512_mask_reduce_max_ps(lanes, _mm512_abs_ps(d));
    return mx > 0 ? std::max(std::floor(std::log2(mx)), -120.0f) - 6.0f : -126.0f;
  };
  float e0 = exponent(b[0], 0x00FF), e1 = exponent(b[16], 0xFF00);
  auto lanes = [](float a0, float a1) {
    return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(a0)), _mm256_set1_ps(a1), 1);
  };
  __m512 e = lanes(e0, e1);
  const __m512 minus = _mm512_set1_ps(-0.0f), lim = _mm512_set1_ps(127.0f);
  auto blocks = [](__mmask16 any) {  // (the lanes of the blocks with a lane set)
    return static_cast<__mmask16>(((any & 0xFF) ? 0xFF : 0) | ((any & 0xFF00) ? 0xFF00 : 0));
  };
  // (a block whose change spans steps: w + change to the nearest)
  const __mmask16 wide = blocks(_mm512_cmp_ps_mask(_mm512_abs_ps(_mm512_scalef_ps(d, _mm512_xor_ps(e, minus))),
                                                   _mm512_set1_ps(kWide), _CMP_GE_OQ));
  d = _mm512_mask_add_ps(d, wide, d, _mm512_sub_ps(v, _mm512_scalef_ps(m, e)));
  u = _mm512_mask_mov_ps(u, wide, _mm512_set1_ps(0.5f));
  __m512 n = _mm512_add_ps(m, floor_ps(_mm512_add_ps(_mm512_scalef_ps(d, _mm512_xor_ps(e, minus)), u)));
  // (a sum past the range by more than the rounding's own step or two: the block again at the next exponents)
  for (int k = 0; k < 256; k++) {
    const __mmask16 over = _mm512_cmp_ps_mask(_mm512_abs_ps(n), _mm512_set1_ps(129.0f), _CMP_GT_OQ);
    if (!over) break;
    if (over & 0x00FF) e0 += 1;
    if (over & 0xFF00) e1 += 1;
    const __mmask16 raise = blocks(over);
    m = _mm512_mask_mul_ps(m, raise, m, _mm512_set1_ps(0.5f));
    e = lanes(e0, e1);
    const __m512 sum = _mm512_add_ps(m, _mm512_scalef_ps(d, _mm512_xor_ps(e, minus)));
    n = _mm512_mask_mov_ps(n, raise, floor_ps(_mm512_add_ps(sum, u)));
  }
  n = _mm512_max_ps(_mm512_min_ps(n, lim), _mm512_xor_ps(lim, minus));
  return _mm512_scalef_ps(n, e);
}

}  // namespace

void lora_merge(uint16_t* out, const uint16_t* w, int64_t R, int64_t C, const std::vector<LoraPair>& pairs, uint32_t seed,
                unsigned threads, const float* dense) {
  int64_t rank = 0;
  for (const LoraPair& p : pairs) {
    if (p.rank <= 0 || !p.up || !p.down) throw Error(std::format("lora_merge: a pair of rank {}", p.rank));
    rank = std::max(rank, p.rank);
  }
  if (R <= 0 || C <= 0 || C % 16) throw Error(std::format("lora_merge: a {} x {} matrix", R, C));
  const int64_t items = (R + kBand - 1) / kBand;
  std::atomic<int64_t> next{0};
  std::atomic<bool> failed{false};
  auto work = [&] {
    auto down = platform::aligned_buffer<float>(64, sizeof(float) * size_t(std::max<int64_t>(rank, 1)) * kChunk);
    auto change = platform::aligned_buffer<float>(64, sizeof(float) * kBand * kChunk);
    if (!down || !change) {
      failed = true;
      return;
    }
    for (int64_t item; (item = next.fetch_add(1)) < items;) {
      const int64_t r0 = item * kBand, rows = std::min<int64_t>(kBand, R - r0);
      for (int64_t c0 = 0; c0 < C; c0 += kChunk) {
        const int64_t cols = std::min<int64_t>(kChunk, C - c0);
        std::memset(change.get(), 0, sizeof(float) * size_t(rows) * kChunk);
        for (int64_t i = 0; dense && i < rows; i++)
          std::memcpy(change.get() + i * kChunk, dense + (r0 + i) * C + c0, sizeof(float) * size_t(cols));
        for (const LoraPair& p : pairs) {
          for (int64_t r = 0; r < p.rank; r++) {
            float* x = down.get() + r * kChunk;
            std::memcpy(x, p.down + r * C + c0, sizeof(float) * size_t(cols));
            std::fill(x + cols, x + kChunk, 0.0f);
          }
          for (int64_t i = 0; i < rows; i += kTile)
            kProducts[std::min<int64_t>(kTile, rows - i) - 1](change.get() + i * kChunk, p.up + (r0 + i) * p.rank,
                                                              down.get(), p.rank, p.scale);
        }
        for (int64_t i = 0; i < rows; i++) {
          const int64_t row = r0 + i;
          const uint32_t base = seed + uint32_t(row) * 0x9E3779B1u + uint32_t(c0) * 0x85EBCA77u;
          for (int64_t c = 0; c < cols; c += 16) {
            const __m512i at = _mm512_add_epi32(
                _mm512_set1_epi32(int32_t(base + uint32_t(c) * 0x85EBCA77u)),
                _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                                   _mm512_set1_epi32(int32_t(0x85EBCA77u))));
            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + row * C + c0 + c));
            const __m512 y = merged(x, _mm512_load_ps(change.get() + i * kChunk + c), uniform(at));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + row * C + c0 + c),
                                _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(y), 16)));
          }
        }
      }
    }
  };
  const unsigned want = threads ? threads : std::max(1u, std::thread::hardware_concurrency() / 2);
  const unsigned nt = static_cast<unsigned>(std::min<int64_t>(want, items));
  std::vector<std::thread> pool;
  for (unsigned t = 1; t < nt; t++) pool.emplace_back(platform::unpinned(work));
  work();
  for (auto& t : pool) t.join();
  if (failed) throw std::bad_alloc();
}

}  // namespace artlite
