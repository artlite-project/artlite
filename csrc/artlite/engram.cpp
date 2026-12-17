// Qwen4's n-gram embeddings on the host (engram.h): the hash of a token window, the rows' gather.

#include "artlite/engram.h"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "artlite/dequant.h"
#include "artlite/error.h"
#include "platform.h"

namespace artlite {

void engram_rows(const EngramHash& h, const int32_t* window, size_t n, int32_t* rows) {
  const int ng = h.ngram, heads = h.heads();
  if (ng < 2 || h.per < 1 || h.mult.size() < size_t(ng) || h.offset.size() < size_t(heads) ||
      h.size.size() < size_t(heads))
    throw Error("engram_rows: a hash of " + std::to_string(ng) + "-grams needs its multipliers, offsets and sizes");
  std::vector<uint64_t> ctx(ng);
  for (size_t i = 0; i < n; i++) {
    const int32_t* at = window + (ng - 1) + i;  // (the position's token; at[-s] the one s back)
    ctx[0] = uint64_t(int64_t(at[0]));
    bool cut = false;
    for (int s = 1; s < ng; s++) {
      cut = cut || at[-s] < 0 || at[-s] == h.eos;
      ctx[s] = uint64_t(int64_t(cut ? h.eos : at[-s]));
    }
    uint64_t mixed = ctx[0] * h.mult[0];
    for (int g = 2; g <= ng; g++) {
      mixed ^= ctx[g - 1] * h.mult[g - 1];
      for (int k = 0; k < h.per; k++) {
        const int hd = (g - 2) * h.per + k;
        rows[i * heads + hd] = int32_t(mixed % h.size[hd] + h.offset[hd]);
      }
    }
  }
}

namespace {

constexpr size_t IQ4_NL_BYTES = 18;  // (a block of 32: d fp16, 16 bytes of codes, the low nibbles values 0 .. 15)
alignas(16) constexpr int8_t IQ4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// An IQ4_NL row's first cols values (cols / 32 blocks): d IQ4[q] (exact in fp32: an fp16 times an int8)
template <bool BF16>
void iq4_nl_row(const uint8_t* row, size_t cols, void* out) {
  const __m128i table = _mm_load_si128(reinterpret_cast<const __m128i*>(IQ4)), low = _mm_set1_epi8(0x0F);
  for (size_t b = 0; b < cols / 32; b++) {
    const uint8_t* p = row + b * IQ4_NL_BYTES;
    uint16_t dh;
    std::memcpy(&dh, p, 2);
    const __m512 d = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(dh))));  // (_cvtsh_ss: not in MSVC)
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2));
    const __m128i v0 = _mm_shuffle_epi8(table, _mm_and_si128(q, low));
    const __m128i v1 = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(q, 4), low));
    const __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v0)), d);
    const __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v1)), d);
    if constexpr (BF16) {
      uint16_t* o = static_cast<uint16_t*>(out) + b * 32;
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(o), std::bit_cast<__m256i>(_mm512_cvtneps_pbh(f0)));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(o + 16), std::bit_cast<__m256i>(_mm512_cvtneps_pbh(f1)));
    } else {
      float* o = static_cast<float*>(out) + b * 32;
      _mm512_storeu_ps(o, f0);
      _mm512_storeu_ps(o + 16, f1);
    }
  }
}

// fp32 -> bf16 bits rounded to nearest even (cols a multiple of 16)
void to_bf16(const float* x, size_t cols, uint16_t* out) {
  for (size_t k = 0; k < cols; k += 16)
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + k),
                        std::bit_cast<__m256i>(_mm512_cvtneps_pbh(_mm512_loadu_ps(x + k))));
}

}  // namespace

void engram_gather(std::string_view qtype, const uint8_t* table, size_t table_rows, size_t row_bytes, size_t cols,
                   const int32_t* rows, size_t n, void* out, bool bf16, unsigned threads) {
  const bool iq4 = qtype == "IQ4_NL";
  if (iq4 ? cols % 32 || cols / 32 * IQ4_NL_BYTES > row_bytes : !dequant_supported(qtype))
    throw Error("engram_gather: " + std::to_string(cols) + " values of " + std::string(qtype) + " rows of " +
                std::to_string(row_bytes) + " B");
  if (bf16 && cols % 16) throw Error("engram_gather: bf16 rows of " + std::to_string(cols) + " values (16 n)");
  for (size_t i = 0; i < n; i++)
    if (rows[i] < 0 || size_t(rows[i]) >= table_rows)
      throw Error("engram_gather: row " + std::to_string(rows[i]) + " of a table of " + std::to_string(table_rows));
  const size_t osize = bf16 ? 2 : 4;
  auto run = [&](size_t r0, size_t r1) {
    std::vector<float> f(iq4 ? 0 : cols);
    for (size_t r = r0; r < r1; r++) {
      const uint8_t* src = table + size_t(rows[r]) * row_bytes;
      uint8_t* dst = static_cast<uint8_t*>(out) + r * cols * osize;
      if (iq4) {
        bf16 ? iq4_nl_row<true>(src, cols, dst) : iq4_nl_row<false>(src, cols, dst);
        continue;
      }
      dequant_rows(qtype, src, 1, row_bytes, cols, bf16 ? f.data() : reinterpret_cast<float*>(dst));
      if (bf16) to_bf16(f.data(), cols, reinterpret_cast<uint16_t*>(dst));
    }
  };
  const size_t nt = std::min<size_t>(threads ? threads : (n + 511) / 512, std::max(1u, std::thread::hardware_concurrency()));
  if (nt <= 1) {
    run(0, n);
    return;
  }
  std::vector<std::thread> ts;
  for (size_t i = 1; i < nt; i++) ts.emplace_back(platform::unpinned(run), n * i / nt, n * (i + 1) / nt);
  run(0, n / nt);
  for (auto& t : ts) t.join();
}

}  // namespace artlite
