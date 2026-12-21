// The tile packers of ``artlite.formats`` (q4k.py, q5k.py, q6k.py, q6h.py, q4.py, q8.py, q2k.py, q3k.py, iq1.py, iq2.py,
// iq3.py, iq3s.py, iq4.py, nvfp4.py, q8h.py, bf16.py:
// ``pack``) on GGUF blocks (and F32 rows: BFP16 planes), with AVX-512 VBMI / GFNI for the K-quants' code planes. A
// super-block's 256 codes go out as words of 8 consecutive k (``formats.common._word_order``: [sb][s][i][j] = k 256 sb +
// 32 i + 8 s + j, two codes per byte, the lower k in the low nibble), so byte 32 s + 4 i + jj of a super-block's
// low-nibble planes holds codes 32 i + 8 s + 2 jj (+ 1); a word-major tile (Q4_K) takes them word by word, [i][s][row].
// Compiled with -march=znver5 (CMakeLists.txt).

#include "artlite/tile_pack.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <memory>
#include <unordered_map>

#include "artlite/bfp16_simd.h"
#include "artlite/error.h"
#include "artlite/memory.h"
#include "artlite/pack_run.h"
#include "artlite/platform.h"

namespace artlite {

namespace {

constexpr int64_t kItemRows = 2048;  // rows of a work item

alignas(64) const uint8_t kZeroRow[kMaxNsb * 1024] = {};  // a padding row's blocks (-1)

using Idx = std::array<uint8_t, 64>;
using pack::bfp16_blocks;
using pack::bfp16_values;

/// vpermi2b indices of a super-block's low-nibble planes (bytes 64 half .. 64 half + 63) from the nibble pairs of
/// its 128 code bytes (``nibble_pairs``: byte 2 m + h = nibble h of code bytes 2 m and 2 m + 1). Q4_K / Q5_K: code
/// 32 i + l is nibble i % 2 of byte 32 (i / 2) + l; Q6_K: nibble (i / 2) % 2 of byte 64 (i / 4) + 32 (i % 2) + l.
constexpr Idx low_planes(bool q6k, int half) {
  Idx idx{};
  for (int o = 0; o < 64; o++) {
    int b = 64 * half + o, s = b >> 5, i = (b >> 2) & 7, jj = b & 3;
    int byte = q6k ? 64 * (i >> 2) + 32 * (i & 1) + 8 * s + 2 * jj : 32 * (i >> 1) + 8 * s + 2 * jj;
    int nib = q6k ? (i >> 1) & 1 : i & 1;
    idx[o] = static_cast<uint8_t>(byte + nib);  // (2 m + h with m = byte / 2)
  }
  return idx;
}

constexpr Idx kQ4Lo = low_planes(false, 0), kQ4Hi = low_planes(false, 1);
constexpr Idx kQ6Lo = low_planes(true, 0), kQ6Hi = low_planes(true, 1);

/// The same of a Q4_0 / Q4_1 super-block's 8 blocks, their 16 code bytes each side by side (``q4_codes``): code 32 i + l
/// is nibble l / 16 of byte 16 i + l % 16.
constexpr Idx q4_planes(int half) {
  Idx idx{};
  for (int o = 0; o < 64; o++) {
    int b = 64 * half + o, s = b >> 5, i = (b >> 2) & 7, jj = b & 3, e = 8 * s + 2 * jj;
    idx[o] = static_cast<uint8_t>(16 * i + (e & 15) + (e >> 4));
  }
  return idx;
}

constexpr Idx kQ40Lo = q4_planes(0), kQ40Hi = q4_planes(1);

/// Q5_K's high-bit plane: byte 4 i + jj = bits i of qh[8 s + 2 jj] (s = 0 .. 3: the low nibble) and of
/// qh[8 s + 2 jj + 1] (the high one), a transposed 8 x 8 bit matrix per jj (GF2P8AFFINEQB with the identity as
/// data: result byte i bit k = matrix byte 7 - k bit i). kQ5Gather: the matrices (byte 7 - k of qword jj = row k
/// = qh[8 (k % 4) + 2 jj + k / 4]); kQ5Out: byte 4 i + jj <- byte 8 jj + i of the transposes.
constexpr Idx q5_gather() {
  Idx idx{};
  for (int jj = 0; jj < 4; jj++)
    for (int b = 0; b < 8; b++) {
      int k = 7 - b;
      idx[8 * jj + b] = static_cast<uint8_t>(8 * (k & 3) + 2 * jj + (k >> 2));
    }
  return idx;
}

constexpr Idx q5_out() {
  Idx idx{};
  for (int i = 0; i < 8; i++)
    for (int jj = 0; jj < 4; jj++) idx[4 * i + jj] = static_cast<uint8_t>(8 * jj + i);
  return idx;
}

constexpr Idx kQ5Gather = q5_gather(), kQ5Out = q5_out();

/// Q6_K's high-crumb planes h = 0, 1 (byte 32 h + 4 i + jj, i = 4 n + m): crumbs m of a = qh[32 n + 16 h + 2 jj],
/// b = a + 8 bytes, a' = a + 1 byte, b' = a + 9 bytes at bits 0, 2, 4, 6. Per (n, h, jj) a qword of the rows
/// [a a b b a' a' b' b'] transposed: byte 2 m + e bit 2 t + e = bit 2 m + e of input t, so byte m of the result =
/// (byte 2 m & 0x55) | (byte 2 m + 1 & 0xAA). kQ6Gather[n]: the matrices of qwords 4 h + jj (rows reversed, as
/// for Q5_K); kQ6Out: byte 32 h + 4 i + jj <- byte 64 n + 8 (4 h + jj) + 2 m of the combined transposes.
constexpr Idx q6_gather(int n) {
  constexpr int off[4] = {0, 8, 1, 9};
  Idx idx{};
  for (int q = 0; q < 8; q++)
    for (int b = 0; b < 8; b++) {
      int h = q >> 2, jj = q & 3, k = 7 - b;
      idx[8 * q + b] = static_cast<uint8_t>(32 * n + 16 * h + 2 * jj + off[k >> 1]);
    }
  return idx;
}

constexpr Idx q6_out() {
  Idx idx{};
  for (int h = 0; h < 2; h++)
    for (int i = 0; i < 8; i++)
      for (int jj = 0; jj < 4; jj++)
        idx[32 * h + 4 * i + jj] = static_cast<uint8_t>(64 * (i >> 2) + 8 * (4 * h + jj) + 2 * (i & 3));
  return idx;
}

constexpr Idx kQ6Gather0 = q6_gather(0), kQ6Gather1 = q6_gather(1), kQ6Out = q6_out();

inline __m512i load_idx(const Idx& idx) { return _mm512_loadu_si512(idx.data()); }

/// 64 code bytes -> per 16-bit lane m: byte 0 = the low nibbles of bytes 2 m, 2 m + 1 (low first), byte 1 = their
/// high nibbles (the middle nibbles of the lane swapped).
inline __m512i nibble_pairs(__m512i w) {
  const __m512i m_mid = _mm512_set1_epi16(0x00F0), m_keep = _mm512_set1_epi16(static_cast<short>(0xF00F));
  __m512i mid = _mm512_ternarylogic_epi64(m_mid, _mm512_srli_epi16(w, 4), _mm512_slli_epi16(w, 4), 0xCA);
  return _mm512_ternarylogic_epi64(m_keep, w, mid, 0xCA);  // (a ? b : c)
}

/// bf16 bits of an fp16 value (as fp32, rounded to nearest even), negated first with ``neg``, times ``scale`` (a
/// power of two: exact).
inline uint16_t bf16_of(const uint8_t* f16, bool neg = false, float scale = 1.0f) {
  uint16_t h;
  std::memcpy(&h, f16, 2);
  float f = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))) * scale;  // (_cvtsh_ss: not in MSVC)
  if (neg) f = -f;
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

inline void put16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }

/// The nibble pairs of four Q4_0-ordered blocks' 16 code bytes side by side (p: the first's, the next ``stride`` bytes
/// after; 16: one load).
inline __m512i q4_four(const uint8_t* p, int stride) {
  if (stride == 16) return nibble_pairs(_mm512_loadu_si512(p));
  __m512i x = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
  x = _mm512_inserti32x4(x, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + stride)), 1);
  x = _mm512_inserti32x4(x, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2 * stride)), 2);
  x = _mm512_inserti32x4(x, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 3 * stride)), 3);
  return nibble_pairs(x);
}

/// A Q4_0 / Q4_1 super-block's 128 tile code bytes (q: block 0's 16 code bytes, block i's stride i bytes after) -> c.
inline void q4_codes(uint8_t* c, const uint8_t* q, int stride) {
  const __m512i x0 = q4_four(q, stride), x1 = q4_four(q + 4 * stride, stride);
  _mm512_storeu_si512(c, _mm512_permutex2var_epi8(x0, load_idx(kQ40Lo), x1));
  _mm512_storeu_si512(c + 64, _mm512_permutex2var_epi8(x0, load_idx(kQ40Hi), x1));
}

/// The 6-bit scales and mins of a Q4_K / Q5_K super-block (its 12 scale bytes).
inline void scales_k(const uint8_t* s, uint8_t* sc, uint8_t* mn) {
  for (int j = 0; j < 4; j++) {
    sc[j] = s[j] & 63;
    mn[j] = s[j + 4] & 63;
    sc[j + 4] = (s[j + 8] & 0xF) | ((s[j] >> 6) << 4);
    mn[j + 4] = (s[j + 8] >> 4) | ((s[j + 4] >> 6) << 4);
  }
}

inline uint8_t nib(uint8_t lo, uint8_t hi) { return static_cast<uint8_t>((lo & 15) | (hi << 4)); }

/// Where a row's code words of a super-block's low-nibble planes go in a word-major slice [i 8][s 4][row R] (dwords from
/// the slice's start, less the row): word 16 half + 8 s' + i (step s = 2 half + s') -> (4 i + s) R.
inline __m512i word_major_index(int half, int R) {
  alignas(64) int32_t idx[16];
  for (int j = 0; j < 16; j++) idx[j] = (4 * (j & 7) + 2 * half + (j >> 3)) * R;
  return _mm512_load_si512(idx);
}

/// Q4_K (q4k.py, word-major [word][row] 4 bytes): the header words of a row's record [sl | ml | sh | mh | d | -dmin] (4
/// nsb words), then per super-block the code words [i 8][s 4][row].
void tile_q4k(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const __m512i lo = load_idx(kQ4Lo), hi = load_idx(kQ4Hi);
  const __m512i at0 = word_major_index(0, R), at1 = word_major_index(1, R);
  const int g = 8 * nsb, nw = 4 * nsb;
  uint32_t* hw = reinterpret_cast<uint32_t*>(t);
  uint32_t* codes = hw + size_t(nw) * R;
  for (int r = 0; r < R; r++) {
    uint8_t sc[8 * kMaxNsb], mn[8 * kMaxNsb];
    uint8_t h[16 * kMaxNsb];  // the row's record
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 144 * sb;
      scales_k(b + 4, sc + 8 * sb, mn + 8 * sb);
      put16(h + 12 * nsb + 2 * sb, bf16_of(b));
      put16(h + 14 * nsb + 2 * sb, bf16_of(b + 2, true));
      __m512i x0 = nibble_pairs(_mm512_loadu_si512(b + 16)), x1 = nibble_pairs(_mm512_loadu_si512(b + 80));
      uint32_t* c = codes + size_t(sb) * 32 * R + r;
      _mm512_i32scatter_epi32(c, at0, _mm512_permutex2var_epi8(x0, lo, x1), 4);
      _mm512_i32scatter_epi32(c, at1, _mm512_permutex2var_epi8(x0, hi, x1), 4);
    }
    for (int k = 0; k < g / 2; k++) {
      h[k] = nib(sc[2 * k], sc[2 * k + 1] & 15);
      h[4 * nsb + k] = nib(mn[2 * k], mn[2 * k + 1] & 15);
    }
    auto top = [&](const uint8_t* v, int k) { return static_cast<uint8_t>((v[k] >> 4) + 4 * (v[k + g / 2] >> 4)); };
    for (int k = 0; k < g / 4; k++) {
      h[8 * nsb + k] = nib(top(sc, 2 * k), top(sc, 2 * k + 1));
      h[10 * nsb + k] = nib(top(mn, 2 * k), top(mn, 2 * k + 1));
    }
    for (int w = 0; w < nw; w++) std::memcpy(hw + size_t(w) * R + r, h + 4 * w, 4);
  }
}

/// P4_128 (awq.py, Q4_K's tile): the header words of a row [s | B = -s z | V hi | V lo] (bf16 pairs, a word per
/// super-block each: 4 nsb words; V = s (8 - z) exact in fp32), then Q4_K's code words, from awq_rows' blocks.
void tile_p4(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const __m512i lo = load_idx(kQ4Lo), hi = load_idx(kQ4Hi);
  const __m512i at0 = word_major_index(0, R), at1 = word_major_index(1, R);
  const int nw = 4 * nsb;
  uint32_t* hw = reinterpret_cast<uint32_t*>(t);
  uint32_t* codes = hw + size_t(nw) * R;
  auto bf = [](float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
  };
  auto val = [](uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  for (int r = 0; r < R; r++) {
    uint16_t h[8 * kMaxNsb];  // the row's words: [s | B | V hi | V lo] x 2 nsb groups
    const int g = 2 * nsb;
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 144 * sb;
      for (int j = 0; j < 2; j++) {
        const uint16_t s = bf16_of(b + 2 * j);
        const float sv = val(s), z = float(b[4 + j]), v = sv * (8.0f - z);
        const uint16_t vh = bf(v);
        h[2 * sb + j] = s;
        h[g + 2 * sb + j] = bf(-sv * z);
        h[2 * g + 2 * sb + j] = vh;
        h[3 * g + 2 * sb + j] = bf(v - val(vh));
      }
      __m512i x0 = nibble_pairs(_mm512_loadu_si512(b + 16)), x1 = nibble_pairs(_mm512_loadu_si512(b + 80));
      uint32_t* c = codes + size_t(sb) * 32 * R + r;
      _mm512_i32scatter_epi32(c, at0, _mm512_permutex2var_epi8(x0, lo, x1), 4);
      _mm512_i32scatter_epi32(c, at1, _mm512_permutex2var_epi8(x0, hi, x1), 4);
    }
    for (int w = 0; w < nw; w++) std::memcpy(hw + size_t(w) * R + r, h + 2 * w, 4);
  }
}

/// Q5_K (q5k.py): [pair][row] 32-byte records [sc lo 2 x 4 | mn lo 2 x 4 | crumbs 2 x 4 | d 2 | -dmin 2], then
/// [sb][plane: 4 low-nibble planes, the high bits][row] 32 bytes.
void tile_q5k(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const __m512i lo = load_idx(kQ4Lo), hi = load_idx(kQ4Hi);
  const __m256i gather = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kQ5Gather.data()));
  const __m256i order = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kQ5Out.data()));
  const __m256i ident = _mm256_set1_epi64x(0x8040201008040201);
  uint8_t* codes = t + 16 * nsb * R;
  for (int r = 0; r < R; r++) {
    uint8_t sc[8 * kMaxNsb], mn[8 * kMaxNsb];
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 176 * sb;
      scales_k(b + 4, sc + 8 * sb, mn + 8 * sb);
      uint8_t* rec = t + (size_t(sb / 2) * R + r) * 32;
      put16(rec + 24 + 2 * (sb & 1), bf16_of(b));
      put16(rec + 28 + 2 * (sb & 1), bf16_of(b + 2, true));
      __m512i x0 = nibble_pairs(_mm512_loadu_si512(b + 48)), x1 = nibble_pairs(_mm512_loadu_si512(b + 112));
      __m512i p01 = _mm512_permutex2var_epi8(x0, lo, x1), p23 = _mm512_permutex2var_epi8(x0, hi, x1);
      auto plane = [&](int p) { return reinterpret_cast<__m256i*>(codes + ((size_t(sb) * 5 + p) * R + r) * 32); };
      _mm256_storeu_si256(plane(0), _mm512_castsi512_si256(p01));
      _mm256_storeu_si256(plane(1), _mm512_extracti64x4_epi64(p01, 1));
      _mm256_storeu_si256(plane(2), _mm512_castsi512_si256(p23));
      _mm256_storeu_si256(plane(3), _mm512_extracti64x4_epi64(p23, 1));
      __m256i m = _mm256_permutexvar_epi8(gather, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 16)));
      _mm256_storeu_si256(plane(4), _mm256_permutexvar_epi8(order, _mm256_gf2p8affine_epi64_epi8(ident, m, 0)));
    }
    for (int sb = 0; sb < nsb; sb++) {
      uint8_t* rec = t + (size_t(sb / 2) * R + r) * 32 + 4 * (sb & 1);
      const uint8_t *s = sc + 8 * sb, *n = mn + 8 * sb;
      for (int k = 0; k < 4; k++) {
        rec[k] = nib(s[2 * k], s[2 * k + 1] & 15);
        rec[8 + k] = nib(n[2 * k], n[2 * k + 1] & 15);
        rec[16 + k] = nib((s[2 * k] >> 4) | (n[2 * k] >> 4) << 2, (s[2 * k + 1] >> 4) | (n[2 * k + 1] >> 4) << 2);
      }
    }
  }
}

/// P5_128 (awq.py, Q5_K's tile): [pair][row] 32-byte records of the AWQ words [s (2 p) | s (2 p + 1) | B = -s z (..) |
/// V hi (..) | V lo (..)] (bf16 pairs; V = s (16 - z) exact in fp32), then Q5_K's code planes, from awq_rows' 176-byte
/// blocks (the codes at a Q5_K block's offsets: qh at 16, the nibbles at 48).
void tile_p5(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const __m512i lo = load_idx(kQ4Lo), hi = load_idx(kQ4Hi);
  const __m256i gather = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kQ5Gather.data()));
  const __m256i order = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kQ5Out.data()));
  const __m256i ident = _mm256_set1_epi64x(0x8040201008040201);
  uint8_t* codes = t + 16 * nsb * R;
  auto bf = [](float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
  };
  auto val = [](uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  for (int r = 0; r < R; r++) {
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 176 * sb;
      uint8_t* rec = t + (size_t(sb / 2) * R + r) * 32 + 4 * (sb & 1);  // (word 2 field + sb % 2)
      for (int j = 0; j < 2; j++) {
        const uint16_t s = bf16_of(b + 2 * j);
        const float sv = val(s), z = float(b[4 + j]), v = sv * (16.0f - z);
        const uint16_t vh = bf(v);
        put16(rec + 2 * j, s);
        put16(rec + 8 + 2 * j, bf(-sv * z));
        put16(rec + 16 + 2 * j, vh);
        put16(rec + 24 + 2 * j, bf(v - val(vh)));
      }
      __m512i x0 = nibble_pairs(_mm512_loadu_si512(b + 48)), x1 = nibble_pairs(_mm512_loadu_si512(b + 112));
      __m512i p01 = _mm512_permutex2var_epi8(x0, lo, x1), p23 = _mm512_permutex2var_epi8(x0, hi, x1);
      auto plane = [&](int p) { return reinterpret_cast<__m256i*>(codes + ((size_t(sb) * 5 + p) * R + r) * 32); };
      _mm256_storeu_si256(plane(0), _mm512_castsi512_si256(p01));
      _mm256_storeu_si256(plane(1), _mm512_extracti64x4_epi64(p01, 1));
      _mm256_storeu_si256(plane(2), _mm512_castsi512_si256(p23));
      _mm256_storeu_si256(plane(3), _mm512_extracti64x4_epi64(p23, 1));
      __m256i m = _mm256_permutexvar_epi8(gather, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 16)));
      _mm256_storeu_si256(plane(4), _mm256_permutexvar_epi8(order, _mm256_gf2p8affine_epi64_epi8(ident, m, 0)));
    }
  }
}

/// Q6_K (q6k.py): [row][sb] bf16 d (padded to 32 bytes), [pair][row] 32-byte scale planes ([sb % 2][h][i] = sc[2 i +
/// h]), then [half super-block 2 sb + h][plane: low-nibble planes s = 2 h, 2 h + 1, the high crumbs][row] 32 bytes.
void tile_q6k(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const __m512i lo = load_idx(kQ6Lo), hi = load_idx(kQ6Hi);
  const __m512i g0 = load_idx(kQ6Gather0), g1 = load_idx(kQ6Gather1), order = load_idx(kQ6Out);
  const __m512i ident = _mm512_set1_epi64(0x8040201008040201), even = _mm512_set1_epi16(0x0055);
  const size_t n_d = (2 * size_t(nsb) * R + 31) / 32 * 32;
  uint8_t* planes = t + n_d;
  uint8_t* halves = planes + 16 * nsb * R;
  for (int r = 0; r < R; r++) {
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 210 * sb;
      put16(t + 2 * (size_t(nsb) * r + sb), bf16_of(b + 208));
      __m512i x0 = nibble_pairs(_mm512_loadu_si512(b)), x1 = nibble_pairs(_mm512_loadu_si512(b + 64));
      __m512i p01 = _mm512_permutex2var_epi8(x0, lo, x1), p23 = _mm512_permutex2var_epi8(x0, hi, x1);
      auto plane = [&](int h, int p) {
        return reinterpret_cast<__m256i*>(halves + (((2 * size_t(sb) + h) * 3 + p) * R + r) * 32);
      };
      _mm256_storeu_si256(plane(0, 0), _mm512_castsi512_si256(p01));
      _mm256_storeu_si256(plane(0, 1), _mm512_extracti64x4_epi64(p01, 1));
      _mm256_storeu_si256(plane(1, 0), _mm512_castsi512_si256(p23));
      _mm256_storeu_si256(plane(1, 1), _mm512_extracti64x4_epi64(p23, 1));
      __m512i qh = _mm512_loadu_si512(b + 128);
      __m512i t0 = _mm512_gf2p8affine_epi64_epi8(ident, _mm512_permutexvar_epi8(g0, qh), 0);
      __m512i t1 = _mm512_gf2p8affine_epi64_epi8(ident, _mm512_permutexvar_epi8(g1, qh), 0);
      t0 = _mm512_ternarylogic_epi64(even, t0, _mm512_srli_epi16(t0, 8), 0xCA);
      t1 = _mm512_ternarylogic_epi64(even, t1, _mm512_srli_epi16(t1, 8), 0xCA);
      __m512i crumbs = _mm512_permutex2var_epi8(t0, order, t1);
      _mm256_storeu_si256(plane(0, 2), _mm512_castsi512_si256(crumbs));
      _mm256_storeu_si256(plane(1, 2), _mm512_extracti64x4_epi64(crumbs, 1));
    }
    for (int p = 0; p < nsb / 2; p++) {
      uint8_t* dst = planes + (size_t(p) * R + r) * 32;
      for (int e = 0; e < 2; e++) {
        const uint8_t* s = src[r] + 210 * (2 * p + e) + 192;
        for (int h = 0; h < 2; h++)
          for (int i = 0; i < 8; i++) dst[16 * e + 8 * h + i] = s[2 * i + h];
      }
    }
  }
}

/// Q4_0 (q4.py): per row [sb][group 8] bf16 d (16 nsb bytes), then [sb][row] 128 code bytes in word order: byte
/// 32 s + 4 i + jj holds codes 8 s + 2 jj (low nibble), + 1 of group i (a GGUF block's byte e holds codes e, e + 16).
void tile_q4_0(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  uint8_t* codes = t + 16 * nsb * R;
  for (int r = 0; r < R; r++) {
    uint8_t* h = t + 16 * nsb * r;
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 144 * sb;
      for (int i = 0; i < 8; i++) put16(h + 16 * sb + 2 * i, bf16_of(b + 18 * i));
      q4_codes(codes + (size_t(sb) * R + r) * 128, b + 2, 18);
    }
  }
}

/// Q8_0 (q8.py): per super-block and row group of 8 a sub-unit [codes | d [row 8][i] bf16] (2176 bytes), the codes as
/// the decode's MMUL panels [group i][step s][row 8][8 bytes] (codes 8 s .. 8 s + 7 of group i); a super-block's unit
/// holds its sub-units of the tile's row groups.
void tile_q8_0(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  for (int r = 0; r < R; r++)
    for (int sb = 0; sb < nsb; sb++) {
      uint8_t* su = t + 272 * (size_t(sb) * R + 8 * (r / 8));
      uint8_t* h = su + 2048 + 16 * (r % 8);
      for (int i = 0; i < 8; i++) {
        const uint8_t* b = src[r] + 272 * sb + 34 * i;
        put16(h + 2 * i, bf16_of(b));
        uint8_t* c = su + 256 * i + 8 * (r % 8);
        for (int s = 0; s < 4; s++) std::memcpy(c + 64 * s, b + 2 + 8 * s, 8);
      }
    }
}

/// Q8_0H (q8h.py: Q8_0's high plane in Q4_0's tile) from Q8_0 blocks: per row [sb][group 8] bf16 16 d, then [sb][row] 128
/// code bytes in Q4_0's word order (byte 32 s + 4 i + jj: codes 8 s + 2 jj (low nibble), + 1 of group i), code c = (q >>
/// 4) + 8 of the int8 q (its high nibble, (q as a byte >> 4) ^ 8).
void tile_q8_0h(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  alignas(64) int32_t lo[16], hi[16];  // (the word transposition [i][s] -> [s][i] of a super-block's 32 code words)
  for (int j = 0; j < 16; j++) {
    const int i = j % 8;
    lo[j] = i < 4 ? 4 * i + j / 8 : 16 + 4 * (i - 4) + j / 8;
    hi[j] = lo[j] + 2;
  }
  const __m512i plo = _mm512_load_si512(lo), phi = _mm512_load_si512(hi);
  const __m512i m4 = _mm512_set1_epi8(15), x8 = _mm512_set1_epi8(8), w16 = _mm512_set1_epi16(0x1001);
  uint8_t* codes = t + 16 * nsb * R;
  for (int r = 0; r < R; r++) {
    uint8_t* h = t + 16 * nsb * r;
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 272 * sb;
      __m256i y[4];  // (groups 2 u, 2 u + 1: their code bytes m = 16 i + 4 s + jj)
      for (int u = 0; u < 4; u++) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 68 * u + 2));
        const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 68 * u + 36));
        const __m512i x = _mm512_inserti64x4(_mm512_castsi256_si512(a), c, 1);
        const __m512i n = _mm512_xor_si512(_mm512_and_si512(_mm512_srli_epi16(x, 4), m4), x8);
        y[u] = _mm512_cvtepi16_epi8(_mm512_maddubs_epi16(n, w16));  // (n0 + 16 n1 per pair)
        put16(h + 16 * sb + 4 * u, bf16_of(b + 68 * u, false, 16.0f));
        put16(h + 16 * sb + 4 * u + 2, bf16_of(b + 68 * u + 34, false, 16.0f));
      }
      const __m512i z0 = _mm512_inserti64x4(_mm512_castsi256_si512(y[0]), y[1], 1);
      const __m512i z1 = _mm512_inserti64x4(_mm512_castsi256_si512(y[2]), y[3], 1);
      uint8_t* c = codes + (size_t(sb) * R + r) * 128;
      _mm512_storeu_si512(c, _mm512_permutex2var_epi32(z0, plo, z1));
      _mm512_storeu_si512(c + 64, _mm512_permutex2var_epi32(z0, phi, z1));
    }
  }
}

/// Q4_1 (q4.py): per row [sb][group 8] bf16 d, then m (16 nsb bytes each), then the codes as Q4_0's.
void tile_q4_1(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  uint8_t* m = t + 16 * nsb * R;
  uint8_t* codes = t + 32 * nsb * R;
  for (int r = 0; r < R; r++) {
    uint8_t* h = t + 16 * nsb * r;
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 160 * sb;
      for (int i = 0; i < 8; i++) {
        put16(h + 16 * sb + 2 * i, bf16_of(b + 20 * i));
        put16(m + 16 * nsb * r + 16 * sb + 2 * i, bf16_of(b + 20 * i + 2));
      }
      q4_codes(codes + (size_t(sb) * R + r) * 128, b + 4, 20);
    }
  }
}

/// Q4_1_64 (q4.py) from Q4_1 blocks in equal pairs (MLX's affine INT4 of groups of 64 stored as GGUF's Q4_1): per row
/// [sb][d of the 4 pairs | m of the 4 pairs] bf16 (16 nsb bytes), then the codes as Q4_0's. Throws on a pair of
/// unequal (d, m) or a d / m that bf16 does not hold exactly (the tile would change the weights).
void tile_q4_1_64(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  uint8_t* codes = t + 16 * nsb * R;
  for (int r = 0; r < R; r++) {
    uint8_t* h = t + 16 * nsb * r;
    for (int sb = 0; sb < nsb; sb++) {
      q4_codes(codes + (size_t(sb) * R + r) * 128, src[r] + 160 * sb + 4, 20);
      for (int p = 0; p < 4; p++) {
        const uint8_t* b = src[r] + 160 * sb + 40 * p;
        const uint16_t d = bf16_of(b), m = bf16_of(b + 2);
        auto exact = [](const uint8_t* f16, uint16_t v) {
          uint16_t x;
          std::memcpy(&x, f16, 2);
          const float f = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(x)));
          uint32_t u;
          std::memcpy(&u, &f, 4);
          return (u & 0xFFFF) == 0 && uint16_t(u >> 16) == v;
        };
        if (std::memcmp(b, b + 20, 4) || !exact(b, d) || !exact(b + 2, m))
          throw Error(std::format("Q4_1_64: row {} super-block {} blocks {}, {}: (d, m) not an equal pair exact in "
                                  "bf16 (not group-64 Q4_1)", r, sb, 2 * p, 2 * p + 1));
        put16(h + 16 * sb + 2 * p, d);
        put16(h + 16 * sb + 8 + 2 * p, m);
      }
    }
  }
}

/// The 2-bit code of element e of a Q2_K / Q3_K block's qs (element 128 n + 32 j + 16 h + l: bits 2 j of
/// qs[32 n + 16 h + l]).
inline uint32_t k23_code(const uint8_t* qs, int e) {
  const int n = e >> 7, j = (e >> 5) & 3, hl = e & 31;
  return (qs[32 * n + hl] >> (2 * j)) & 3;
}

/// A word of 8 nibbles, nibble b = v[b].
inline uint32_t nib_word(const uint32_t* v) {
  uint32_t w = 0;
  for (int b = 0; b < 8; b++) w |= (v[b] & 15) << (4 * b);
  return w;
}

/// Header words per row of Q2_K (q2k.py ``header_words``) and Q3_K (q3k.py's).
inline int q2k_header_words(int nsb) { return 5 * nsb; }
inline int q3k_header_words(int nsb) { return (7 * nsb + 1) / 2; }
/// IQ3_XXS: bytes of a super-block's unit (iq3.py ``Iq3Slot.unit``): the indices of 8-row panels, the sign / scale words
/// and d, padded to 16 bytes.
inline size_t iq3xxs_unit(int R) { return (512 * size_t((R + 7) / 8) + 34 * size_t(R) + 15) / 16 * 16; }

/// Q2_K (q2k.py, word-major [word][row] 4 bytes): header words [sb][sc h 0, sc h 1, mn h 0, mn h 1] (nibble s: sub-block
/// 8 h + s) | [sb] bf16 d | bf16 dmin << 16, then per super-block 16 code words, word j:
/// nibble b = c(16 j + b) + 4 c(16 j + 8 + b).
void tile_q2k(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const int nw = q2k_header_words(nsb);
  uint32_t* hw = reinterpret_cast<uint32_t*>(t);
  uint32_t* cw = hw + size_t(nw) * R;
  for (int r = 0; r < R; r++) {
    for (int w = 5 * nsb; w < nw; w++) hw[size_t(w) * R + r] = 0;
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 84 * sb;
      const uint8_t *sc = b, *qs = b + 16;
      for (int u = 0; u < 4; u++) {  // (sc | mn, h)
        uint32_t v[8];
        for (int s = 0; s < 8; s++) v[s] = u < 2 ? sc[8 * (u & 1) + s] & 15 : sc[8 * (u & 1) + s] >> 4;
        hw[size_t(4 * sb + u) * R + r] = nib_word(v);
      }
      hw[size_t(4 * nsb + sb) * R + r] = uint32_t(bf16_of(b + 80)) | (uint32_t(bf16_of(b + 82)) << 16);
      for (int j = 0; j < 16; j++) {
        uint32_t v[8];
        for (int bb = 0; bb < 8; bb++) v[bb] = k23_code(qs, 16 * j + bb) + 4 * k23_code(qs, 16 * j + 8 + bb);
        cw[(size_t(sb) * 16 + j) * R + r] = nib_word(v);
      }
    }
  }
}

/// Q6_KH (q6h.py: Q6_K's high plane in Q2_K's layout, from Q6_K blocks): header words [sb][4 words: the int8 scales of
/// sub-blocks 4 w .., a byte each] | [sb] bf16 (16 d), then per super-block 16 code words of the codes' top 2 bits
/// (a Q6_K block's qh: Q2_K's qs), word j: nibble b = c(16 j + b) + 4 c(16 j + 8 + b).
void tile_q6kh(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const int nw = q2k_header_words(nsb);
  uint32_t* hw = reinterpret_cast<uint32_t*>(t);
  uint32_t* cw = hw + size_t(nw) * R;
  for (int r = 0; r < R; r++) {
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 210 * sb;
      const uint8_t *qh = b + 128, *sc = b + 192;
      for (int u = 0; u < 4; u++) {
        uint32_t w;
        std::memcpy(&w, sc + 4 * u, 4);
        hw[size_t(4 * sb + u) * R + r] = w;
      }
      hw[size_t(4 * nsb + sb) * R + r] = bf16_of(b + 208, false, 16.0f);
      for (int j = 0; j < 16; j++) {
        uint32_t v[8];
        for (int bb = 0; bb < 8; bb++) v[bb] = k23_code(qh, 16 * j + bb) + 4 * k23_code(qh, 16 * j + 8 + bb);
        cw[(size_t(sb) * 16 + j) * R + r] = nib_word(v);
      }
    }
  }
}

/// Q2_0 (q20.py, word-major): header words [sb][2 words w: bf16 d of the 64-k blocks 2 w | 2 w + 1 << 16], then per
/// super-block 16 code words, word j: nibble b = c(16 j + b) + 4 c(16 j + 8 + b) (Q2_K's); a block's element e: bits
/// 2 (e % 4) of qs[e / 4].
void tile_q20(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  uint32_t* hw = reinterpret_cast<uint32_t*>(t);
  uint32_t* cw = hw + size_t(2 * nsb) * R;
  for (int r = 0; r < R; r++)
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 72 * sb;
      for (int w = 0; w < 2; w++)
        hw[size_t(2 * sb + w) * R + r] = uint32_t(bf16_of(b + 36 * w)) | (uint32_t(bf16_of(b + 36 * w + 18)) << 16);
      auto c = [&](int k) {  // (element k of the super-block)
        const uint8_t* qs = b + 18 * (k >> 6) + 2;
        return uint32_t(qs[(k & 63) >> 2] >> (2 * (k & 3))) & 3;
      };
      for (int j = 0; j < 16; j++) {
        uint32_t v[8];
        for (int bb = 0; bb < 8; bb++) v[bb] = c(16 * j + bb) + 4 * c(16 * j + 8 + bb);
        cw[(size_t(sb) * 16 + j) * R + r] = nib_word(v);
      }
    }
}

/// Q3_K (q3k.py, word-major): header words [sb][h 2] the low nibbles of u = sc + 32 of sub-blocks 8 h .. | [sb] the
/// high crumbs, nibble s = c(s) + 4 c(s + 8) | [sb pair] bf16 d of both, then per super-block
/// 24 code words, word 3 p + t (t < 3): nibble b = q(32 p + 8 t + b) + 8 (bit t of q(32 p + 24 + b)).
void tile_q3k(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const int nw = q3k_header_words(nsb);
  uint32_t* hw = reinterpret_cast<uint32_t*>(t);
  uint32_t* cw = hw + size_t(nw) * R;
  for (int r = 0; r < R; r++) {
    for (int w = 3 * nsb + nsb / 2; w < nw; w++) hw[size_t(w) * R + r] = 0;
    uint16_t d[kMaxNsb];
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 110 * sb;
      const uint8_t *hm = b, *qs = b + 32, *s = b + 96;
      d[sb] = bf16_of(b + 108);
      uint32_t u[16];  // the 6-bit scales: low nibbles of bytes 0 .. 7 then their high nibbles, the high crumbs of
                       // scale 4 k + i in bits 2 k of byte 8 + i
      for (int i = 0; i < 16; i++) u[i] = (i < 8 ? s[i] & 15 : s[i - 8] >> 4) | (((s[8 + (i & 3)] >> (2 * (i >> 2))) & 3) << 4);
      for (int h = 0; h < 2; h++) hw[size_t(2 * sb + h) * R + r] = nib_word(u + 8 * h);
      uint32_t c[8];
      for (int s2 = 0; s2 < 8; s2++) c[s2] = (u[s2] >> 4) + 4 * (u[s2 + 8] >> 4);
      hw[size_t(2 * nsb + sb) * R + r] = nib_word(c);
      auto q = [&](int e) {
        const int n = e >> 7, j = (e >> 5) & 3, hl = e & 31;
        return k23_code(qs, e) | (((hm[hl] >> (4 * n + j)) & 1) << 2);
      };
      for (int p = 0; p < 8; p++)
        for (int tt = 0; tt < 3; tt++) {
          uint32_t v[8];
          for (int bb = 0; bb < 8; bb++) v[bb] = q(32 * p + 8 * tt + bb) + 8 * ((q(32 * p + 24 + bb) >> tt) & 1);
          cw[(size_t(sb) * 24 + 3 * p + tt) * R + r] = nib_word(v);
        }
    }
    for (int pp = 0; pp < nsb / 2; pp++)
      hw[size_t(3 * nsb + pp) * R + r] = uint32_t(d[2 * pp]) | (uint32_t(d[2 * pp + 1]) << 16);
  }
}

/// IQ3_XXS (iq3.py): per super-block a unit of ``iq3xxs_unit`` bytes: the index bytes [32-k group i][panel pair h][8-k
/// panel l' 2][row group g][row 8][2] (the block's qs; rows past R stay zero), the sign / scale words [i][row]: byte l =
/// the prefix XOR of sign field l (bits 7 l .. 7 l + 6) | bit l of the scale (bits 28 ..) at bit 7, then d [row] bf16;
/// odd super-blocks' units in the reverse order of the three parts (the indices at the unit's end).
void tile_iq3xxs(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const int ng = (R + 7) / 8;  // (row groups)
  const size_t I = 512 * size_t(ng), S = 32 * size_t(R), U = iq3xxs_unit(R);
  for (int sb = 0; sb < nsb; sb++) {
    uint8_t* u = t + U * sb;
    uint8_t* ix = sb % 2 ? u + U - I : u;
    uint32_t* sw = reinterpret_cast<uint32_t*>(sb % 2 ? u + U - I - S : u + I);
    uint8_t* d = sb % 2 ? u : u + I + S;
    for (int r = 0; r < R; r++) {
      const uint8_t* b = src[r] + 98 * sb;
      put16(d + 2 * r, bf16_of(b));
      for (int i = 0; i < 8; i++) {
        for (int l = 0; l < 4; l++)
          std::memcpy(ix + ((((size_t(i) * 2 + l / 2) * 2 + l % 2) * ng + r / 8) * 8 + r % 8) * 2, b + 2 + 8 * i + 2 * l, 2);
        uint32_t w, o = 0;
        std::memcpy(&w, b + 66 + 4 * i, 4);
        for (int l = 0; l < 4; l++) {
          uint32_t c = (w >> (7 * l)) & 0x7F;
          c ^= c << 1;
          c ^= c << 2;
          c ^= c << 4;
          o |= ((c & 0x7F) | (((w >> (28 + l)) & 1) << 7)) << (8 * l);
        }
        sw[size_t(i) * R + r] = o;
      }
    }
  }
}

/// IQ3_S (iq3s.py): per super-block a unit of 2304 bytes (17 .. 20 rows): A, the index records [32-k group i][panel pair
/// h][panel l' 2] of 48 B (rows 0 .. 15 at 2 r, rows 16 .. at 32 + 2 (r - 16), row r's two indices j of panel l = 2 h + l':
/// qs[8 i + 2 l + j]; at 40 the 16-bit masks of the 9th bits per row group, bit 2 (r % 8) + j), then B, the sign records
/// [i][l 4] of 24 B (row r's byte signs[4 i + l] at r; at 20 slot 4 i + l of C: row r's 4 scale bytes in slot r, rows 2 s,
/// 2 s + 1's bf16 d in slot R + s).
constexpr size_t kIq3sUnit = 2304;

void tile_iq3s(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  for (int sb = 0; sb < nsb; sb++) {
    uint8_t* a = t + kIq3sUnit * sb;
    uint8_t* bs = a + 1536;
    uint16_t mask[8][4][3] = {};  // ([i][l][g])
    for (int r = 0; r < R; r++) {
      const uint8_t* b = src[r] + 110 * sb;
      const uint8_t *qs = b + 2, *qh = b + 66, *sg = b + 74, *sc = b + 106;
      const int g = r / 8, rr = r % 8, o = g < 2 ? 16 * g + 2 * rr : 32 + 2 * rr;
      for (int i = 0; i < 8; i++)
        for (int l = 0; l < 4; l++) {
          uint8_t* rec = a + 48 * (4 * i + l);
          for (int j = 0; j < 2; j++) {
            rec[o + j] = qs[8 * i + 2 * l + j];
            mask[i][l][g] |= uint16_t(((qh[i] >> (2 * l + j)) & 1) << (2 * rr + j));
          }
          bs[24 * (4 * i + l) + r] = sg[4 * i + l];
        }
      std::memcpy(bs + 24 * r + 20, sc, 4);
      put16(bs + 24 * (R + r / 2) + 20 + 2 * (r % 2), bf16_of(b));
    }
    for (int n = 0; n < 32; n++)
      for (int g = 0; g < 3; g++) put16(a + 48 * n + 40 + 2 * g, mask[n / 4][n % 4][g]);
  }
}

/// IQ2_XXS / IQ2_XS / IQ2_S (iq2.py): per super-block a unit of 2304 bytes (R <= 24 rows; rows past R zero): LO [p][r]
/// the grid indices' low bytes in panel order p = (4 i + l) 3 + g (row 8 g + r's 8-k block 4 i + l), SG [i][row 32][l]
/// the signs (XXS, XS: the prefix XOR of the 7-bit field, XXS with bit l of ls at bit 7; S: the 8 signs), SC [i][g 4][r]
/// the scales byte and HB [half 2][bit 2][word 12] the indices' bits 8 and 9 (XS, S: bit n of word m = entry 32 m + n
/// of the half's panels), D [row] bf16(d) / 2 (XXS) or / 8.
constexpr size_t kIq2Unit = 2304;
enum class Iq2 { XXS, XS, S };

inline uint8_t prefix_xor7(uint32_t f) {
  f &= 0x7F;
  f ^= f << 1;
  f ^= f << 2;
  f ^= f << 4;
  return static_cast<uint8_t>(f & 0x7F);
}

template <Iq2 F>
void tile_iq2(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  constexpr size_t bb = F == Iq2::XXS ? 66 : F == Iq2::XS ? 74 : 82;
  for (int sb = 0; sb < nsb; sb++) {
    uint8_t* u = t + kIq2Unit * sb;
    uint32_t hb[2][2][12] = {};
    for (int r = 0; r < R; r++) {
      const uint8_t* b = src[r] + bb * sb;
      const int g = r / 8, rr = r % 8;
      uint16_t d = bf16_of(b);  // (/ 2 or / 8: the exponent less 1 or 3; d a normal fp16 or zero)
      if (d & 0x7FFF) d = static_cast<uint16_t>(d - ((F == Iq2::XXS ? 1 : 3) << 7));
      put16(u + 2240 + 2 * r, d);
      for (int i = 0; i < 8; i++) {
        uint32_t w0 = 0, w1 = 0;  // (IQ2_XXS: the 32-group's index and sign / scale words)
        if constexpr (F == Iq2::XXS) {
          std::memcpy(&w0, b + 2 + 8 * i, 4);
          std::memcpy(&w1, b + 6 + 8 * i, 4);
        } else {
          u[1792 + 32 * i + r] = b[bb - 8 + i];
        }
        for (int l = 0; l < 4; l++) {
          const int e = 8 * ((4 * i + l) * 3 + g) + rr;  // (the entry in panel order)
          uint32_t idx;
          uint8_t s;
          if constexpr (F == Iq2::XXS) {
            idx = (w0 >> (8 * l)) & 0xFF;
            s = static_cast<uint8_t>(prefix_xor7(w1 >> (7 * l)) | (((w1 >> (28 + l)) & 1) << 7));
          } else if constexpr (F == Iq2::XS) {
            uint16_t q;
            std::memcpy(&q, b + 2 + 2 * (4 * i + l), 2);
            idx = q & 0x1FF;
            s = prefix_xor7(q >> 9);
          } else {
            idx = b[2 + 4 * i + l] | (((b[66 + i] >> (2 * l)) & 3u) << 8);
            s = b[34 + 4 * i + l];
          }
          u[e] = static_cast<uint8_t>(idx);
          u[768 + 128 * i + 4 * r + l] = s;
          if constexpr (F != Iq2::XXS) {
            const int q = e / 384, m = e % 384 / 32, n = e % 32;
            hb[q][0][m] |= ((idx >> 8) & 1) << n;
            hb[q][1][m] |= ((idx >> 9) & 1) << n;
          }
        }
      }
    }
    if constexpr (F != Iq2::XXS) std::memcpy(u + 2048, hb, sizeof hb);
  }
}

/// IQ1_S / IQ1_M (iq1.py): per super-block a unit of 2240 / 1856 bytes (R <= 32 rows; rows past R zero), entries in
/// panel order e = 128 i + 32 l + 8 g + r (row 8 g + r's 8-k block 4 i + l). IQ1_S: MK [e / 16][A 16 | B 16] the entries'
/// grid masks (``masks``: A | B << 8; rows past R: zero), SC [g][r][i' 4] the nibbles s | dneg << 3 of groups 2 i', 2 i' + 1, D [row] bf16(d);
/// IQ1_M: LO [e] the grid indices' low bytes, HB [q 2][bit 4][m 16] u32 (bit n of word (q, b, m) = bit 8 + b of the index
/// of entry 512 q + 32 m + n; b 3: the block's delta negative), SC [g][r][i 8] the halves' scales s0 | s1 << 4, D [row]
/// bf16 of the fp16 of the scale words' top nibbles.
template <bool M>
void tile_iq1(uint8_t* t, const uint8_t* const* src, const uint16_t* masks, int R, int nsb) {
  constexpr size_t bb = M ? 56 : 50, unit = M ? 1856 : 2240, kSC = M ? 1536 : 2048, kD = M ? 1792 : 2176;
  for (int sb = 0; sb < nsb; sb++) {
    uint8_t* u = t + unit * sb;
    uint32_t hb[2][4][16] = {};
    for (int r = 0; r < R; r++) {
      const uint8_t* b = src[r] + bb * sb;
      const int g = r / 8, rr = r % 8;
      uint16_t sw[4] = {};  // (IQ1_M: the scale words)
      if constexpr (M) {
        std::memcpy(sw, b + 48, 8);
        const uint16_t h = static_cast<uint16_t>((sw[0] >> 12) | ((sw[1] >> 8) & 0xF0) | ((sw[2] >> 4) & 0xF00) |
                                                 (sw[3] & 0xF000));
        uint8_t hh[2];
        std::memcpy(hh, &h, 2);
        put16(u + kD + 2 * r, bf16_of(hh));
      } else {
        put16(u + kD + 2 * r, bf16_of(b));
      }
      uint8_t nib = 0;  // (IQ1_S: group 2 i''s nibble, until group 2 i' + 1's)
      for (int i = 0; i < 8; i++) {
        uint16_t qh = 0;
        if constexpr (M) {
          const unsigned w = sw[i / 2] >> (6 * (i % 2));
          u[kSC + 64 * g + 8 * rr + i] = static_cast<uint8_t>((w & 7) | ((w >> 3) & 7) << 4);
        } else {
          std::memcpy(&qh, b + 34 + 2 * i, 2);
          const uint8_t n = static_cast<uint8_t>(((qh >> 12) & 7) | ((qh >> 15) << 3));
          if (i % 2)
            u[kSC + 32 * g + 4 * rr + i / 2] = static_cast<uint8_t>(nib | n << 4);
          else
            nib = n;
        }
        for (int l = 0; l < 4; l++) {
          const int e = 128 * i + 32 * l + 8 * g + rr;
          if constexpr (M) {
            const unsigned h = b[32 + 2 * i + l / 2] >> (4 * (l % 2));
            const uint32_t idx = b[4 * i + l] | ((h & 7u) << 8);
            u[e] = static_cast<uint8_t>(idx);
            const int q = e / 512, m = e % 512 / 32, n = e % 32;
            for (int k = 0; k < 3; k++) hb[q][k][m] |= ((idx >> (8 + k)) & 1) << n;
            hb[q][3][m] |= ((h >> 3) & 1u) << n;
          } else {
            const uint16_t k = masks[b[2 + 4 * i + l] | (((qh >> (3 * l)) & 7u) << 8)];
            u[32 * (e / 16) + e % 16] = static_cast<uint8_t>(k);
            u[32 * (e / 16) + 16 + e % 16] = static_cast<uint8_t>(k >> 8);
          }
        }
      }
    }
    if constexpr (M) std::memcpy(u + 1024, hb, sizeof hb);
  }
}

/// IQ4_NL / IQ4_XS (iq4.py): per super-block a unit: the codes [32-k group i][step s 4][row group][row 8][4 B] (byte b of
/// word (i, s) = codes 8 s + 2 b and 8 s + 2 b + 1 of group i, the lower k in the low nibble), then IQ4_NL: d [i][row]
/// bf16; IQ4_XS: the scales' low nibbles [i][row], their high crumbs [i' 4][row] (nibble = crumb i' | crumb i' + 4 << 2),
/// d [row] bf16 (nibbles in pairs per byte, the first low). A block's codes are Q4_0's (IQ4_XS: its 8 groups' 16 bytes
/// side by side), so a row's code words are ``q4_codes``' words, scattered word-major as Q4_K's; the scales' nibbles are
/// written a byte (two rows) at a time.
template <bool XS>
void tile_iq4(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  constexpr size_t B = XS ? 136 : 144;  // (a GGUF super-block's bytes)
  constexpr int stride = XS ? 16 : 18, q0 = XS ? 8 : 2;  // (group i's code bytes at q0 + stride i)
  const __m512i lo = load_idx(kQ40Lo), hi = load_idx(kQ40Hi);
  const __m512i at0 = word_major_index(0, R), at1 = word_major_index(1, R);
  const size_t U = B * size_t(R);
  for (int sb = 0; sb < nsb; sb++) {
    uint8_t* u = t + U * sb;
    uint32_t* c = reinterpret_cast<uint32_t*>(u);
    uint8_t* hd = u + 128 * size_t(R);
    for (int r = 0; r < R; r++) {
      const uint8_t* b = src[r] + B * sb;
      // (the row's next two super-blocks: without it the loads miss behind the microcoded scatters, a layer's slab
      // packs 30% slower)
      for (size_t o = 0; o < 2 * B; o += 64) _mm_prefetch(reinterpret_cast<const char*>(b + B + o), _MM_HINT_T0);
      const __m512i x0 = q4_four(b + q0, stride), x1 = q4_four(b + q0 + 4 * stride, stride);
      _mm512_i32scatter_epi32(c + r, at0, _mm512_permutex2var_epi8(x0, lo, x1), 4);
      _mm512_i32scatter_epi32(c + r, at1, _mm512_permutex2var_epi8(x0, hi, x1), 4);
      if constexpr (XS) {
        put16(hd + 6 * R + 2 * r, bf16_of(b));
      } else {
        for (int i = 0; i < 8; i++) put16(hd + 2 * (size_t(i) * R + r), bf16_of(b + 18 * i));
      }
    }
    if constexpr (XS) {
      for (int r = 0; r < R; r += 2) {  // (R is a multiple of 8: rows r, r + 1 share each byte)
        const uint8_t *b0 = src[r] + B * sb, *b1 = src[r + 1] + B * sb;
        uint32_t l0, l1;
        std::memcpy(&l0, b0 + 4, 4);
        std::memcpy(&l1, b1 + 4, 4);
        const uint32_t h0 = b0[2] | b0[3] << 8, h1 = b1[2] | b1[3] << 8;
        for (int i = 0; i < 8; i++) hd[(size_t(i) * R + r) / 2] = uint8_t((l0 >> 4 * i & 15) | (l1 >> 4 * i & 15) << 4);
        auto crumbs = [](uint32_t h, int i) { return (h >> 2 * i & 3) | (h >> (2 * i + 8) & 3) << 2; };
        for (int i = 0; i < 4; i++)
          hd[4 * size_t(R) + (size_t(i) * R + r) / 2] = uint8_t(crumbs(h0, i) | crumbs(h1, i) << 4);
      }
    }
  }
}

/// vpermi2b indices of an NVFP4 super-block's low-nibble planes (bytes 64 half .. 64 half + 63, the word order of
/// ``low_planes``) from the nibble pairs of its 4 blocks' 128 code bytes side by side: code 32 i + l is nibble (l / 8) % 2
/// of byte 16 i + 8 (l / 16) + l % 8 (per 16-k group 8 bytes: Q4_0's order), so codes 8 s + 2 jj, + 1 of group i are
/// nibble s % 2 of bytes 2 m, 2 m + 1, m = 8 i + 4 (s / 2) + jj.
constexpr Idx nvfp4_planes(int half) {
  Idx idx{};
  for (int o = 0; o < 64; o++) {
    int b = 64 * half + o, s = b >> 5, i = (b >> 2) & 7, jj = b & 3;
    idx[o] = static_cast<uint8_t>(2 * (8 * i + 4 * (s >> 1) + jj) + (s & 1));
  }
  return idx;
}

constexpr Idx kNvLo = nvfp4_planes(0), kNvHi = nvfp4_planes(1);

/// The scale code of each UE4M3 byte (nvfp4.py ``scale_codes``): 0 for a zero value (0x00, 0x7F: ggml's NaN, 0x80),
/// else (E + 11) 8 + f for the value d = 2^E (1 + f / 8) of ggml's ``ggml_ue4m3_to_fp32`` (half the UE4M3 value, bit 7
/// ignored).
constexpr std::array<uint8_t, 256> nvfp4_scale_codes() {
  std::array<uint8_t, 256> out{};
  for (int x = 0; x < 256; x++) {
    const int e = (x >> 3) & 15, m = x & 7;
    if (x == 0x7F || (e == 0 && m == 0)) continue;
    // (d = m 2^-10 for e 0: m = 1 -> 2^-10, m 2, 3 -> 2^-9 (1 + (m - 2) / 2), m 4 .. 7 -> 2^-8 (1 + (m - 4) / 4); else
    // d = 2^(e - 8) (1 + m / 8))
    int E, f;
    if (e > 0) {
      E = e - 8, f = m;
    } else if (m == 1) {
      E = -10, f = 0;
    } else if (m < 4) {
      E = -9, f = 4 * (m - 2);
    } else {
      E = -8, f = 2 * (m - 4);
    }
    out[x] = static_cast<uint8_t>((E + 11) * 8 + f);
  }
  return out;
}

constexpr std::array<uint8_t, 256> kNvScale = nvfp4_scale_codes();

/// NVFP4 (nvfp4.py: IQ4_NL's tile): per super-block a unit: the codes [32-k group i][step s 4][row R] words (byte b of
/// word (i, s) = codes 8 s + 2 b and 8 s + 2 b + 1 of group i, the lower k in the low nibble), then the scale codes
/// [16-k group j 16][row] (``kNvScale``). A GGUF block (64 k, 36 B): 4 UE4M3 scales, then per 16-k group 8 code bytes.
void tile_nvfp4(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const __m512i lo = load_idx(kNvLo), hi = load_idx(kNvHi);
  const __m512i at0 = word_major_index(0, R), at1 = word_major_index(1, R);
  const size_t U = 144 * size_t(R);
  auto codes2 = [](const uint8_t* b) {  // (two blocks' 32 code bytes side by side, as nibble pairs)
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 4));
    const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 40));
    return nibble_pairs(_mm512_inserti64x4(_mm512_castsi256_si512(a), c, 1));
  };
  for (int sb = 0; sb < nsb; sb++) {
    uint8_t* u = t + U * sb;
    uint32_t* c = reinterpret_cast<uint32_t*>(u);
    uint8_t* hd = u + 128 * size_t(R);
    for (int r = 0; r < R; r++) {
      const uint8_t* b = src[r] + 144 * sb;
      const __m512i x0 = codes2(b), x1 = codes2(b + 72);
      _mm512_i32scatter_epi32(c + r, at0, _mm512_permutex2var_epi8(x0, lo, x1), 4);
      _mm512_i32scatter_epi32(c + r, at1, _mm512_permutex2var_epi8(x0, hi, x1), 4);
      for (int j = 0; j < 16; j++) hd[size_t(j) * R + r] = kNvScale[b[36 * (j / 4) + j % 4]];
    }
  }
}

/// BFP16 (bf16.py) of BF16 or F16 rows: 8 rows of [k8][row][exp, 8 int8] blocks.
template <bool F16>
void tile_bfp16(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const int nk8 = 32 * nsb;
  for (int r = 0; r < R; r++)
    for (int k = 0; k < nk8; k += 2) {
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src[r] + 16 * k));
      const __m512 x = F16 ? _mm512_cvtph_ps(v) : _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
      bfp16_blocks(x, t + (size_t(k) * R + r) * 9, t + (size_t(k + 1) * R + r) * 9);
    }
}

/// BFP16 planes of F32 rows (bf16.py): row r's plane lo[r] (0: bfp16(w), 1: bfp16(w - plane 0); w - plane 0 is exact
/// in fp32).
void tile_bfp16_f32(uint8_t* t, const uint8_t* const* src, const uint8_t* lo, int R, int nsb) {
  const int nk8 = 32 * nsb;
  for (int r = 0; r < R; r++)
    for (int k = 0; k < nk8; k += 2) {
      uint8_t *b0 = t + (size_t(k) * R + r) * 9, *b1 = t + (size_t(k + 1) * R + r) * 9;
      const __m512 x = _mm512_loadu_ps(src[r] + 32 * k);
      bfp16_blocks(x, b0, b1);
      if (lo[r]) bfp16_blocks(_mm512_sub_ps(x, bfp16_values(b0, b1)), b0, b1);
    }
}

/// What a format's packer takes besides the rows: ``lo[r]`` (BFP16 of F32 rows only) the plane of row r; the IQ1_S grid's
/// masks (``PackOptions::iq1_masks``).
struct TileAux {
  const uint8_t* lo;
  const uint16_t* iq1_masks;
};

/// A format's packer on the tiles' rows: ``src[r]`` the GGUF blocks of row r's nsb super-blocks.
using TileFn = void (*)(uint8_t* tile, const uint8_t* const* src, const TileAux& aux, int R, int nsb);

template <void (*F)(uint8_t*, const uint8_t* const*, int, int)>
void plain(uint8_t* t, const uint8_t* const* src, const TileAux&, int R, int nsb) {
  F(t, src, R, nsb);
}

template <bool M>
void iq1(uint8_t* t, const uint8_t* const* src, const TileAux& aux, int R, int nsb) {
  tile_iq1<M>(t, src, aux.iq1_masks, R, nsb);
}

void bfp16_f32(uint8_t* t, const uint8_t* const* src, const TileAux& aux, int R, int nsb) {
  tile_bfp16_f32(t, src, aux.lo, R, nsb);
}

/// What every tile format is, in the order of ``TileFormat`` (checked below): the name its slot's tensors carry, the
/// GGUF row bytes per 256 columns (a super-block; BF16 / F16: 512, F32: 1024), whether its scales are those of
/// super-block pairs (nsb even; rows of whole pairs but a ``qt`` block's, whose tails are packed alone), whether it is
/// a BFP16 format (R is 8), the bytes a tile of R rows and nsb super-blocks uses (``~size_t(0)``: an R the format has
/// no tile for), and its packer.
struct FormatInfo {
  TileFormat fmt;
  std::string_view name;
  size_t block_bytes;
  bool pairs, bfp;
  size_t (*used_bytes)(int R, int nsb);
  TileFn pack;
};

constexpr FormatInfo kFormats[] = {
    {TileFormat::Q4_K, "Q4_K", 144, true, false, [](int R, int nsb) { return 144 * size_t(nsb) * R; }, plain<tile_q4k>},
    {TileFormat::Q5_K, "Q5_K", 176, true, false, [](int R, int nsb) { return 176 * size_t(nsb) * R; }, plain<tile_q5k>},
    {TileFormat::Q6_K, "Q6_K", 210, true, false,
     [](int R, int nsb) { return (2 * size_t(nsb) * R + 31) / 32 * 32 + 208 * size_t(nsb) * R; }, plain<tile_q6k>},
    {TileFormat::Q4_0, "Q4_0", 144, false, false, [](int R, int nsb) { return 144 * size_t(nsb) * R; }, plain<tile_q4_0>},
    {TileFormat::Q8_0, "Q8_0", 272, false, false, [](int R, int nsb) { return 272 * size_t(nsb) * R; }, plain<tile_q8_0>},
    {TileFormat::Q4_1, "Q4_1", 160, false, false, [](int R, int nsb) { return 160 * size_t(nsb) * R; }, plain<tile_q4_1>},
    {TileFormat::Q2_K, "Q2_K", 84, false, false,
     [](int R, int nsb) { return 4 * (q2k_header_words(nsb) + 16 * size_t(nsb)) * R; }, plain<tile_q2k>},
    {TileFormat::Q3_K, "Q3_K", 110, true, false,
     [](int R, int nsb) { return 4 * (q3k_header_words(nsb) + 24 * size_t(nsb)) * R; }, plain<tile_q3k>},
    {TileFormat::IQ3_XXS, "IQ3_XXS", 98, true, false, [](int R, int nsb) { return iq3xxs_unit(R) * size_t(nsb); },
     plain<tile_iq3xxs>},
    {TileFormat::IQ1_S, "IQ1_S", 50, false, false, [](int R, int nsb) { return R <= 32 ? 2240 * size_t(nsb) : ~size_t(0); },
     iq1<false>},
    {TileFormat::IQ1_M, "IQ1_M", 56, false, false, [](int R, int nsb) { return R <= 32 ? 1856 * size_t(nsb) : ~size_t(0); },
     iq1<true>},
    {TileFormat::IQ2_XXS, "IQ2_XXS", 66, false, false, [](int R, int nsb) { return R <= 24 ? kIq2Unit * nsb : ~size_t(0); },
     plain<tile_iq2<Iq2::XXS>>},
    {TileFormat::IQ2_XS, "IQ2_XS", 74, false, false, [](int R, int nsb) { return R <= 24 ? kIq2Unit * nsb : ~size_t(0); },
     plain<tile_iq2<Iq2::XS>>},
    {TileFormat::IQ2_S, "IQ2_S", 82, false, false, [](int R, int nsb) { return R <= 24 ? kIq2Unit * nsb : ~size_t(0); },
     plain<tile_iq2<Iq2::S>>},
    {TileFormat::IQ3_S, "IQ3_S", 110, false, false,
     [](int R, int nsb) { return R > 16 && R <= 20 ? kIq3sUnit * nsb : ~size_t(0); }, plain<tile_iq3s>},
    {TileFormat::IQ4_NL, "IQ4_NL", 144, false, false,
     [](int R, int nsb) { return R % 8 ? ~size_t(0) : 144 * size_t(nsb) * R; }, plain<tile_iq4<false>>},
    {TileFormat::IQ4_XS, "IQ4_XS", 136, false, false,
     [](int R, int nsb) { return R % 8 ? ~size_t(0) : 136 * size_t(nsb) * R; }, plain<tile_iq4<true>>},
    {TileFormat::Q6_KH, "Q6_KH", 210, false, false,
     [](int R, int nsb) { return 4 * (q2k_header_words(nsb) + 16 * size_t(nsb)) * R; }, plain<tile_q6kh>},
    {TileFormat::Q4_1_64, "Q4_1_64", 160, false, false, [](int R, int nsb) { return 144 * size_t(nsb) * R; },
     plain<tile_q4_1_64>},
    {TileFormat::P4_128, "P4_128", 144, true, false, [](int R, int nsb) { return R % 8 ? ~size_t(0) : 144 * size_t(nsb) * R; },
     plain<tile_p4>},
    {TileFormat::P5_128, "P5_128", 176, true, false, [](int R, int nsb) { return 176 * size_t(nsb) * R; }, plain<tile_p5>},
    {TileFormat::NVFP4, "NVFP4", 144, false, false,
     [](int R, int nsb) { return R % 8 ? ~size_t(0) : 144 * size_t(nsb) * R; }, plain<tile_nvfp4>},
    {TileFormat::Q8_0H, "Q8_0H", 272, false, false, [](int R, int nsb) { return 144 * size_t(nsb) * R; }, plain<tile_q8_0h>},
    {TileFormat::Q2_0, "Q2_0", 72, false, false, [](int R, int nsb) { return 72 * size_t(nsb) * R; }, plain<tile_q20>},
    {TileFormat::BFP16_BF16, "BFP16/BF16", 512, false, true, [](int R, int nsb) { return 288 * size_t(nsb) * R; },
     plain<tile_bfp16<false>>},
    {TileFormat::BFP16_F16, "BFP16/F16", 512, false, true, [](int R, int nsb) { return 288 * size_t(nsb) * R; },
     plain<tile_bfp16<true>>},
    {TileFormat::BFP16_F32, "BFP16/F32", 1024, false, true, [](int R, int nsb) { return 288 * size_t(nsb) * R; },
     bfp16_f32},
};

constexpr bool formats_in_enum_order() {
  for (size_t i = 0; i < std::size(kFormats); i++)
    if (kFormats[i].fmt != static_cast<TileFormat>(i)) return false;
  return true;
}
static_assert(formats_in_enum_order() && kFormats[std::size(kFormats) - 1].fmt == TileFormat::BFP16_F32,
              "kFormats lists every TileFormat, in the enum's order");

const FormatInfo& info(TileFormat f) { return kFormats[static_cast<size_t>(f)]; }

struct Item {
  int block, col;
  int64_t t0, nt;  // row tiles
};

}  // namespace

TileFormat tile_format(std::string_view name) {
  for (const FormatInfo& f : kFormats)
    if (f.name == name) return f.fmt;
  throw Error(std::format("pack_tiles: no native packer for {}", name));
}

size_t block_bytes(TileFormat f) { return info(f).block_bytes; }

size_t used_bytes(TileFormat f, int R, int nsb) { return info(f).used_bytes(R, nsb); }

void pack_tiles(uint8_t* out, size_t out_size, const std::vector<PackBlock>& blocks, const PackOptions& opt) {
  // checks, the work items, the tensors in order of first use
  pack::Items run;
  std::unordered_map<const uint8_t*, uint32_t> tensor_of;
  std::vector<std::vector<uint32_t>> block_tensors(blocks.size());
  std::vector<Item> items;
  size_t max_S = 64;
  auto file_of = [&](const uint8_t* data) {  // (the mapping that holds a tensor's first byte; -1: memory)
    for (size_t f = 0; f < opt.files.size(); f++)
      if (data >= opt.files[f].map && data < opt.files[f].map + opt.files[f].size) return static_cast<int>(f);
    return -1;
  };
  for (size_t bi = 0; bi < blocks.size(); bi++) {
    const PackBlock& b = blocks[bi];
    const FormatInfo& fi = info(b.fmt);
    const size_t row_bytes = size_t(b.row_sb) * fi.block_bytes;
    const size_t stride = b.k_bytes ? b.row_stride : row_bytes;  // (a tensor row's bytes)
    const bool pairs = fi.pairs, bfp = fi.bfp, f32 = b.fmt == TileFormat::BFP16_F32;
    const int64_t tile_rows = int64_t(b.R) * b.G;  // (entries of rows per row tile)
    // (tiles of a column block, of this block: by index from tile0; a pair's 2 n_kc - 1 tiles, a single's n_kc)
    const size_t col_tiles = b.tile0 >= 0 ? size_t(b.col_tiles) : size_t(b.n_rt) * b.n_kc;
    const int64_t nrt = tile_rows > 0 ? b.n / tile_rows : 0;
    const int qg = b.qt > 0 ? b.nsb / b.qt : 1;  // (qt: row tiles per group)
    const int64_t block_tiles = b.pair ? nrt / 2 * (2 * b.n_kc - 1) + nrt % 2 * b.n_kc
                                : b.qt ? nrt * (b.n_kc - 1) + (nrt + qg - 1) / qg : nrt * b.n_kc;
    const size_t gb = b.G > 1 ? size_t(b.nsb) * fi.block_bytes / b.G : row_bytes;  // (G: a row's bytes of a tile row)
    if (b.R <= 0 || b.G <= 0 || b.nsb <= 0 || b.nsb > kMaxNsb || (b.nsb % 2 && pairs) || b.n % tile_rows ||
        tile_rows > 256 || (b.fmt == TileFormat::Q8_0 && b.R % 8) || (bfp && b.R != 8) || b.n_kc <= 0 ||
        b.kc_group <= 0 || b.n_kc % b.kc_group || fi.used_bytes(b.R, b.nsb) > b.S || b.row_sb <= 0 ||
        b.row_sb > b.n_kc * b.nsb || (b.row_sb % 2 && pairs && b.G == 1 && !b.qt) ||
        (b.G > 1 && (b.n_kc != 1 || size_t(b.nsb) * fi.block_bytes % b.G || (b.k_bytes ? b.k_bytes : row_bytes) > gb ||
                     f32)) ||
        b.col_stride < col_tiles * b.S || b.rt0 < 0 || b.rt0 + b.n / tile_rows > b.n_rt ||
        b.offset + (b.cols - 1) * b.col_stride + col_tiles * b.S > out_size ||
        (b.tile0 >= 0 && (b.kc_group != b.n_kc || b.G > 1 || b.tile0 + block_tiles > b.col_tiles)) ||
        (b.pair && (b.tile0 < 0 || b.n_kc < 2 || b.nsb % 2 || b.row_sb != (2 * b.n_kc - 1) * b.nsb / 2 || f32)) ||
        (b.qt && (b.qt < 0 || b.tile0 < 0 || b.pair || b.G > 1 || b.k_bytes || b.n_kc < 2 || b.nsb % b.qt ||
                  b.row_sb != (b.n_kc - 1) * b.nsb + b.qt)) ||
        (b.k_bytes && (b.k_bytes > row_bytes || b.k0 + b.k_bytes > b.row_stride || b.pair || f32)))
      throw Error(std::format("pack_tiles: block {}: inconsistent geometry (R {}, G {}, S {}, nsb {}, row_sb {}, n {}, "
                              "n_kc {} / {}, row tiles {} + {} of {}, {} B at {} of {})", bi, b.R, b.G, b.S, b.nsb,
                              b.row_sb, b.n, b.n_kc, b.kc_group, b.rt0, b.n / tile_rows, b.n_rt,
                              b.cols * b.col_stride, b.offset, out_size));
    if (b.fmt == TileFormat::IQ1_S && !opt.iq1_masks)
      throw Error(std::format("pack_tiles: block {}: IQ1_S tiles need the grid's masks (iq1_masks)", bi));
    int64_t total = 0;
    for (auto [data, rows] : b.tensors) {
      total += rows;
      auto [it, added] = tensor_of.try_emplace(data, static_cast<uint32_t>(run.tensors.size()));
      if (added) run.tensors.push_back({data, 0, file_of(data)});
      pack::Tensor& x = run.tensors[it->second];  // (the bytes any block reads of it)
      x.bytes = std::max(x.bytes, size_t(rows) * stride);
      block_tensors[bi].push_back(it->second);
    }
    const int64_t indices = f32 ? 2 * total : total;  // (F32: two planes per row)
    for (int64_t i = 0; i < b.cols * b.n; i++)
      if (b.rows[i] < -1 || b.rows[i] >= indices)
        throw Error(std::format("pack_tiles: block {}: row {} of {} stacked rows", bi, b.rows[i], indices));
    max_S = std::max(max_S, b.S);
    // (a pair's row tiles in one item: its tail tile packs both)
    const int64_t q = (opt.item_rows > 0 ? opt.item_rows : kItemRows) / tile_rows;
    const int64_t step = b.pair ? std::max<int64_t>(2, q / 2 * 2) : b.qt ? std::max<int64_t>(qg, q / qg * qg)
                                                                         : std::max<int64_t>(1, q), tiles = b.n / tile_rows;
    for (int c = 0; c < b.cols; c++)
      for (int64_t t0 = 0; t0 < tiles; t0 += step) {
        items.push_back({static_cast<int>(bi), c, t0, std::min(step, tiles - t0)});
        run.add(block_tensors[bi], size_t(items.back().nt) * tile_rows * stride);
      }
  }

  pack::Views views(run, opt.files);
  std::vector<std::vector<const uint8_t*>> rows_of(blocks.size());  // (per block its tensors' bytes: the views')
  for (size_t bi = 0; bi < blocks.size(); bi++)
    for (uint32_t t : block_tensors[bi]) rows_of[bi].push_back(run.tensors[t].data);
  pack::run_items(run, views, opt.threads, [&] {
    auto tile = std::shared_ptr<uint8_t>(platform::aligned_buffer<uint8_t>(64, (max_S + 63) / 64 * 64).release(),
                                         platform::AlignedFree{});
    if (!tile) throw std::bad_alloc();
    auto part = std::make_shared<std::vector<uint8_t>>();  // (the rows of a chunk past a row's end: its super-blocks,
                                                           // then zero ones)
    return std::function<void(size_t)>([&, tile, part](size_t k) {
      const uint8_t* src[256];
      const uint8_t* base[256];
      uint8_t lo[256];
      const Item& it = items[k];
      const PackBlock& b = blocks[it.block];
      const bool f32 = b.fmt == TileFormat::BFP16_F32;
      const int tile_rows = b.R * b.G;
      const FormatInfo& fi = info(b.fmt);
      const size_t bb = fi.block_bytes, row_bytes = size_t(b.row_sb) * bb;
      const size_t stride = b.k_bytes ? b.row_stride : row_bytes, k0 = b.k_bytes ? b.k0 : 0;
      const size_t kb = b.k_bytes ? b.k_bytes : row_bytes;  // (a row's bytes of the tensor's; zero bytes past them)
      std::memset(tile.get(), 0, b.S);  // (the padding stays zero: every tile writes the same bytes)
      uint8_t* col = out + b.offset + it.col * b.col_stride;
      const int64_t tiles = b.n / tile_rows;
      auto row_bases = [&](int64_t rt, const uint8_t** out_base, uint8_t* out_lo) {  // (row tile rt's rows)
        const int64_t* rows = b.rows + it.col * b.n + rt * tile_rows;
        for (int r = 0; r < tile_rows; r++) {
          out_base[r] = nullptr;
          int64_t i = rt < tiles ? rows[r] : -1;
          out_lo[r] = f32 && i >= 0 ? i & 1 : 0;
          if (f32 && i >= 0) i >>= 1;
          for (size_t t = 0; t < b.tensors.size() && i >= 0; t++) {
            const int64_t n = b.tensors[t].second;
            if (i < n) {
              out_base[r] = rows_of[it.block][t] + i * stride + k0;
              break;
            }
            i -= n;
          }
        }
      };
      const uint8_t* base2[256];  // (pair: the other row tile's rows, for the tail tile)
      uint8_t lo2[256];
      const int qg = b.qt ? b.nsb / b.qt : 1;
      for (int64_t rt = it.t0; rt < it.t0 + it.nt; rt++) {
        row_bases(rt, base, lo);
        const int odd = b.pair ? int(rt % 2) : 0;
        if (b.qt && rt % qg == 0) {  // (the group's tail tile: per tile row its row tiles' last qt super-blocks)
          const int64_t m = std::min<int64_t>(qg, tiles - rt);
          const size_t ts = size_t(b.qt) * bb, at = size_t(b.n_kc - 1) * b.nsb * bb;
          if (part->size() < size_t(b.R) * b.nsb * bb) part->assign(size_t(b.R) * b.nsb * bb, 0);
          for (int r = 0; r < b.R; r++) std::memset(part->data() + size_t(r) * b.nsb * bb, 0, size_t(b.nsb) * bb);
          uint8_t tlo[256] = {};
          for (int64_t j = 0; j < m; j++) {
            row_bases(rt + j, base2, lo2);
            for (int r = 0; r < b.R; r++) {
              if (!base2[r]) continue;
              std::memcpy(part->data() + size_t(r) * b.nsb * bb + j * ts, base2[r] + at, ts);
              tlo[r] = lo2[r];  // (F32 planes: a tile row's plane is the same in every row tile of the group)
            }
          }
          for (int r = 0; r < b.R; r++) src[r] = part->data() + size_t(r) * b.nsb * bb;
          fi.pack(tile.get(), src, TileAux{tlo, opt.iq1_masks}, b.R, b.nsb);
          memory::stream_copy(col + (b.tile0 + rt / qg * (qg * (b.n_kc - 1) + 1) + m * (b.n_kc - 1)) * b.S, tile.get(), b.S);
        }
        for (int kc = 0; kc < b.n_kc - (b.qt ? 1 : 0); kc++) {
          const size_t at = size_t(kc) * b.nsb * bb;  // (the chunk's first byte in a row)
          const bool tail = b.pair && kc == b.n_kc - 1;
          if (tail && odd) continue;  // (the pair's tail tile: its first row tile's)
          if (tail) {  // [this row tile's last nsb / 2 super-blocks | the next one's] per tile row
            row_bases(rt + 1, base2, lo2);
            const int h = b.nsb / 2;
            if (part->size() < size_t(b.R) * b.nsb * bb) part->assign(size_t(b.R) * b.nsb * bb, 0);
            for (int r = 0; r < b.R; r++) {
              uint8_t* p = part->data() + size_t(r) * b.nsb * bb;
              std::memcpy(p, base[r] ? base[r] + at : kZeroRow, h * bb);
              std::memcpy(p + h * bb, base2[r] ? base2[r] + at : kZeroRow, h * bb);
              src[r] = p;
            }
            fi.pack(tile.get(), src, TileAux{lo, opt.iq1_masks}, b.R, b.nsb);
            memory::stream_copy(col + (b.tile0 + rt / 2 * (2 * b.n_kc - 1) + kc) * b.S, tile.get(), b.S);
            continue;
          }
          // (the chunk's bytes of a row: its super-blocks, a slice's last part of one)
          const size_t have = std::min(kb - std::min(kb, at), size_t(b.nsb) * bb);
          if ((have < b.nsb * bb || b.G > 1) && part->size() < size_t(b.R) * b.nsb * bb)
            part->assign(size_t(b.R) * b.nsb * bb, 0);
          for (int r = 0; r < b.R; r++) {
            if (b.G > 1) {  // (a tile row of G rows of nsb / G super-blocks)
              uint8_t* p = part->data() + size_t(r) * b.nsb * bb;
              const size_t gb = size_t(b.nsb) * bb / b.G;
              for (int j = 0; j < b.G; j++) {
                std::memcpy(p + j * gb, base[b.G * r + j] ? base[b.G * r + j] : kZeroRow, kb);
                std::memset(p + j * gb + kb, 0, gb - kb);
              }
              src[r] = p;
            } else if (!base[r] || have == 0) {
              src[r] = kZeroRow;
            } else if (have == b.nsb * bb) {
              src[r] = base[r] + at;
            } else {
              uint8_t* p = part->data() + size_t(r) * b.nsb * bb;
              std::memcpy(p, base[r] + at, have);
              std::memset(p + have, 0, b.nsb * bb - have);
              src[r] = p;
            }
          }
          fi.pack(tile.get(), src, TileAux{lo, opt.iq1_masks}, b.R, b.nsb);
          const int64_t g = b.kc_group;
          const int64_t idx = b.pair ? b.tile0 + rt / 2 * (2 * b.n_kc - 1) + (odd ? b.n_kc : 0) + kc
                              : b.qt ? b.tile0 + rt / qg * (qg * (b.n_kc - 1) + 1) + rt % qg * (b.n_kc - 1) + kc
                              : b.tile0 >= 0 ? b.tile0 + rt * b.n_kc + kc : (kc / g * b.n_rt + b.rt0 + rt) * g + kc % g;
          memory::stream_copy(col + idx * b.S, tile.get(), b.S);
        }
      }
    });
  });
}

}  // namespace artlite
