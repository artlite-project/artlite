// The tile packers of ``artlite.formats`` (its modules' tiles: q4k.py, q5k.py, q6k.py, q6h.py, q4.py, q8.py, q8h.py,
// q2k.py, q20.py, q3k.py, iq1.py, iq2.py, iq3.py, iq3s.py, iq4.py, nvfp4.py, mxfp4.py, q50.py, awq.py, bf16.py) on
// GGUF blocks (and F32 rows: BFP16 planes), with AVX-512 VBMI and GFNI. A super-block's 256 codes go out as words of
// 8 consecutive k ([sb][s][i][j] = k 256 sb + 32 i + 8 s + j, two codes per byte, the lower k in the low nibble), so
// byte 32 s + 4 i + jj of a super-block's low-nibble planes holds codes 32 i + 8 s + 2 jj (+ 1); a word-major tile
// (Q4_K) takes them word by word, [i][s][row].
//
// What runs over a tile's rows is packed 8 rows at a time (``Rows8``): 16 bytes of each row in two vectors, their bits
// put in the tile's order within each row's lane, then one ``vpermi2b`` transposes them (``elements`` computes its
// indices at compile time), and the vectors are stored whole or in parts of 8 to 32 bytes (``Words``, ``put_qwords``,
// ``put_lanes``): a vpscatterdd is microcode on Zen 5, 16 stores per vector. The bytes within a row's 32-byte planes
// are permuted per row. fp16 scales are copied as they are and converted where the tile holds them side by side
// (``bf16_in_place``); those of Q4_K, Q5_K, AWQ and Q4_1_64 are converted where they are read. Compiled with
// -march=znver5 (CMakeLists.txt).

#include "artlite/tile_pack.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <memory>
#include <unordered_map>

#include "artlite/error.h"
#include "artlite/memory.h"
#include "artlite/pack_run.h"
#include "artlite/platform.h"

namespace artlite {

namespace {

constexpr int64_t kItemRows = 2048;  // rows of a work item

alignas(64) const uint8_t kZeroRow[kMaxNsb * 1024] = {};  // a padding row's blocks (-1)

// ----------------------------------------------------------------------
// Bytes, nibbles, crumbs (2 bits), bits
// ----------------------------------------------------------------------

using Idx = std::array<uint8_t, 64>;

inline __m512i load_idx(const Idx& idx) { return _mm512_loadu_si512(idx.data()); }

inline uint16_t get16(const uint8_t* p) {
  uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}

inline uint32_t get32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

inline uint64_t get64(const uint8_t* p) {
  uint64_t v;
  std::memcpy(&v, p, 8);
  return v;
}

inline void put16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }

/// 64 code bytes -> per 16-bit lane m: byte 0 = the low nibbles of bytes 2 m, 2 m + 1 (low first), byte 1 = their
/// high nibbles (the middle nibbles of the lane swapped).
inline __m512i nibble_pairs(__m512i w) {
  const __m512i middle = _mm512_set1_epi64(0x3434242414140404);  // (a lane's bits 4 .. 11, for both its bytes)
  return _mm512_ternarylogic_epi64(_mm512_set1_epi16(static_cast<short>(0xF00F)), w,
                                   _mm512_multishift_epi64_epi8(middle, w), 0xCA);  // (a ? b : c)
}

/// Per 16-byte lane the crumbs of its bytes x (0 .. 7) and y (8 .. 15) as nibbles x + 4 y: byte b of the lane's first
/// qword holds crumbs 0 and 2 (its high nibble) of x[b] and y[b], byte b of the second crumbs 1 and 3.
inline __m512i crumb_nibbles(__m512i v) {
  const __m512i other = _mm512_rolv_epi64(_mm512_shuffle_epi32(v, _MM_PERM_BADC),  // (y << 2 | x >> 2, by bytes)
                                          _mm512_broadcast_i32x4(_mm_set_epi64x(62, 2)));
  const __m512i own =
      _mm512_broadcast_i32x4(_mm_set_epi64x(static_cast<int64_t>(0xCCCCCCCCCCCCCCCC), 0x3333333333333333));
  return _mm512_ternarylogic_epi64(own, v, other, 0xCA);
}

/// GF2P8AFFINEQB's matrix of a map of a byte's bits: bit i of the result is the XOR of the source's bits in the mask
/// from[i].
constexpr int64_t bit_matrix(const std::array<uint8_t, 8>& from) {
  uint64_t m = 0;
  for (int i = 0; i < 8; i++) m |= uint64_t(from[i]) << (8 * (7 - i));
  return static_cast<int64_t>(m);
}

/// A byte's middle crumbs swapped (its own inverse).
constexpr int64_t kSwapCrumbs = bit_matrix({1 << 0, 1 << 1, 1 << 4, 1 << 5, 1 << 2, 1 << 3, 1 << 6, 1 << 7});

inline __m512i map_bits(__m512i x, int64_t matrix) {
  return _mm512_gf2p8affine_epi64_epi8(x, _mm512_set1_epi64(matrix), 0);
}

/// Per qword its transposed 8 x 8 bits, the rows reversed: byte p of the result holds bit p of byte 7 - r at bit r.
inline __m512i transpose_bits(__m512i x) {
  return _mm512_gf2p8affine_epi64_epi8(_mm512_set1_epi64(static_cast<int64_t>(0x8040201008040201)), x, 0);
}
inline __m256i transpose_bits(__m256i x) {
  return _mm256_gf2p8affine_epi64_epi8(_mm256_set1_epi64x(static_cast<int64_t>(0x8040201008040201)), x, 0);
}

/// Per dword of four 7-bit sign fields (bits 7 l ..) and a 4-bit scale (bits 28 ..): byte l = the prefix XOR of field l
/// | bit l of the scale at bit 7 (IQ3_XXS, IQ2_XXS).
inline __m512i sign_bytes(__m512i w) {
  constexpr int64_t prefix_xor = bit_matrix({0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x7F, 0});
  const __m512i fields = _mm512_set1_epi64(0x352E2720150E0700);  // (bits 7 l, 32 + 7 l)
  const __m512i scales = _mm512_set1_epi64(0x3837363518171615);  // (bits 21 + l, 53 + l)
  return _mm512_ternarylogic_epi64(_mm512_set1_epi8(static_cast<char>(0x80)), _mm512_multishift_epi64_epi8(scales, w),
                                   map_bits(_mm512_multishift_epi64_epi8(fields, w), prefix_xor), 0xCA);
}

// ----------------------------------------------------------------------
// bf16 of fp16
// ----------------------------------------------------------------------

/// The bf16 bits of fp32 values (rounded to nearest even).
inline __m256i to_bf16(__m512 x) {
  const __m512i u = _mm512_castps_si512(x);
  const __m512i odd = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
  const __m512i v = _mm512_add_epi32(_mm512_add_epi32(u, _mm512_set1_epi32(0x7FFF)), odd);
  return _mm512_cvtepi32_epi16(_mm512_srli_epi32(v, 16));
}

inline __m512 from_bf16(__m256i b) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b), 16)); }

/// The n fp16 values at p become their bf16 bits, times ``scale`` (a power of two: exact). A tile's scales are written
/// as the blocks hold them, then converted where they lie side by side.
inline void bf16_in_place(uint8_t* p, size_t n, float scale = 1.0f) {
  const __m512 s = _mm512_set1_ps(scale);
  for (size_t i = 0; i < n; i += 16) {
    const __mmask16 m = n - i >= 16 ? __mmask16(0xFFFF) : __mmask16((1u << (n - i)) - 1);
    const __m512 x = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(m, p + 2 * i));
    _mm256_mask_storeu_epi16(p + 2 * i, m, to_bf16(scale == 1.0f ? x : _mm512_mul_ps(x, s)));
  }
}

/// 32-k groups' centered offsets m + z d of their fp16 d and m as bf16: w = d q + m = d (q - z) + (m + z d) (the sum in fp32, rounded
/// once: a group's offset with its codes taken around z is small, and with it what bf16 rounds off).
inline __m128i centered(__m128i d, __m128i m, float z) {
  const __m256 x = _mm256_fmadd_ps(_mm256_cvtph_ps(d), _mm256_set1_ps(z), _mm256_cvtph_ps(m));
  return _mm256_castsi256_si128(to_bf16(_mm512_castps256_ps512(x)));
}

/// 8 16-bit values ``stride`` bytes apart.
inline __m128i strided16(const uint8_t* p, size_t stride) {
  auto v = [&](int i) { return static_cast<short>(get16(p + i * stride)); };
  return _mm_set_epi16(v(7), v(6), v(5), v(4), v(3), v(2), v(1), v(0));
}

/// Prefetch the two super-blocks of B bytes after the one at b, in its row: the formats of 136 bytes and more per
/// super-block do so at each. ``pack_tiles`` asks for the next tile at once, more lines than a core has misses under
/// way; these requests spread over the tile (16 threads: 2 .. 7% faster).
inline void prefetch_next(const uint8_t* b, size_t B) {
  for (size_t o = B; o < 3 * B; o += 64) _mm_prefetch(reinterpret_cast<const char*>(b + o), _MM_HINT_T0);
}

// ----------------------------------------------------------------------
// 8 rows at a time: a tile's parts that run over its rows
// ----------------------------------------------------------------------

/// Rows r0 .. r0 + 7 of a tile's R: their blocks (zero blocks past R) and which of them are the tile's.
struct Rows8 {
  const uint8_t* p[8];
  __mmask8 m;

  Rows8(const uint8_t* const* src, int r0, int R) : m(static_cast<__mmask8>((1 << std::clamp(R - r0, 0, 8)) - 1)) {
    for (int r = 0; r < 8; r++) p[r] = r0 + r < R ? src[r0 + r] : kZeroRow;
  }
};

inline void prefetch_next(const Rows8& g, size_t at, size_t B) {
  for (int r = 0; r < 8; r++) prefetch_next(g.p[r] + at, B);
}

/// 16 bytes of each of 8 rows: rows 0 .. 3 in the lanes of a, 4 .. 7 in b's.
struct Lanes {
  __m512i a, b;
};

inline __m512i four_lanes(__m128i x0, __m128i x1, __m128i x2, __m128i x3) {
  return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_inserti128_si256(_mm256_castsi128_si256(x0), x1, 1)),
                            _mm256_inserti128_si256(_mm256_castsi128_si256(x2), x3, 1), 1);
}

template <class F>  // (row -> its 16 bytes)
inline Lanes lanes_of(F row) {
  return {four_lanes(row(0), row(1), row(2), row(3)), four_lanes(row(4), row(5), row(6), row(7))};
}

/// The rows' 16 bytes from byte ``at`` of their blocks on.
inline Lanes lanes(const Rows8& g, size_t at) {
  return lanes_of([&](int r) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(g.p[r] + at)); });
}

template <class F>
inline Lanes each(const Lanes& x, F f) {
  return {f(x.a), f(x.b)};
}

/// vpermi2b indices of a transpose of ``Lanes``: 64 bytes [element e][row 8] of E bytes, byte k of element e of a row =
/// byte f(e, k) of its lane.
template <int E, class F>
constexpr Idx elements(F f) {
  Idx idx{};
  for (int o = 0; o < 64; o++) idx[o] = static_cast<uint8_t>(16 * (o / E % 8) + f(o / (8 * E), o % E));
  return idx;
}

inline __m512i transpose(const Lanes& x, const Idx& idx) { return _mm512_permutex2var_epi8(x.a, load_idx(idx), x.b); }

/// The lanes' elements in order, in two vectors.
template <int E>
struct Elements {
  static constexpr Idx lo = elements<E>([](int e, int k) { return E * e + k; });
  static constexpr Idx hi = elements<E>([](int e, int k) { return 8 + E * e + k; });
};

/// ``Elements<1>`` with each element's 8 rows reversed: the bit matrices of ``transpose_bits``.
constexpr Idx reversed_rows(const Idx& from) {
  Idx idx{};
  for (int o = 0; o < 64; o++) idx[o] = from[o ^ 7];
  return idx;
}
constexpr Idx kBitRowsLo = reversed_rows(Elements<1>::lo), kBitRowsHi = reversed_rows(Elements<1>::hi);

/// The code words of ``nibble_pairs``' lanes: the low nibbles of bytes 0 .. 7 | those of bytes 8 .. 15; the high ones.
constexpr Idx kLowNibbles = elements<4>([](int e, int k) { return 8 * e + 2 * k; });
constexpr Idx kHighNibbles = elements<4>([](int e, int k) { return 8 * e + 2 * k + 1; });

/// Two words of each of 8 rows ([word][row]).
struct WordPairs {
  __m512i lo, hi;
};

/// 16 bytes of nibbles of 8 rows as words of 8 nibbles: lo = the low nibbles of bytes 0 .. 7 | of bytes 8 .. 15, hi =
/// their high nibbles.
inline WordPairs nibble_words(const Lanes& x) {
  const Lanes n = each(x, nibble_pairs);
  return {transpose(n, kLowNibbles), transpose(n, kHighNibbles)};
}

/// Rows r0 .. of a word-major slice [word][row R] (4 bytes): p = word 0 of row r0.
struct Words {
  uint32_t* p;
  int R;
  __mmask8 m;  // (the rows to write)

  Words at(int w) const { return {p + size_t(w) * R, R, m}; }
  void put(int w, __m256i x) const {
    if (m == 0xFF)
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + size_t(w) * R), x);
    else
      _mm256_mask_storeu_epi32(p + size_t(w) * R, m, x);
  }
  void put(int w0, int w1, __m512i x) const {
    put(w0, _mm512_castsi512_si256(x));
    put(w1, _mm512_extracti64x4_epi64(x, 1));
  }
};

/// x's 8 qwords ``pitch`` bytes apart (8 rows' bytes of 8 elements).
inline void put_qwords(uint8_t* dst, size_t pitch, __m512i x) {
  auto two = [&](int k, __m128i v) {
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + k * pitch), v);
    _mm_storeh_pd(reinterpret_cast<double*>(dst + (k + 1) * pitch), _mm_castsi128_pd(v));
  };
  two(0, _mm512_castsi512_si128(x));
  two(2, _mm512_extracti32x4_epi32(x, 1));
  two(4, _mm512_extracti32x4_epi32(x, 2));
  two(6, _mm512_extracti32x4_epi32(x, 3));
}

/// x's 4 lanes ``pitch`` bytes apart (8 rows' 16-bit values of 4 elements).
inline void put_lanes(uint8_t* dst, size_t pitch, __m512i x) {
  auto one = [&](int k, __m128i v) { _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + k * pitch), v); };
  one(0, _mm512_castsi512_si128(x));
  one(1, _mm512_extracti32x4_epi32(x, 1));
  one(2, _mm512_extracti32x4_epi32(x, 2));
  one(3, _mm512_extracti32x4_epi32(x, 3));
}

// ----------------------------------------------------------------------
// The K-quants' code planes and words
// ----------------------------------------------------------------------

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
/// qh[8 s + 2 jj + 1] (the high one), a transposed 8 x 8 bit matrix per jj (``transpose_bits``). kQ5Gather: the
/// matrices (byte 7 - k of qword jj = row k = qh[8 (k % 4) + 2 jj + k / 4]); kQ5Out: byte 4 i + jj <- byte 8 jj + i of
/// the transposes.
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

/// vpermb indices of Q6_K's high-crumb planes h = 0, 1: byte 32 h + 4 i + jj, i = 4 n + m, holds crumbs m of the bytes
/// a, a + 8, a + 1, a + 9 of qh, a = 32 n + 16 h + 2 jj: byte 2 jj + 8 (m % 2) + m / 2 of lane 2 n + h of
/// ``nibble_pairs(crumb_nibbles(qh))``.
constexpr Idx q6_crumbs() {
  Idx idx{};
  for (int o = 0; o < 64; o++) {
    const int h = o >> 5, i = (o >> 2) & 7, n = i >> 2, m = i & 3;
    idx[o] = static_cast<uint8_t>(16 * (2 * n + h) + 2 * (o & 3) + 8 * (m & 1) + (m >> 1));
  }
  return idx;
}

constexpr Idx kQ6Crumbs = q6_crumbs();

/// The scale fields of a super-block of 8 rows (Q4_K, Q5_K: 16 bytes d | dmin | the 6-bit scales sc and mins mn), two
/// words per row each: ``low`` = the low nibbles of sc (nibble i: sub-block i) | of mn, ``high`` = their high crumbs, a
/// nibble each (0 .. 3) | mn's, ``d`` = bf16 d and -dmin (the word's high half).
struct ScalesK {
  __m512i low, high;
  __m256i d;
};

/// (bytes 4 .. 7: sc 0 .. 3 | the high crumbs of sc 4 .. 7; 8 .. 11: the same of mn; 12 .. 15: nibbles sc 4 .. 7 | mn 4
/// .. 7; of ``nibble_pairs``: an even byte the low nibbles of two bytes, an odd one their high ones)
constexpr Idx kScaleLow = elements<4>([](int e, int k) {
  return e ? std::array{8, 10, 13, 15}[k] : std::array{4, 6, 12, 14}[k];
});
constexpr Idx kScaleHigh = elements<4>([](int e, int k) { return 5 + 4 * e + 2 * (k & 1); });

inline ScalesK scales_k(const Rows8& g, size_t at) {
  const Lanes x = lanes(g, at), n = each(x, nibble_pairs);
  // (a high nibble: the crumb of sub-block i | of i + 4 << 2: the word's bytes 0, 1 take the former, 2, 3 the latter)
  const __m512i h = transpose(n, kScaleHigh);
  const __m512i first = _mm512_and_si512(h, _mm512_set1_epi32(0x00003333));
  const __m512i high =
      _mm512_ternarylogic_epi64(first, _mm512_srli_epi32(h, 2), _mm512_set1_epi32(0x33330000), 0xF8);  // (a | b & c)
  const __m256i d = _mm512_castsi512_si256(transpose(x, Elements<4>::lo));
  return {transpose(n, kScaleLow), high,
          to_bf16(_mm512_cvtph_ps(_mm256_xor_si256(d, _mm256_set1_epi32(static_cast<int>(0x80000000)))))};
}

/// The words of two super-blocks' ``ScalesK::d``: d of both | -dmin of both.
inline __m512i d_pairs(__m256i d0, __m256i d1) {
  const __m256i d = _mm256_mask_blend_epi16(0xAAAA, d0, _mm256_slli_epi32(d1, 16));
  const __m256i m = _mm256_mask_blend_epi16(0xAAAA, _mm256_srli_epi32(d0, 16), d1);
  return _mm512_inserti64x4(_mm512_castsi256_si512(d), m, 1);
}

/// 8 rows' words a0 | a1, b0 | b1, c0 | c1, d0 | d1 (two per row each) as the rows' records of 32 bytes
/// [a0 b0 a1 b1 c0 d0 c1 d1]: the first n of them.
inline void put_records(uint8_t* dst, __m512i a, __m512i b, __m512i c, __m512i d, int n) {
  alignas(64) uint8_t part[256];
  uint8_t* out = n < 8 ? part : dst;
  const __m512i even = _mm512_setr_epi64(0, 4, 8, 12, 1, 5, 9, 13), odd = _mm512_setr_epi64(2, 6, 10, 14, 3, 7, 11, 15);
  const __m512i x0 = _mm512_unpacklo_epi32(a, b), y0 = _mm512_unpacklo_epi32(c, d);  // (rows 0, 1 | 4, 5 per word pair)
  const __m512i x2 = _mm512_unpackhi_epi32(a, b), y2 = _mm512_unpackhi_epi32(c, d);  // (rows 2, 3 | 6, 7)
  _mm512_storeu_si512(out, _mm512_permutex2var_epi64(x0, even, y0));
  _mm512_storeu_si512(out + 64, _mm512_permutex2var_epi64(x2, even, y2));
  _mm512_storeu_si512(out + 128, _mm512_permutex2var_epi64(x0, odd, y0));
  _mm512_storeu_si512(out + 192, _mm512_permutex2var_epi64(x2, odd, y2));
  if (n < 8) std::memcpy(dst, part, 32 * size_t(n));
}

/// The code words [i 8][s 4][row] of a super-block of 8 rows whose 4-bit codes lie in Q4_K's order from byte ``at`` on.
inline void words_q4k(const Words& c, const Rows8& g, size_t at) {
  // (bytes 16 k ..: groups i = 2 (k / 2) in the low nibbles, i + 1 in the high ones; steps s = 2 (k % 2), + 1)
  for (int k = 0; k < 8; k++) {
    const WordPairs w = nibble_words(lanes(g, at + 16 * k));
    const int j = 8 * (k / 2) + 2 * (k % 2);
    c.put(j, j + 1, w.lo);
    c.put(j + 4, j + 5, w.hi);
  }
}

/// Q4_K (q4k.py, word-major [word][row] 4 bytes): the header words of a row's record [sl | ml | sh | mh | d | -dmin] (4
/// nsb words), then per super-block the code words [i 8][s 4][row].
void tile_q4k(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  for (int r0 = 0; r0 < R; r0 += 8) {
    const Rows8 g(src, r0, R);
    const Words h{reinterpret_cast<uint32_t*>(t) + r0, R, g.m}, codes = h.at(4 * nsb);
    ScalesK sc[kMaxNsb];
    for (int sb = 0; sb < nsb; sb++) {
      prefetch_next(g, 144 * size_t(sb), 144);
      sc[sb] = scales_k(g, 144 * size_t(sb));
      h.put(sb, nsb + sb, sc[sb].low);
      words_q4k(codes.at(32 * sb), g, 144 * size_t(sb) + 16);
    }
    const int half = nsb / 2;
    for (int p = 0; p < half; p++) {  // (sh, mh: nibble = the crumb of super-block p | of p + nsb / 2 << 2)
      h.put(2 * nsb + p, 2 * nsb + half + p, _mm512_or_si512(sc[p].high, _mm512_slli_epi32(sc[half + p].high, 2)));
      h.put(3 * nsb + p, 3 * nsb + half + p, d_pairs(sc[2 * p].d, sc[2 * p + 1].d));
    }
  }
}

/// The header words of an AWQ super-block of 8 rows (awq_rows' blocks: two groups' fp16 scales s, then their zeros z, a
/// byte each), bf16 pairs: ``sb`` = s | B = -s z, ``v`` = V hi | V lo, V = s (center - z) (exact in fp32).
struct ScalesAwq {
  __m512i sb, v;
};

inline ScalesAwq scales_awq(const Rows8& g, size_t at, float center) {
  static constexpr Idx idx = elements<4>([](int e, int k) { return e ? 4 + k / 2 : k; });  // (s | z in 16 bits each)
  const __m512i x = transpose(lanes(g, at), idx);
  const __m256i s = to_bf16(_mm512_cvtph_ps(_mm512_castsi512_si256(x)));
  const __m512 sv = from_bf16(s);
  const __m512i zeros = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(x, 1));  // (the zero in the low byte)
  const __m512 z = _mm512_cvtepi32_ps(_mm512_and_si512(zeros, _mm512_set1_epi32(0xFF)));
  const __m512 v = _mm512_mul_ps(sv, _mm512_sub_ps(_mm512_set1_ps(center), z));
  const __m256i hi = to_bf16(v);
  const __m256i lo = to_bf16(_mm512_sub_ps(v, from_bf16(hi)));
  const __m256i b = to_bf16(_mm512_mul_ps(_mm512_xor_ps(sv, _mm512_set1_ps(-0.0f)), z));
  return {_mm512_inserti64x4(_mm512_castsi256_si512(s), b, 1), _mm512_inserti64x4(_mm512_castsi256_si512(hi), lo, 1)};
}

/// P4_128 (awq.py, Q4_K's tile): the header words of a row [s | B = -s z | V hi | V lo] (bf16 pairs, a word per
/// super-block each: 4 nsb words), then Q4_K's code words, from awq_rows' blocks.
void tile_p4(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  for (int r0 = 0; r0 < R; r0 += 8) {
    const Rows8 g(src, r0, R);
    const Words h{reinterpret_cast<uint32_t*>(t) + r0, R, g.m}, codes = h.at(4 * nsb);
    for (int sb = 0; sb < nsb; sb++) {
      prefetch_next(g, 144 * size_t(sb), 144);
      const ScalesAwq x = scales_awq(g, 144 * size_t(sb), 8.0f);
      h.put(sb, nsb + sb, x.sb);
      h.put(2 * nsb + sb, 3 * nsb + sb, x.v);
      words_q4k(codes.at(32 * sb), g, 144 * size_t(sb) + 16);
    }
  }
}

/// The code planes [sb][plane: 4 low-nibble planes, the high bits][row] (32 bytes) of rows of 176-byte super-blocks: the
/// high bits (qh) from byte 16, the nibbles from byte 48.
void planes_5bit(uint8_t* codes, const uint8_t* const* src, int R, int nsb) {
  const __m512i lo = load_idx(kQ4Lo), hi = load_idx(kQ4Hi);
  const __m256i gather = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kQ5Gather.data()));
  const __m256i order = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kQ5Out.data()));
  for (int r = 0; r < R; r++)
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 176 * sb;
      prefetch_next(b, 176);
      __m512i x0 = nibble_pairs(_mm512_loadu_si512(b + 48)), x1 = nibble_pairs(_mm512_loadu_si512(b + 112));
      __m512i p01 = _mm512_permutex2var_epi8(x0, lo, x1), p23 = _mm512_permutex2var_epi8(x0, hi, x1);
      auto plane = [&](int p) { return reinterpret_cast<__m256i*>(codes + ((size_t(sb) * 5 + p) * R + r) * 32); };
      _mm256_storeu_si256(plane(0), _mm512_castsi512_si256(p01));
      _mm256_storeu_si256(plane(1), _mm512_extracti64x4_epi64(p01, 1));
      _mm256_storeu_si256(plane(2), _mm512_castsi512_si256(p23));
      _mm256_storeu_si256(plane(3), _mm512_extracti64x4_epi64(p23, 1));
      __m256i m = _mm256_permutexvar_epi8(gather, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 16)));
      _mm256_storeu_si256(plane(4), _mm256_permutexvar_epi8(order, transpose_bits(m)));
    }
}

/// Q5_K (q5k.py): [pair][row] 32-byte records [sc lo 2 x 4 | mn lo 2 x 4 | crumbs 2 x 4 | d 2 | -dmin 2], then
/// [sb][plane: 4 low-nibble planes, the high bits][row] 32 bytes.
void tile_q5k(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  for (int r0 = 0; r0 < R; r0 += 8) {
    const Rows8 g(src, r0, R);
    for (int p = 0; p < nsb / 2; p++) {
      const ScalesK x = scales_k(g, 352 * size_t(p)), y = scales_k(g, 352 * size_t(p) + 176);
      const __m512i d = d_pairs(x.d, y.d);
      auto last = [&](const ScalesK& s, __m256i dd) {  // (the crumbs' word: sc's | mn's << 2; then a word of d)
        const __m256i mins = _mm256_slli_epi32(_mm512_extracti64x4_epi64(s.high, 1), 2);
        const __m256i cr = _mm256_or_si256(_mm512_castsi512_si256(s.high), mins);
        return _mm512_inserti64x4(_mm512_castsi256_si512(cr), dd, 1);
      };
      put_records(t + (size_t(p) * R + r0) * 32, x.low, y.low, last(x, _mm512_castsi512_si256(d)),
                  last(y, _mm512_extracti64x4_epi64(d, 1)), R - r0);
    }
  }
  planes_5bit(t + 16 * size_t(nsb) * R, src, R, nsb);
}

/// P5_128 (awq.py, Q5_K's tile): [pair][row] 32-byte records of the AWQ words [s (2 p) | s (2 p + 1) | B = -s z (..) |
/// V hi (..) | V lo (..)] (bf16 pairs; V = s (16 - z)), then Q5_K's code planes, from awq_rows' 176-byte blocks (the
/// codes at a Q5_K block's offsets).
void tile_p5(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  for (int r0 = 0; r0 < R; r0 += 8) {
    const Rows8 g(src, r0, R);
    for (int p = 0; p < nsb / 2; p++) {
      const ScalesAwq x = scales_awq(g, 352 * size_t(p), 16.0f), y = scales_awq(g, 352 * size_t(p) + 176, 16.0f);
      put_records(t + (size_t(p) * R + r0) * 32, x.sb, y.sb, x.v, y.v, R - r0);
    }
  }
  planes_5bit(t + 16 * size_t(nsb) * R, src, R, nsb);
}

/// Q6_K (q6k.py): [row][sb] bf16 d (padded to 32 bytes), [pair][row] 32-byte scale planes ([sb % 2][h][i] = sc[2 i +
/// h]), then [half super-block 2 sb + h][plane: low-nibble planes s = 2 h, 2 h + 1, the high crumbs][row] 32 bytes.
void tile_q6k(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const __m512i lo = load_idx(kQ6Lo), hi = load_idx(kQ6Hi);
  const __m512i order = load_idx(kQ6Crumbs);
  const __m128i halves_of = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
  const size_t n_d = (2 * size_t(nsb) * R + 31) / 32 * 32;
  uint8_t* planes = t + n_d;
  uint8_t* halves = planes + 16 * size_t(nsb) * R;
  for (int r = 0; r < R; r++) {
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 210 * sb;
      prefetch_next(b, 210);
      put16(t + 2 * (size_t(nsb) * r + sb), get16(b + 208));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(planes + (size_t(sb / 2) * R + r) * 32 + 16 * (sb % 2)),
                       _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 192)), halves_of));
      __m512i x0 = nibble_pairs(_mm512_loadu_si512(b)), x1 = nibble_pairs(_mm512_loadu_si512(b + 64));
      __m512i p01 = _mm512_permutex2var_epi8(x0, lo, x1), p23 = _mm512_permutex2var_epi8(x0, hi, x1);
      auto plane = [&](int h, int p) {
        return reinterpret_cast<__m256i*>(halves + (((2 * size_t(sb) + h) * 3 + p) * R + r) * 32);
      };
      _mm256_storeu_si256(plane(0, 0), _mm512_castsi512_si256(p01));
      _mm256_storeu_si256(plane(0, 1), _mm512_extracti64x4_epi64(p01, 1));
      _mm256_storeu_si256(plane(1, 0), _mm512_castsi512_si256(p23));
      _mm256_storeu_si256(plane(1, 1), _mm512_extracti64x4_epi64(p23, 1));
      const __m512i qh = _mm512_loadu_si512(b + 128);
      const __m512i crumbs = _mm512_permutexvar_epi8(order, nibble_pairs(crumb_nibbles(qh)));
      _mm256_storeu_si256(plane(0, 2), _mm512_castsi512_si256(crumbs));
      _mm256_storeu_si256(plane(1, 2), _mm512_extracti64x4_epi64(crumbs, 1));
    }
  }
  bf16_in_place(t, size_t(nsb) * R);
}

// ----------------------------------------------------------------------
// The 32-k block formats
// ----------------------------------------------------------------------

/// A Q4_0 / Q4_1 super-block's 128 tile code bytes (q: block 0's 16 code bytes, block i's stride i bytes after) -> c.
inline void q4_codes(uint8_t* c, const uint8_t* q, size_t stride) {
  auto four = [&](const uint8_t* p) {
    auto x = [&](int i) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i * stride)); };
    return nibble_pairs(four_lanes(x(0), x(1), x(2), x(3)));
  };
  const __m512i x0 = four(q), x1 = four(q + 4 * stride);
  _mm512_storeu_si512(c, _mm512_permutex2var_epi8(x0, load_idx(kQ40Lo), x1));
  _mm512_storeu_si512(c + 64, _mm512_permutex2var_epi8(x0, load_idx(kQ40Hi), x1));
}

/// Q4_0 (q4.py): per row [sb][group 8] bf16 d (16 nsb bytes), then [sb][row] 128 code bytes in word order: byte
/// 32 s + 4 i + jj holds codes 8 s + 2 jj (low nibble), + 1 of group i (a GGUF block's byte e holds codes e, e + 16).
void tile_q4_0(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const size_t n_d = 16 * size_t(nsb) * R;
  for (int r = 0; r < R; r++)
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 144 * sb;
      prefetch_next(b, 144);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(t + 16 * (size_t(nsb) * r + sb)), strided16(b, 18));
      q4_codes(t + n_d + (size_t(sb) * R + r) * 128, b + 2, 18);
    }
  bf16_in_place(t, n_d / 2);
}

/// Q5_0, Q5_1 (q50.py: Q5_K's codes under another header): [sb pair][row] 32-byte records [d of the 8 groups of
/// super-block 2 p | of 2 p + 1] bf16, Q5_1: the same of m' = m + 16 d, then [sb][plane 5][row] 32 bytes as
/// ``planes_5bit``'s. A GGUF block (32 k, 22 or 24 B): fp16 d (Q5_1: and m), the codes' high bits (a u32, bit j: code j's),
/// 16 bytes of their low nibbles in Q4_0's order.
template <bool M>
void tile_q5_0(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  constexpr size_t B = M ? 24 : 22, at = B - 20;  // (a block's bytes, those of its scales)
  const size_t n_d = 16 * size_t(nsb) * R;
  uint8_t* const codes = t + (M ? 2 : 1) * n_d;
  // (per group a qword of a bit matrix: byte 7 - s = the high bits of its step s, the rest zero)
  static constexpr Idx steps = [] {
    Idx idx{};
    for (int i = 0; i < 8; i++)
      for (int s = 0; s < 4; s++) idx[8 * i + 7 - s] = static_cast<uint8_t>(4 * i + s);
    return idx;
  }();
  for (int r = 0; r < R; r++)
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 8 * B * sb;
      prefetch_next(b, 8 * B);
      uint8_t* const h = t + 32 * (size_t(sb / 2) * R + r) + 16 * (sb % 2);
      const __m128i d = strided16(b, B);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(h), d);
      if constexpr (M) _mm_storeu_si128(reinterpret_cast<__m128i*>(h + n_d), centered(d, strided16(b + 2, B), 16));
      auto plane = [&](int p) { return reinterpret_cast<__m256i*>(codes + ((size_t(sb) * 5 + p) * R + r) * 32); };
      alignas(64) uint8_t low[128];  // (byte 32 s + 4 i + jj: codes 8 s + 2 jj (+ 1) of group i)
      q4_codes(low, b + at + 4, B);
      for (int s = 0; s < 4; s++)
        _mm256_storeu_si256(plane(s), _mm256_load_si256(reinterpret_cast<const __m256i*>(low + 32 * s)));
      auto high = [&](int i) { return static_cast<int>(get32(b + B * i + at)); };
      const __m256i qh = _mm256_setr_epi32(high(0), high(1), high(2), high(3), high(4), high(5), high(6), high(7));
      // (byte 8 i + l of the transposes: bit s = the high bit of code l of step s: the nibble of lane 8 i + l)
      const __m512i lanes = transpose_bits(
          _mm512_maskz_permutexvar_epi8(0xF0F0F0F0F0F0F0F0ull, load_idx(steps), _mm512_castsi256_si512(qh)));
      _mm256_storeu_si256(plane(4), _mm512_cvtepi16_epi8(_mm512_maddubs_epi16(lanes, _mm512_set1_epi16(0x1001))));
    }
  bf16_in_place(t, n_d / 2);
}

/// Q8_0 (q8.py): per super-block and row group of 8 a sub-unit [codes | d [row 8][i] bf16] (2176 bytes), the codes as
/// the decode's MMUL panels [group i][step s][row 8][8 bytes] (codes 8 s .. 8 s + 7 of group i); a super-block's unit
/// holds its sub-units of the tile's row groups.
void tile_q8_0(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  for (int r0 = 0; r0 < R; r0 += 8) {
    const Rows8 g(src, r0, R);
    for (int sb = 0; sb < nsb; sb++) {
      uint8_t* su = t + 272 * (size_t(sb) * R + r0);
      prefetch_next(g, 272 * size_t(sb), 272);
      for (int i = 0; i < 8; i++) {  // (group i's 32 codes: steps 0 .. 3)
        const size_t at = 272 * size_t(sb) + 34 * i + 2;
        auto two = [&](int r) {  // (rows r, r + 2)
          auto x = [&](int q) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g.p[q] + at)); };
          return _mm512_inserti64x4(_mm512_castsi256_si512(x(r)), x(r + 2), 1);
        };
        const __m512i r02 = two(0), r13 = two(1), r46 = two(4), r57 = two(5);
        // (a0, b0: steps 0 | 2 of rows 0 .. 3, 4 .. 7; a1, b1: steps 1 | 3)
        const __m512i a0 = _mm512_unpacklo_epi64(r02, r13), a1 = _mm512_unpackhi_epi64(r02, r13);
        const __m512i b0 = _mm512_unpacklo_epi64(r46, r57), b1 = _mm512_unpackhi_epi64(r46, r57);
        _mm512_storeu_si512(su + 256 * i, _mm512_shuffle_i64x2(a0, b0, 0x88));
        _mm512_storeu_si512(su + 256 * i + 64, _mm512_shuffle_i64x2(a1, b1, 0x88));
        _mm512_storeu_si512(su + 256 * i + 128, _mm512_shuffle_i64x2(a0, b0, 0xDD));
        _mm512_storeu_si512(su + 256 * i + 192, _mm512_shuffle_i64x2(a1, b1, 0xDD));
      }
      for (int r = 0; r < 8; r++)
        _mm_storeu_si128(reinterpret_cast<__m128i*>(su + 2048 + 16 * r), strided16(g.p[r] + 272 * sb, 34));
    }
  }
  for (size_t u = 0; u < size_t(nsb) * R / 8; u++) bf16_in_place(t + 2176 * u + 2048, 64);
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
  const size_t n_d = 16 * size_t(nsb) * R;
  for (int r = 0; r < R; r++)
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 272 * sb;
      prefetch_next(b, 272);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(t + 16 * (size_t(nsb) * r + sb)), strided16(b, 34));
      __m256i y[4];  // (groups 2 u, 2 u + 1: their code bytes m = 16 i + 4 s + jj)
      for (int u = 0; u < 4; u++) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 68 * u + 2));
        const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 68 * u + 36));
        const __m512i x = _mm512_inserti64x4(_mm512_castsi256_si512(a), c, 1);
        const __m512i n = _mm512_xor_si512(_mm512_and_si512(_mm512_srli_epi16(x, 4), m4), x8);
        y[u] = _mm512_cvtepi16_epi8(_mm512_maddubs_epi16(n, w16));  // (n0 + 16 n1 per pair)
      }
      const __m512i z0 = _mm512_inserti64x4(_mm512_castsi256_si512(y[0]), y[1], 1);
      const __m512i z1 = _mm512_inserti64x4(_mm512_castsi256_si512(y[2]), y[3], 1);
      uint8_t* c = t + n_d + (size_t(sb) * R + r) * 128;
      _mm512_storeu_si512(c, _mm512_permutex2var_epi32(z0, plo, z1));
      _mm512_storeu_si512(c + 64, _mm512_permutex2var_epi32(z0, phi, z1));
    }
  bf16_in_place(t, n_d / 2, 16.0f);
}

/// Q4_1 (q4.py): per row [sb][group 8] bf16 d, then m' = m + 8 d (16 nsb bytes each), then the codes as Q4_0's.
void tile_q4_1(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const size_t n_d = 16 * size_t(nsb) * R;
  for (int r = 0; r < R; r++)
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 160 * sb;
      prefetch_next(b, 160);
      const size_t at = 16 * (size_t(nsb) * r + sb);
      const __m128i d = strided16(b, 20);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(t + at), d);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(t + n_d + at), centered(d, strided16(b + 2, 20), 8));
      q4_codes(t + 2 * n_d + (size_t(sb) * R + r) * 128, b + 4, 20);
    }
  bf16_in_place(t, n_d / 2);
}

/// Q4_1_64 (q4.py) from Q4_1 blocks in equal pairs (MLX's affine INT4 of groups of 64 stored as GGUF's Q4_1): per row
/// [sb][d of the 4 pairs | m' = m + 8 d of the 4 pairs] bf16 (16 nsb bytes), then the codes as Q4_0's. Throws on a pair of
/// unequal (d, m) or a d / m that bf16 does not hold exactly (not a tensor of groups of 64 with bf16 scales).
void tile_q4_1_64(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  uint8_t* codes = t + 16 * size_t(nsb) * R;
  for (int r = 0; r < R; r++)
    for (int sb = 0; sb < nsb; sb++) {
      const uint8_t* b = src[r] + 160 * sb;
      prefetch_next(b, 160);
      q4_codes(codes + (size_t(sb) * R + r) * 128, b + 4, 20);
      // (d, m) of blocks 2 p, of blocks 2 p + 1, as fp32
      const __m128i x = _mm_setr_epi32(get32(b), get32(b + 40), get32(b + 80), get32(b + 120));
      const __m128i y = _mm_setr_epi32(get32(b + 20), get32(b + 60), get32(b + 100), get32(b + 140));
      const __m256i u = _mm256_castps_si256(_mm256_cvtph_ps(x));
      const __mmask8 inexact = _mm256_test_epi32_mask(u, _mm256_set1_epi32(0xFFFF));  // (two bits per pair)
      if (const unsigned bad = _mm_cmpneq_epi32_mask(x, y) | _pext_u32(inexact, 0x55) | _pext_u32(inexact, 0xAA)) {
        const int p = std::countr_zero(bad);
        throw Error(std::format("Q4_1_64: row {} super-block {} blocks {}, {}: (d, m) not an equal pair exact in "
                                "bf16 (not group-64 Q4_1)", r, sb, 2 * p, 2 * p + 1));
      }
      const __m128i dm = _mm_shuffle_epi8(x, _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15));  // (fp16)
      const __m128i d = _mm_shuffle_epi8(_mm256_cvtepi32_epi16(_mm256_srli_epi32(u, 16)), _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1,
                                         -1, -1, -1, -1, -1, -1, -1));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(t + 16 * (size_t(nsb) * r + sb)),
                       _mm_unpacklo_epi64(d, centered(dm, _mm_unpackhi_epi64(dm, dm), 8)));
    }
}

// ----------------------------------------------------------------------
// The 2 and 3 bit K-quants, Q2_0
// ----------------------------------------------------------------------

/// Header words per row of Q2_K (q2k.py ``header_words``) and Q3_K (q3k.py's).
inline int q2k_header_words(int nsb) { return 5 * nsb; }
inline int q3k_header_words(int nsb) { return (7 * nsb + 1) / 2; }

/// The 16 code words of a super-block of 8 rows of 2-bit codes c, word j: nibble b = c(16 j + b) + 4 c(16 j + 8 + b);
/// the codes in Q2_K's order from byte ``at`` on (element 128 n + 32 j' + 16 h + l: bits 2 j' of byte 32 n + 16 h + l).
inline void words_q2k(const Words& c, const Rows8& g, size_t at) {
  for (int k = 0; k < 4; k++) {  // (bytes 16 k ..: words 8 n + 2 j' + h, n = k / 2, h = k % 2)
    const WordPairs w = nibble_words(each(lanes(g, at + 16 * k), crumb_nibbles));
    const int j = 8 * (k / 2) + k % 2;
    c.put(j, j + 2, w.lo);
    c.put(j + 4, j + 6, w.hi);
  }
}

/// Q2_K (q2k.py, word-major [word][row] 4 bytes): header words [sb][sc h 0, sc h 1, mn h 0, mn h 1] (nibble s: sub-block
/// 8 h + s) | [sb] bf16 d | bf16 dmin << 16, then per super-block 16 code words (``words_q2k``).
void tile_q2k(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const int nw = q2k_header_words(nsb);
  uint8_t* d = t + 16 * size_t(nsb) * R;
  for (int r0 = 0; r0 < R; r0 += 8) {
    const Rows8 g(src, r0, R);
    const Words h{reinterpret_cast<uint32_t*>(t) + r0, R, g.m}, codes = h.at(nw);
    for (int sb = 0; sb < nsb; sb++) {
      const WordPairs w = nibble_words(lanes(g, 84 * size_t(sb)));
      h.put(4 * sb, 4 * sb + 1, w.lo);
      h.put(4 * sb + 2, 4 * sb + 3, w.hi);
      words_q2k(codes.at(16 * sb), g, 84 * size_t(sb) + 16);
    }
  }
  for (int r = 0; r < R; r++)
    for (int sb = 0; sb < nsb; sb++) std::memcpy(d + 4 * (size_t(sb) * R + r), src[r] + 84 * sb + 80, 4);
  bf16_in_place(d, 2 * size_t(nsb) * R);
}

/// Q6_KH (q6h.py: Q6_K's high plane in Q2_K's layout, from Q6_K blocks): header words [sb][4 words: the int8 scales of
/// sub-blocks 4 w .., a byte each] | [sb] bf16 (16 d), then per super-block 16 code words of the codes' top 2 bits
/// (a Q6_K block's qh: Q2_K's qs).
void tile_q6kh(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const int nw = q2k_header_words(nsb);
  uint8_t* d = t + 16 * size_t(nsb) * R;
  for (int r0 = 0; r0 < R; r0 += 8) {
    const Rows8 g(src, r0, R);
    const Words h{reinterpret_cast<uint32_t*>(t) + r0, R, g.m}, codes = h.at(nw);
    for (int sb = 0; sb < nsb; sb++) {
      const Lanes sc = lanes(g, 210 * size_t(sb) + 192);
      h.put(4 * sb, 4 * sb + 1, transpose(sc, Elements<4>::lo));
      h.put(4 * sb + 2, 4 * sb + 3, transpose(sc, Elements<4>::hi));
      words_q2k(codes.at(16 * sb), g, 210 * size_t(sb) + 128);
    }
  }
  for (int r = 0; r < R; r++)
    for (int sb = 0; sb < nsb; sb++) {
      const uint32_t v = get16(src[r] + 210 * sb + 208);
      std::memcpy(d + 4 * (size_t(sb) * R + r), &v, 4);
    }
  bf16_in_place(d, 2 * size_t(nsb) * R, 16.0f);
}

/// Q2_0 (q20.py, word-major): header words [sb][2 words w: bf16 d of the 64-k blocks 2 w | 2 w + 1 << 16], then per
/// super-block 16 code words, word j: nibble b = c(16 j + b) + 4 c(16 j + 8 + b) (Q2_K's); a block's element e: bits
/// 2 (e % 4) of qs[e / 4].
void tile_q20(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  // (a word's 4 bytes: crumbs b = 0 .. 7 in bytes 0, 1 and 8 + b in bytes 2, 3, interleaved: bytes, then nibbles, then
  // crumbs swapped)
  static constexpr Idx lo = elements<4>([](int e, int k) { return 4 * e + (k >> 1) + 2 * (k & 1); });
  static constexpr Idx hi = elements<4>([](int e, int k) { return 8 + 4 * e + (k >> 1) + 2 * (k & 1); });
  for (int r0 = 0; r0 < R; r0 += 8) {
    const Rows8 g(src, r0, R);
    const Words h{reinterpret_cast<uint32_t*>(t) + r0, R, g.m}, codes = h.at(2 * nsb);
    for (int k = 0; k < 4 * nsb; k++) {  // (block k: words 4 k ..)
      const Lanes x = lanes(g, 18 * size_t(k) + 2);
      codes.put(4 * k, 4 * k + 1, map_bits(nibble_pairs(transpose(x, lo)), kSwapCrumbs));
      codes.put(4 * k + 2, 4 * k + 3, map_bits(nibble_pairs(transpose(x, hi)), kSwapCrumbs));
    }
  }
  for (int r = 0; r < R; r++)
    for (int k = 0; k < 4 * nsb; k++) put16(t + 4 * (size_t(k / 2) * R + r) + 2 * (k % 2), get16(src[r] + 18 * k));
  bf16_in_place(t, 4 * size_t(nsb) * R);
}

/// Where the bits of a Q3_K code word's nibbles lie, as ``bit_matrix`` maps. A GGUF block (a super-block) starts with
/// the codes' high bits hm (32 B), then their low crumbs qs (64 B; ``tile_q3k``). ``q3_bits(n, j, part)``: of the
/// nibbles of p = 4 n + j (a byte's low nibble) and p + 2 (its high one), per qword t = 2 part, 2 part + 1: ``low`` of
/// byte b of qs[32 n + 8 t ..] (the low crumb), ``high`` of hm[8 t ..] (bit 2), ``last`` bit 3's from qs[32 n + 24 ..]
/// (part 0: bits 0, 1 of its codes) or hm[24 ..] (part 1: bit 2).
struct Q3Bits {
  int64_t low, high, last[2];
};

constexpr Q3Bits q3_bits(int n, int j, int part) {
  auto bit = [](int i) { return static_cast<uint8_t>(1 << i); };
  auto last = [&](int t) {
    const int at = part ? 4 * n + j : 2 * j + t, step = part ? 2 : 4;
    return bit_matrix({0, 0, 0, bit(at), 0, 0, 0, bit(at + step)});
  };
  return {bit_matrix({bit(2 * j), bit(2 * j + 1), 0, 0, bit(2 * j + 4), bit(2 * j + 5), 0, 0}),
          bit_matrix({0, 0, bit(4 * n + j), 0, 0, 0, bit(4 * n + j + 2), 0}), {last(0), last(1)}};
}

template <int N, int J, int Part>
inline void words_q3k(const Words& c, const Lanes& q, const Lanes& hm, const Lanes& top) {
  constexpr Q3Bits bits = q3_bits(N, J, Part);
  const __m512i last = _mm512_broadcast_i32x4(_mm_set_epi64x(bits.last[1], bits.last[0]));
  auto nibbles = [&](__m512i x, __m512i h, __m512i y) {
    return _mm512_ternarylogic_epi64(map_bits(x, bits.low), map_bits(h, bits.high),
                                     _mm512_gf2p8affine_epi64_epi8(y, last, 0), 0xFE);  // (a | b | c)
  };
  const WordPairs w = nibble_words({nibbles(q.a, hm.a, top.a), nibbles(q.b, hm.b, top.b)});
  const int j = 3 * (4 * N + J) + 2 * Part;
  if constexpr (Part == 0) {
    c.put(j, j + 1, w.lo);
    c.put(j + 6, j + 7, w.hi);
  } else {  // (t = 2 only: the second halves, t = 3, are no code word)
    c.put(j, _mm512_castsi512_si256(w.lo));
    c.put(j + 6, _mm512_castsi512_si256(w.hi));
  }
}

/// Q3_K (q3k.py, word-major): header words [sb][h 2] the low nibbles of u = sc + 32 of sub-blocks 8 h .. | [sb] the
/// high crumbs, nibble s = c(s) + 4 c(s + 8) | [sb pair] bf16 d of both, then per super-block
/// 24 code words, word 3 p + t (t < 3): nibble b = q(32 p + 8 t + b) + 8 (bit t of q(32 p + 24 + b)). A block (110 B):
/// the codes' high bits hm (32 B: bit p of byte l = that of element 32 p + l), their low crumbs qs (64 B: element
/// 128 n + 32 j + l: bits 2 j of byte 32 n + l), 12 B of scales, d.
void tile_q3k(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  // the header fields from bytes 94 .. 109 of a block (qs' last 2, the scales s[12], d), as ``nibble_pairs``: u's low
  // nibbles are those of s[0 .. 7], then their high nibbles; its crumbs 4 k + i those of s[8 + i], k = 0 .. 3
  static constexpr Idx low = elements<4>([](int e, int k) { return 2 + 2 * k + e; });
  static constexpr Idx crumbs = elements<4>([](int, int k) { return 10 + 2 * (k & 1) + (k >> 1); });
  const int nw = q3k_header_words(nsb);
  uint8_t* d = t + 12 * size_t(nsb) * R;
  auto second = [](const Lanes& x) { return each(x, [](__m512i v) { return _mm512_unpackhi_epi64(v, v); }); };
  for (int r0 = 0; r0 < R; r0 += 8) {
    const Rows8 g(src, r0, R);
    const Words h{reinterpret_cast<uint32_t*>(t) + r0, R, g.m}, codes = h.at(nw);
    for (int sb = 0; sb < nsb; sb++) {
      const size_t at = 110 * size_t(sb);
      const Lanes s = lanes(g, at + 94);
      h.put(2 * sb, 2 * sb + 1, transpose(each(s, nibble_pairs), low));
      const Lanes sw = each(s, [](__m512i v) { return nibble_pairs(map_bits(v, kSwapCrumbs)); });
      h.put(2 * nsb + sb, _mm512_castsi512_si256(transpose(sw, crumbs)));
      const Words c = codes.at(24 * sb);
      const Lanes hm0 = lanes(g, at), hm1 = lanes(g, at + 16), hm3 = second(hm1);
      auto half = [&]<int N>() {
        const Lanes q0 = lanes(g, at + 32 + 32 * N), q1 = lanes(g, at + 48 + 32 * N), q3 = second(q1);
        words_q3k<N, 0, 0>(c, q0, hm0, q3);
        words_q3k<N, 1, 0>(c, q0, hm0, q3);
        words_q3k<N, 0, 1>(c, q1, hm1, hm3);
        words_q3k<N, 1, 1>(c, q1, hm1, hm3);
      };
      half.template operator()<0>();
      half.template operator()<1>();
    }
  }
  for (int r = 0; r < R; r++)
    for (int sb = 0; sb < nsb; sb++)
      put16(d + 4 * (size_t(sb / 2) * R + r) + 2 * (sb % 2), get16(src[r] + 110 * sb + 108));
  bf16_in_place(d, size_t(nsb) * R);
}

// ----------------------------------------------------------------------
// The grid formats: bytes [8-k block][row 8] (``put_qwords``), sign words, bit planes of the indices' high bits
// ----------------------------------------------------------------------

/// IQ3_XXS: bytes of a super-block's unit (iq3.py ``Iq3Slot.unit``): the indices of 8-row panels, the sign / scale words
/// and d, padded to 16 bytes.
inline size_t iq3xxs_unit(int R) { return (512 * size_t((R + 7) / 8) + 34 * size_t(R) + 15) / 16 * 16; }

/// IQ3_XXS (iq3.py): per super-block a unit of ``iq3xxs_unit`` bytes: the index bytes [32-k group i][panel pair h][8-k
/// panel l' 2][row group g][row 8][2] (the block's qs; rows past R stay zero), the sign / scale words [i][row]: byte l =
/// the prefix XOR of sign field l (bits 7 l .. 7 l + 6) | bit l of the scale (bits 28 ..) at bit 7, then d [row] bf16;
/// odd super-blocks' units in the reverse order of the three parts (the indices at the unit's end).
void tile_iq3xxs(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  const size_t ng = (R + 7) / 8;  // (row groups)
  const size_t I = 512 * ng, S = 32 * size_t(R), U = iq3xxs_unit(R);
  for (int sb = 0; sb < nsb; sb++) {
    const size_t at = 98 * size_t(sb);
    uint8_t* u = t + U * sb;
    uint8_t* ix = sb % 2 ? u + U - I : u;
    uint8_t* sw = sb % 2 ? u + U - I - S : u + I;
    uint8_t* d = sb % 2 ? u : u + I + S;
    for (int r0 = 0; r0 < R; r0 += 8) {
      const Rows8 g(src, r0, R);
      for (int k = 0; k < 4; k++) {  // (index pairs 8 k ..: panels 4 i + 2 h + l')
        const Lanes x = lanes(g, at + 2 + 16 * k);
        put_lanes(ix + 16 * (8 * k * ng + r0 / 8), 16 * ng, transpose(x, Elements<2>::lo));
        put_lanes(ix + 16 * ((8 * k + 4) * ng + r0 / 8), 16 * ng, transpose(x, Elements<2>::hi));
      }
      const Words w{reinterpret_cast<uint32_t*>(sw) + r0, R, g.m};
      for (int k = 0; k < 2; k++) {  // (groups i = 4 k ..)
        const Lanes x = each(lanes(g, at + 66 + 16 * k), sign_bytes);
        w.put(4 * k, 4 * k + 1, transpose(x, Elements<4>::lo));
        w.put(4 * k + 2, 4 * k + 3, transpose(x, Elements<4>::hi));
      }
    }
    for (int r = 0; r < R; r++) put16(d + 2 * r, get16(src[r] + at));
    bf16_in_place(d, R);
  }
}

/// IQ3_S (iq3s.py): per super-block a unit of 2304 bytes (17 .. 20 rows): A, the index records [32-k group i][panel
/// pair h][panel l' 2] of 48 B (row r's two indices j of panel l = 2 h + l' at 2 r: qs[8 i + 2 l + j]; at 40 the 16-bit
/// masks of the 9th bits per row group, bit 2 (r % 8) + j), then B, the sign records [i][l 4] of 24 B (row r's byte
/// signs[4 i + l] at r; at 20 slot 4 i + l of C: row r's 4 scale bytes in slot r, rows 2 s, 2 s + 1's bf16 d in slot
/// R + s).
constexpr size_t kIq3sUnit = 2304;

void tile_iq3s(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  for (int sb = 0; sb < nsb; sb++) {
    const size_t at = 110 * size_t(sb);
    uint8_t* a = t + kIq3sUnit * sb;
    uint8_t* bs = a + 1536;
    for (int r0 = 0; r0 < R; r0 += 8) {  // (8 rows' bytes past R: zeros where the masks and C go next)
      const Rows8 g(src, r0, R);
      for (int k = 0; k < 4; k++) {  // (index pairs 8 k ..)
        const Lanes x = lanes(g, at + 2 + 16 * k);
        put_lanes(a + 48 * (8 * k) + 2 * r0, 48, transpose(x, Elements<2>::lo));
        put_lanes(a + 48 * (8 * k + 4) + 2 * r0, 48, transpose(x, Elements<2>::hi));
      }
      for (int k = 0; k < 2; k++) {  // (signs 16 k ..)
        const Lanes x = lanes(g, at + 74 + 16 * k);
        put_qwords(bs + 24 * (16 * k) + r0, 24, transpose(x, Elements<1>::lo));
        put_qwords(bs + 24 * (16 * k + 8) + r0, 24, transpose(x, Elements<1>::hi));
      }
    }
    for (int r0 = 0; r0 < R; r0 += 8) {
      alignas(64) uint64_t qh[8];  // (byte r of qh[i]: the 9th bits of row r0 + r's group i, crumb l panel l's)
      _mm512_store_si512(qh, transpose(lanes(Rows8(src, r0, R), at + 66), Elements<1>::lo));
      for (int n = 0; n < 32; n++) {
        const uint64_t crumb = 0x0303030303030303ull << (2 * (n % 4));
        put16(a + 48 * n + 40 + r0 / 4, static_cast<uint16_t>(_pext_u64(qh[n / 4], crumb)));
      }
    }
    uint8_t d[64] = {};
    for (int r = 0; r < R; r++) {
      put16(d + 2 * r, get16(src[r] + at));
      std::memcpy(bs + 24 * r + 20, src[r] + at + 106, 4);
    }
    bf16_in_place(d, R);
    for (int s = 0; s < (R + 1) / 2; s++) std::memcpy(bs + 24 * (R + s) + 20, d + 4 * s, 4);
  }
}

/// IQ2_XXS / IQ2_XS / IQ2_S (iq2.py): per super-block a unit of 2304 bytes (R <= 24 rows; rows past R zero): LO [p][r]
/// the grid indices' low bytes in panel order p = (4 i + l) 3 + g (row 8 g + r's 8-k block 4 i + l), SG [i][row 32][l]
/// the signs (XXS, XS: the prefix XOR of the 7-bit field, XXS with bit l of ls at bit 7; S: the 8 signs), SC [i][g 4][r]
/// the scales byte and HB [half 2][bit 2][word 12] the indices' bits 8 and 9 (XS, S: bit n of word m = entry 32 m + n
/// of the half's panels: byte p of a bit's 48 = the 8 rows of panel p), D [row] bf16(d) / 2 (XXS) or / 8.
constexpr size_t kIq2Unit = 2304;
enum class Iq2 { XXS, XS, S };

template <Iq2 F>
void tile_iq2(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  constexpr size_t bb = F == Iq2::XXS ? 66 : F == Iq2::XS ? 74 : 82;
  for (int sb = 0; sb < nsb; sb++) {
    const size_t at = bb * sb;
    uint8_t* u = t + kIq2Unit * sb;
    uint8_t *lo = u, *sg = u + 768, *sc = u + 1792, *hb = u + 2048, *d = u + 2240;
    alignas(64) uint8_t bits[3][64];  // ([g] the bytes of HB: XS [block 32]; S [i][2 l + bit])
    for (int g8 = 0; g8 < 3; g8++) {
      const Rows8 g(src, 8 * g8, R);
      const Words signs{reinterpret_cast<uint32_t*>(sg) + 8 * g8, 32, 0xFF};
      if constexpr (F == Iq2::XXS) {
        for (int k = 0; k < 4; k++) {  // (groups i = 2 k, 2 k + 1: 4 indices, a word of signs and ls each)
          const Lanes x = lanes(g, at + 2 + 16 * k);
          static constexpr Idx idx = elements<1>([](int e, int) { return e + (e & 4); });
          static constexpr Idx sw = elements<4>([](int e, int j) { return 8 * e + 4 + j; });
          put_qwords(lo + 24 * (8 * k) + 8 * g8, 24, transpose(x, idx));
          signs.put(2 * k, 2 * k + 1, sign_bytes(transpose(x, sw)));
        }
      } else if constexpr (F == Iq2::XS) {
        constexpr int64_t prefix_xor = bit_matrix({0x02, 0x06, 0x0E, 0x1E, 0x3E, 0x7E, 0xFE, 0});  // (of bits 1 .. 7)
        for (int k = 0; k < 4; k++) {  // (blocks 8 k ..: 16 bits each, the index in the low 9, then the signs)
          const Lanes x = lanes(g, at + 2 + 16 * k);
          static constexpr Idx low = elements<1>([](int e, int) { return 2 * e; });
          static constexpr Idx high = elements<1>([](int e, int) { return 2 * e + 1; });
          static constexpr Idx sw = elements<4>([](int e, int j) { return 8 * e + 2 * j + 1; });
          put_qwords(lo + 24 * (8 * k) + 8 * g8, 24, transpose(x, low));
          signs.put(2 * k, 2 * k + 1, map_bits(transpose(x, sw), prefix_xor));
          const uint64_t ninth = _mm512_test_epi8_mask(transpose(x, high), _mm512_set1_epi8(1));
          std::memcpy(bits[g8] + 8 * k, &ninth, 8);
        }
      } else {
        for (int k = 0; k < 2; k++) {  // (blocks 16 k ..)
          const Lanes x = lanes(g, at + 2 + 16 * k), s = lanes(g, at + 34 + 16 * k);
          put_qwords(lo + 24 * (16 * k) + 8 * g8, 24, transpose(x, Elements<1>::lo));
          put_qwords(lo + 24 * (16 * k + 8) + 8 * g8, 24, transpose(x, Elements<1>::hi));
          signs.put(4 * k, 4 * k + 1, transpose(s, Elements<4>::lo));
          signs.put(4 * k + 2, 4 * k + 3, transpose(s, Elements<4>::hi));
        }
      }
      if constexpr (F != Iq2::XXS) {  // (the block's last 16 bytes: S's high bits in the first 8, the scales in the last)
        const Lanes x = lanes(g, at + bb - 16);
        put_qwords(sc + 8 * g8, 32, transpose(x, Elements<1>::hi));
        if constexpr (F == Iq2::S) _mm512_store_si512(bits[g8], transpose_bits(transpose(x, kBitRowsLo)));
      }
    }
    if constexpr (F != Iq2::XXS)
      for (int n = 0; n < 32; n++)
        for (int g8 = 0; g8 < 3; g8++) {
          uint8_t* p = hb + 96 * (n / 16) + 3 * (n % 16) + g8;
          if constexpr (F == Iq2::XS) {
            p[0] = bits[g8][n];
          } else {
            p[0] = bits[g8][2 * n];
            p[48] = bits[g8][2 * n + 1];
          }
        }
    // (d / 2 or / 8: the exponent less 1 or 3; a finite d)
    for (int r = 0; r < R; r++) put16(d + 2 * r, get16(src[r] + at));
    bf16_in_place(d, R);
    for (int r = 0; r < R; r++) {
      const uint16_t v = get16(d + 2 * r);
      if (v & 0x7FFF) put16(d + 2 * r, static_cast<uint16_t>(v - ((F == Iq2::XXS ? 1 : 3) << 7)));
    }
  }
}

/// IQ1_S: the grid masks of 4 x 64 entries (index: bits 0 .. 7 in ``low``, 8 .. 10 in ``high``) from their two planes
/// (A, B): 16 lookups of 128 entries (gathers and scalar loads take twice as long).
inline void iq1_lookup(__m512i (&a)[4], __m512i (&b)[4], const __m512i (&low)[4], const __m512i (&high)[4],
                       const uint8_t (&plane)[2][2048]) {
  __m512i part[4];
  for (int v = 0; v < 4; v++) {  // (index / 128)
    part[v] = _mm512_ternarylogic_epi64(_mm512_slli_epi16(high[v], 1), _mm512_srli_epi16(low[v], 7), _mm512_set1_epi8(1),
                                        0xF8);  // (a | b & c)
    a[v] = b[v] = _mm512_setzero_si512();
  }
  for (int p = 0; p < 16; p++) {
    const __m512i a0 = _mm512_load_si512(plane[0] + 128 * p), a1 = _mm512_load_si512(plane[0] + 128 * p + 64);
    const __m512i b0 = _mm512_load_si512(plane[1] + 128 * p), b1 = _mm512_load_si512(plane[1] + 128 * p + 64);
    for (int v = 0; v < 4; v++) {
      const __mmask64 m = _mm512_cmpeq_epi8_mask(part[v], _mm512_set1_epi8(static_cast<char>(p)));
      a[v] = _mm512_mask_mov_epi8(a[v], m, _mm512_permutex2var_epi8(a0, low[v], a1));
      b[v] = _mm512_mask_mov_epi8(b[v], m, _mm512_permutex2var_epi8(b0, low[v], b1));
    }
  }
}

/// IQ1_S (iq1.py): per super-block a unit of 2240 bytes (R <= 32 rows; rows past R zero), entries in panel order e =
/// 128 i + 32 l + 8 g + r (row 8 g + r's 8-k block 4 i + l): MK [e / 16][A 16 | B 16] the entries' grid masks
/// (``masks``: A | B << 8; rows past R: zero), SC [g][r][i' 4] the nibbles s | dneg << 3 of groups 2 i', 2 i' + 1, D
/// [row] bf16(d).
void tile_iq1s(uint8_t* t, const uint8_t* const* src, const uint16_t* masks, int R, int nsb) {
  alignas(64) uint8_t plane[2][2048];
  for (int n = 0; n < 2048; n++) {
    plane[0][n] = static_cast<uint8_t>(masks[n]);
    plane[1][n] = static_cast<uint8_t>(masks[n] >> 8);
  }
  // (blocks 4 i + l of two copies of 4 groups' 16 high bits each: bits 16 (i % 4) + 3 l ..)
  constexpr auto fields = [](int i) {
    uint64_t v = 0;
    for (int b = 0; b < 8; b++) v |= uint64_t(16 * (i + b / 4) + 3 * (b % 4)) << (8 * b);
    return static_cast<int64_t>(v);
  };
  const __m512i shifts = _mm512_broadcast_i32x4(_mm_set_epi64x(fields(2), fields(0)));
  for (int sb = 0; sb < nsb; sb++) {
    const size_t at = 50 * size_t(sb);
    uint8_t* u = t + 2240 * size_t(sb);
    for (int r0 = 0; r0 < R; r0 += 8) {
      const Rows8 g(src, r0, R);
      const Lanes qh = lanes(g, at + 34);
      __m512i low[4], high[4], a[4], b[4];  // ([blocks 8 k ..][row 8])
      for (int k = 0; k < 4; k++) {
        const Idx& idx = k % 2 ? Elements<1>::hi : Elements<1>::lo;
        low[k] = transpose(lanes(g, at + 2 + 16 * (k / 2)), idx);
        high[k] = transpose(each(qh, [&](__m512i x) {
          const __m512i half = k / 2 ? _mm512_unpackhi_epi64(x, x) : _mm512_unpacklo_epi64(x, x);
          return _mm512_and_si512(_mm512_multishift_epi64_epi8(shifts, half), _mm512_set1_epi8(7));
        }), idx);
      }
      iq1_lookup(a, b, low, high, plane);
      const __mmask64 live = 0x0101010101010101u * g.m;  // (rows past R: zero masks)
      for (int k = 0; k < 4; k++) {
        uint8_t* mk = u + 64 * (8 * k) + 32 * (r0 / 16) + r0 % 16;
        put_qwords(mk, 64, _mm512_maskz_mov_epi8(live, a[k]));
        put_qwords(mk + 16, 64, _mm512_maskz_mov_epi8(live, b[k]));
      }
    }
    for (int r = 0; r < R; r++) {  // (a group's 16 high bits: s, dneg in the top nibble)
      const uint8_t* b = src[r] + at;
      const uint32_t s = static_cast<uint32_t>(_pext_u64(get64(b + 34), 0xF000F000F000F000) |
                                               _pext_u64(get64(b + 42), 0xF000F000F000F000) << 16);
      std::memcpy(u + 2048 + 4 * r, &s, 4);
      put16(u + 2176 + 2 * r, get16(b));
    }
    bf16_in_place(u + 2176, R);
  }
}

/// IQ1_M (iq1.py): per super-block a unit of 1856 bytes (R <= 32 rows; rows past R zero), entries in IQ1_S's order: LO
/// [e] the grid indices' low bytes, HB [q 2][bit 4][m 16] u32 (bit n of word (q, b, m) = bit 8 + b of the index of entry
/// 512 q + 32 m + n; b 3: the block's delta negative), SC [g][r][i 8] the halves' scales s0 | s1 << 4, D [row] bf16 of
/// the fp16 of the scale words' top nibbles.
void tile_iq1m(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  for (int sb = 0; sb < nsb; sb++) {
    const size_t at = 56 * size_t(sb);
    uint8_t* u = t + 1856 * size_t(sb);
    __m512i bits[2][4];  // ([q][g] bytes [bit 4][m 16] of HB: 8 rows of block 16 q + m)
    for (int g8 = 0; g8 < 4; g8++) {
      const Rows8 g(src, 8 * g8, R);
      for (int c = 0; c < 2; c++) {  // (blocks 16 c ..)
        const Lanes x = lanes(g, at + 16 * c);
        put_qwords(u + 32 * (16 * c) + 8 * g8, 32, transpose(x, Elements<1>::lo));
        put_qwords(u + 32 * (16 * c + 8) + 8 * g8, 32, transpose(x, Elements<1>::hi));
      }
      // (a nibble per block: its index's bits 8 .. 10 and the delta's sign; per byte of two blocks 8 rows' bits, then
      // the bytes of bit b of block m from byte 4 (m % 2) + b of pair m / 2)
      static constexpr Idx back = [] {
        Idx idx{};
        for (int o = 0; o < 64; o++) idx[o] = static_cast<uint8_t>(8 * (o % 16 / 2) + 4 * (o % 2) + o / 16);
        return idx;
      }();
      const Lanes x = lanes(g, at + 32);
      for (int q = 0; q < 2; q++)  // (bytes [pair of blocks][row 8])
        bits[q][g8] = _mm512_permutexvar_epi8(load_idx(back), transpose_bits(transpose(x, q ? kBitRowsHi : kBitRowsLo)));
    }
    for (int q = 0; q < 2; q++) {
      const __m512i a = _mm512_unpacklo_epi8(bits[q][0], bits[q][1]), b = _mm512_unpackhi_epi8(bits[q][0], bits[q][1]);
      const __m512i c = _mm512_unpacklo_epi8(bits[q][2], bits[q][3]), d = _mm512_unpackhi_epi8(bits[q][2], bits[q][3]);
      uint8_t* hb = u + 1024 + 256 * q;
      put_lanes(hb, 64, _mm512_unpacklo_epi16(a, c));
      put_lanes(hb + 16, 64, _mm512_unpackhi_epi16(a, c));
      put_lanes(hb + 32, 64, _mm512_unpacklo_epi16(b, d));
      put_lanes(hb + 48, 64, _mm512_unpackhi_epi16(b, d));
    }
    for (int r = 0; r < R; r++) {  // (the scale words: 4 fields of 3 bits, a nibble of d)
      const uint64_t sw = get64(src[r] + at + 48);
      const uint64_t s = _pdep_u64(_pext_u64(sw, 0x0FFF0FFF0FFF0FFF), 0x7777777777777777);
      std::memcpy(u + 1536 + 8 * r, &s, 8);
      put16(u + 1792 + 2 * r, static_cast<uint16_t>(_pext_u64(sw, 0xF000F000F000F000)));
    }
    bf16_in_place(u + 1792, R);
  }
}

// ----------------------------------------------------------------------
// The 4-bit formats of 32-k groups, word-major
// ----------------------------------------------------------------------

/// IQ4_NL / IQ4_XS (iq4.py): per super-block a unit: the codes [32-k group i][step s 4][row group][row 8][4 B] (byte b of
/// word (i, s) = codes 8 s + 2 b and 8 s + 2 b + 1 of group i, the lower k in the low nibble), then IQ4_NL: d [i][row]
/// bf16; IQ4_XS: the scales' low nibbles [i][row], their high crumbs [i' 4][row] (nibble = crumb i' | crumb i' + 4 << 2),
/// d [row] bf16 (nibbles in pairs per byte, the first low). A block's codes are Q4_0's (IQ4_XS: its 8 groups' 16 bytes
/// side by side).
template <bool XS>
void tile_iq4(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  constexpr size_t B = XS ? 136 : 144;  // (a GGUF super-block's bytes)
  constexpr int stride = XS ? 16 : 18, q0 = XS ? 8 : 2;  // (group i's code bytes at q0 + stride i)
  for (int sb = 0; sb < nsb; sb++) {
    const size_t at = B * sb;
    uint8_t* u = t + B * R * sb;
    uint8_t* hd = u + 128 * size_t(R);
    for (int r0 = 0; r0 < R; r0 += 8) {
      const Rows8 g(src, r0, R);
      const Words c{reinterpret_cast<uint32_t*>(u) + r0, R, g.m};
      prefetch_next(g, at, B);
      for (int i = 0; i < 8; i++) {
        const WordPairs w = nibble_words(lanes(g, at + q0 + stride * i));
        c.put(4 * i, 4 * i + 1, w.lo);
        c.put(4 * i + 2, 4 * i + 3, w.hi);
      }
      if constexpr (XS) {
        // a block's first bytes: d | the high crumbs of scales 0 .. 7, 2 B | their low nibbles, 4 B. Bytes [byte][row
        // 8]: the nibbles' 4 | the crumbs' 2 | d; rows 2 m, 2 m + 1 share a byte of each nibble's 4
        static constexpr Idx bytes = [] {
          Idx idx{};
          for (int o = 0; o < 48; o++) idx[o] = static_cast<uint8_t>(16 * (o % 8) + std::array{4, 5, 6, 7, 2, 3}[o / 8]);
          for (int o = 0; o < 16; o++) idx[48 + o] = static_cast<uint8_t>(16 * (o / 2) + o % 2);
          return idx;
        }();
        const __m512i x = transpose(lanes(g, at), bytes);
        // (crumb nibbles i' = 0, 2 | 1, 3)
        const __m512i n = nibble_pairs(_mm512_mask_mov_epi64(x, 0x30, crumb_nibbles(x)));
        const __m512i order =
            _mm512_broadcast_i32x4(_mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15));
        alignas(64) uint32_t w[16];  // (nibble i's 4 bytes; crumb nibbles 0, 2, 1, 3)
        _mm512_store_si512(w, _mm512_shuffle_epi8(n, order));
        for (int i = 0; i < 8; i++) std::memcpy(hd + (size_t(i) * R + r0) / 2, w + i, 4);
        for (int i = 0; i < 4; i++)
          std::memcpy(hd + 4 * size_t(R) + (size_t(i) * R + r0) / 2, w + 8 + std::array{0, 2, 1, 3}[i], 4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(hd + 6 * size_t(R) + 2 * r0), _mm512_extracti32x4_epi32(x, 3));
      } else {
        const Lanes d = lanes_of([&](int r) { return strided16(g.p[r] + at, 18); });
        put_lanes(hd + 2 * r0, 2 * size_t(R), transpose(d, Elements<2>::lo));
        put_lanes(hd + 8 * size_t(R) + 2 * r0, 2 * size_t(R), transpose(d, Elements<2>::hi));
      }
    }
    if constexpr (XS)
      bf16_in_place(hd + 6 * size_t(R), R);
    else
      bf16_in_place(hd, 8 * size_t(R));
  }
}

/// The scale code of each UE4M3 byte (``formats.nvfp4``'s module docstring): 0 for a zero value (0x00, 0x7F: ggml's
/// NaN, 0x80), else (E + 11) 8 + f for the value d = 2^E (1 + f / 8) of ggml's ``ggml_ue4m3_to_fp32`` (half the UE4M3
/// value, bit 7 ignored).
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

/// 64 scale bytes -> their codes (``kNvScale``).
inline __m512i nvfp4_scales(__m512i x) {
  auto part = [](int k) { return _mm512_loadu_si512(kNvScale.data() + 64 * k); };
  const __m512i low = _mm512_permutex2var_epi8(part(0), x, part(1));
  const __m512i high = _mm512_permutex2var_epi8(part(2), x, part(3));
  return _mm512_mask_mov_epi8(low, _mm512_movepi8_mask(x), high);
}

/// Code bytes (two nibbles) -> the ranks of their values (``formats.nvfp4``'s module docstring): the signed nibble s of
/// the value among 0, 1, 2, 3, 4, 6, 8, 12 with its sign, -8 for -12.
inline __m512i nvfp4_ranks(__m512i x) {
  const __m512i rank = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 0, 15, 14, 13, 12, 11, 10, 8));
  const __m512i m = _mm512_set1_epi8(15);
  const __m512i lo = _mm512_shuffle_epi8(rank, _mm512_and_si512(x, m));
  const __m512i hi = _mm512_shuffle_epi8(rank, _mm512_and_si512(_mm512_srli_epi16(x, 4), m));
  return _mm512_or_si512(lo, _mm512_slli_epi16(hi, 4));
}

/// NVFP4 (nvfp4.py: IQ4_NL's tile geometry): per super-block a unit: the codes' ranks (``nvfp4_ranks``) [32-k group i]
/// [step s 4][row R] words (byte b of word (i, s) = codes 8 s + 2 b and 8 s + 2 b + 1 of group i, the lower k in the low
/// nibble), then the scale codes [16-k group j 16][row] (``kNvScale``). A GGUF block (64 k, 36 B): 4 UE4M3 scales, then
/// per 16-k group 8 code bytes (Q4_0's order: codes l and l + 8 in byte l).
void tile_nvfp4(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  for (int sb = 0; sb < nsb; sb++) {
    const size_t at = 144 * size_t(sb);
    uint8_t* u = t + at * R;
    uint8_t* hd = u + 128 * size_t(R);
    for (int r0 = 0; r0 < R; r0 += 8) {
      const Rows8 g(src, r0, R);
      const Words c{reinterpret_cast<uint32_t*>(u) + r0, R, g.m};
      prefetch_next(g, at, 144);
      for (int i = 0; i < 8; i++) {  // (its 16 code bytes: steps 0 (low nibbles), 1 (high) | 2, 3)
        const WordPairs w = nibble_words(each(lanes(g, at + 36 * (i / 2) + 4 + 16 * (i % 2)), nvfp4_ranks));
        c.put(4 * i, 4 * i + 2, w.lo);
        c.put(4 * i + 1, 4 * i + 3, w.hi);
      }
      const Lanes sc = lanes_of([&](int r) {
        const uint8_t* b = g.p[r] + at;
        return _mm_setr_epi32(get32(b), get32(b + 36), get32(b + 72), get32(b + 108));
      });
      put_qwords(hd + r0, R, nvfp4_scales(transpose(sc, Elements<1>::lo)));
      put_qwords(hd + 8 * size_t(R) + r0, R, nvfp4_scales(transpose(sc, Elements<1>::hi)));
    }
  }
}

/// MXFP4 (mxfp4.py: NVFP4's tile, its code words): per super-block a unit: the codes' ranks (``nvfp4_ranks``) [32-k
/// group i][step s 4][row R] words, then the exponent bytes [i 8][row] as the blocks hold them. A GGUF block (32 k,
/// 17 B): the E8M0 exponent, then 16 code bytes in Q4_0's order.
void tile_mxfp4(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  static constexpr Idx exponents = [] {  // (byte i < 8: block i's first byte of a super-block's 136)
    Idx idx{};
    for (int o = 0; o < 64; o++) idx[o] = static_cast<uint8_t>(17 * (o % 8));
    return idx;
  }();
  for (int sb = 0; sb < nsb; sb++) {
    const size_t at = 136 * size_t(sb);
    uint8_t* u = t + at * R;
    uint8_t* hd = u + 128 * size_t(R);
    for (int r0 = 0; r0 < R; r0 += 8) {
      const Rows8 g(src, r0, R);
      const Words c{reinterpret_cast<uint32_t*>(u) + r0, R, g.m};
      prefetch_next(g, at, 136);
      for (int i = 0; i < 8; i++) {  // (its 16 code bytes: steps 0, 1 (low nibbles) | 2, 3 (high))
        const WordPairs w = nibble_words(each(lanes(g, at + 17 * i + 1), nvfp4_ranks));
        c.put(4 * i, 4 * i + 1, w.lo);
        c.put(4 * i + 2, 4 * i + 3, w.hi);
      }
      const Lanes e = lanes_of([&](int r) {
        const uint8_t* b = g.p[r] + at;
        return _mm512_castsi512_si128(
            _mm512_permutex2var_epi8(_mm512_loadu_si512(b), load_idx(exponents), _mm512_loadu_si512(b + 64)));
      });
      put_qwords(hd + r0, R, transpose(e, Elements<1>::lo));
    }
  }
}

// ----------------------------------------------------------------------
// BFP16
// ----------------------------------------------------------------------

/// The bfp16ebs8 blocks of 16 values of 4 rows (``operators.bfp16.blocks``' rounding; finite values): m = the
/// mantissas (dword r of lane j: values 4 j .. of row r), e = the exponent bytes (dword r of lanes 2 b, 2 b + 1: block b
/// of row r).
struct Bfp16Rows {
  __m512i m, e;
};

inline Bfp16Rows bfp16_rows(const __m512 (&x)[4]) {
  // a value's key: its magnitude's bits, a positive one's plus 2^16, which carries into the exponent field exactly
  // where its 8-bit mantissa rounds up to 128 (from 127.5 on; a negative one stays at -128). The block's exponent is
  // that of its largest key; a largest key of 0 marks an all-zero block
  __m512i k[4];
  for (int r = 0; r < 4; r++) {
    const __m512i u = _mm512_castps_si512(x[r]), a = _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF));
    k[r] = _mm512_mask_add_epi32(a, _mm512_cmpgt_epi32_mask(u, _mm512_setzero_si512()), a, _mm512_set1_epi32(0x10000));
  }
  auto max2 = [](__m512i a, __m512i b) {
    return _mm512_max_epu32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
  };
  const __m512i a = _mm512_unpacklo_epi32(k[0], k[1]), b = _mm512_unpackhi_epi32(k[0], k[1]);
  const __m512i c = _mm512_unpacklo_epi32(k[2], k[3]), d = _mm512_unpackhi_epi32(k[2], k[3]);
  __m512i mx = max2(_mm512_max_epu32(a, b), _mm512_max_epu32(c, d));  // (dword r of each lane: its 4 values' largest)
  mx = _mm512_max_epu32(mx, _mm512_shuffle_i32x4(mx, mx, _MM_SHUFFLE(2, 3, 0, 1)));
  const __m512i e = _mm512_max_epu32(_mm512_srli_epi32(mx, 23), _mm512_set1_epi32(7));  // (at least 2^-120)
  const __m512i scale = _mm512_slli_epi32(_mm512_sub_epi32(_mm512_set1_epi32(260), e), 23);  // (2^(6 - (e - 127)))
  auto mant = [](__m512 v, __m512i s) {
    return _mm512_cvt_roundps_epi32(_mm512_mul_ps(v, _mm512_castsi512_ps(s)),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  };
  const __m512i m0 = mant(x[0], _mm512_shuffle_epi32(scale, _MM_PERM_AAAA));
  const __m512i m1 = mant(x[1], _mm512_shuffle_epi32(scale, _MM_PERM_BBBB));
  const __m512i m2 = mant(x[2], _mm512_shuffle_epi32(scale, _MM_PERM_CCCC));
  const __m512i m3 = mant(x[3], _mm512_shuffle_epi32(scale, _MM_PERM_DDDD));
  return {_mm512_packs_epi16(_mm512_packs_epi32(m0, m1), _mm512_packs_epi32(m2, m3)),
          _mm512_maskz_mov_epi32(_mm512_test_epi32_mask(mx, mx), e)};
}

/// The values of row r's blocks: m 2^(e - 133).
inline __m512 row_values(const Bfp16Rows& b, int r) {
  const __m128i row0 = _mm_setr_epi8(0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35, 48, 49, 50, 51);
  const __m128i at = _mm_add_epi8(row0, _mm_set1_epi8(static_cast<char>(4 * r)));
  const __m512i m = _mm512_cvtepi8_epi32(_mm512_castsi512_si128(_mm512_permutexvar_epi8(_mm512_castsi128_si512(at), b.m)));
  const __m512i block = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8);
  const __m512i e = _mm512_permutexvar_epi32(_mm512_add_epi32(block, _mm512_set1_epi32(r)), b.e);
  return _mm512_scalef_ps(_mm512_cvtepi32_ps(m), _mm512_cvtepi32_ps(_mm512_sub_epi32(e, _mm512_set1_epi32(133))));
}

/// BFP16 (bf16.py): 8 rows of [k8][row][exp, 8 int8] blocks. ``values(r, k)``: values 8 k .. 8 k + 15 of row r; ``lo``:
/// the rows' planes (0: bfp16(w), 1: bfp16(w - plane 0); w - plane 0 is exact in fp32).
template <class F>
inline void bfp16_tile(uint8_t* t, const uint8_t* lo, int R, int nsb, F values) {
  constexpr auto blocks = [](int b) {  // (4 rows' blocks b: 36 bytes)
    Idx idx{};
    for (int o = 0; o < 36; o++) {
      const int r = o / 9, j = o % 9 - 1, v = 8 * b + j;
      idx[o] = static_cast<uint8_t>(j < 0 ? 64 + 32 * b + 4 * r : 16 * (v / 4) + 4 * r + v % 4);
    }
    return idx;
  };
  static constexpr Idx b0 = blocks(0), b1 = blocks(1);
  const __mmask64 bytes = (1ull << 36) - 1;
  for (int k = 0; k < 32 * nsb; k += 2)
    for (int r0 = 0; r0 < R; r0 += 4) {
      __m512 x[4];
      for (int r = 0; r < 4; r++) x[r] = values(r0 + r, k);
      Bfp16Rows b = bfp16_rows(x);
      if (lo && get32(lo + r0)) {
        for (int r = 0; r < 4; r++)
          if (lo[r0 + r]) x[r] = _mm512_sub_ps(x[r], row_values(b, r));
        b = bfp16_rows(x);
      }
      uint8_t* out = t + (size_t(k) * R + r0) * 9;
      _mm512_mask_storeu_epi8(out, bytes, _mm512_permutex2var_epi8(b.m, load_idx(b0), b.e));
      _mm512_mask_storeu_epi8(out + 9 * size_t(R), bytes, _mm512_permutex2var_epi8(b.m, load_idx(b1), b.e));
    }
}

/// BFP16 of BF16 or F16 rows.
template <bool F16>
void tile_bfp16(uint8_t* t, const uint8_t* const* src, int R, int nsb) {
  bfp16_tile(t, nullptr, R, nsb, [&](int r, int k) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src[r] + 16 * k));
    return F16 ? _mm512_cvtph_ps(v) : from_bf16(v);
  });
}

/// BFP16 planes of F32 rows: row r's plane lo[r].
void tile_bfp16_f32(uint8_t* t, const uint8_t* const* src, const uint8_t* lo, int R, int nsb) {
  bfp16_tile(t, lo, R, nsb, [&](int r, int k) { return _mm512_loadu_ps(src[r] + 32 * k); });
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

void iq1s(uint8_t* t, const uint8_t* const* src, const TileAux& aux, int R, int nsb) {
  tile_iq1s(t, src, aux.iq1_masks, R, nsb);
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
     iq1s},
    {TileFormat::IQ1_M, "IQ1_M", 56, false, false, [](int R, int nsb) { return R <= 32 ? 1856 * size_t(nsb) : ~size_t(0); },
     plain<tile_iq1m>},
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
    {TileFormat::MXFP4, "MXFP4", 136, false, false,
     [](int R, int nsb) { return R % 8 ? ~size_t(0) : 136 * size_t(nsb) * R; }, plain<tile_mxfp4>},
    {TileFormat::Q5_0, "Q5_0", 176, true, false, [](int R, int nsb) { return 176 * size_t(nsb) * R; },
     plain<tile_q5_0<false>>},
    {TileFormat::Q5_1, "Q5_1", 192, true, false, [](int R, int nsb) { return 192 * size_t(nsb) * R; },
     plain<tile_q5_0<true>>},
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

/// Prefetch the cache lines of n bytes from byte ``at`` on of each row (null: a zero row).
inline void prefetch_rows(const uint8_t* const* rows, int count, size_t at, size_t n) {
  for (int r = 0; r < count; r++) {
    if (!rows[r]) continue;
    const uint8_t* p = rows[r] + at;
    for (const uint8_t* q = p - reinterpret_cast<uintptr_t>(p) % 64; q < p + n; q += 64)
      _mm_prefetch(reinterpret_cast<const char*>(q), _MM_HINT_T0);
  }
}

/// A block of 32 weights that add up to n 2^e (``PackBlock::digits``), as a GGUF file holds it: at most ``most`` = |n| at
/// e in lo .. hi.
struct DigitBlocks {
  size_t bytes;
  int most, lo, hi;
  void (*put)(uint8_t* b, int n, int e);
};

/// 32 weights of m, one of n % m and zeros, n at most 32 m: each by put(i, value).
template <class F>
inline void deal_units(int n, int m, F put) {
  const int s = n < 0 ? -1 : 1;
  n = std::abs(n);
  for (int i = 0; i < 32; i++, n -= std::min(n, m)) put(i, s * std::min(n, m));
}

inline uint16_t fp16_power(int e) { return static_cast<uint16_t>((e + 15) << 10); }  // (2^e, e -14 .. 15)

constexpr DigitBlocks kDigitsMxfp4 = {17, 360, -126, 126, [](uint8_t* b, int n, int e) {
  // (w = v 2^(x - 128), v of 0, 1, 2, 3, 4, 6, 8, 12 by code: at most 30 of 12, the rest of two values)
  static constexpr uint8_t two[12][2] = {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0}, {4, 1}, {5, 0}, {5, 1}, {6, 0}, {6, 1},
                                         {6, 2}, {6, 3}};
  uint8_t code[32] = {};
  const int a = std::abs(n);
  std::fill_n(code, a / 12, uint8_t(7));
  code[30] = two[a % 12][0], code[31] = two[a % 12][1];
  b[0] = static_cast<uint8_t>(e + 128);
  for (int i = 0; i < 16; i++) {
    const auto half = [&](int j) { return code[j] | (n < 0 && code[j] ? 8 : 0); };
    b[1 + i] = static_cast<uint8_t>(half(i) | half(i + 16) << 4);
  }
}};
/// GGUF's blocks of w = d (q - Z) (M: d q + m, with m = -Z d), 4-bit codes (Z 8) or 5-bit ones (Z 16): d (and m) fp16, the 5-bit
/// codes' high bits (a u32), the low nibbles (byte i: codes i, i + 16).
template <int Z, bool M>
void put_ggml(uint8_t* b, int n, int e) {
  put16(b, fp16_power(e));
  if constexpr (M) put16(b + 2, 0x8000 | fp16_power(e + std::countr_zero(unsigned(Z))));
  uint8_t* const codes = b + (M ? 4 : 2);
  uint8_t* const low = codes + (Z == 16 ? 4 : 0);
  uint32_t high = 0;
  std::memset(low, 0, 16);
  deal_units(n, Z - 1, [&](int i, int v) {
    high |= uint32_t(v + Z) >> 4 << i;
    low[i % 16] |= static_cast<uint8_t>(((v + Z) & 15) << (i / 16 * 4));
  });
  if constexpr (Z == 16) std::memcpy(codes, &high, 4);
}
constexpr DigitBlocks kDigitsQ4_0 = {18, 32 * 7, -14, 15, put_ggml<8, false>};
constexpr DigitBlocks kDigitsQ4_1 = {20, 32 * 7, -14, 12, put_ggml<8, true>};
constexpr DigitBlocks kDigitsQ5_0 = {22, 32 * 15, -14, 15, put_ggml<16, false>};
constexpr DigitBlocks kDigitsQ5_1 = {24, 32 * 15, -14, 11, put_ggml<16, true>};
constexpr DigitBlocks kDigitsQ8_0 = {34, 32 * 127, -14, 15, [](uint8_t* b, int n, int e) {
  put16(b, fp16_power(e));
  deal_units(n, 127, [&](int i, int v) { b[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(v)); });
}};

const DigitBlocks* digit_blocks(TileFormat f) {
  switch (f) {
    case TileFormat::MXFP4: return &kDigitsMxfp4;
    case TileFormat::Q4_0: return &kDigitsQ4_0;
    case TileFormat::Q4_1: return &kDigitsQ4_1;
    case TileFormat::Q5_0: return &kDigitsQ5_0;
    case TileFormat::Q5_1: return &kDigitsQ5_1;
    case TileFormat::Q8_0: return &kDigitsQ8_0;
    default: return nullptr;
  }
}

/// n bytes of a row's padding (zeros) as the digits of v from digit ``first`` on (``PackBlock::digits``).
void put_digits(uint8_t* p, size_t n, const DigitBlocks& d, double v, int first) {
  const int blocks = static_cast<int>(n / d.bytes);
  for (int j = 0; j < first + blocks && v != 0; j++) {
    int e = std::max(std::ilogb(v) - (std::bit_width(unsigned(d.most)) - 1), d.lo);
    while (std::abs(std::nearbyint(std::ldexp(v, -e))) > d.most) e++;
    if (e > d.hi) throw Error(std::format("pack_tiles: a padding digit of {}", v));
    const int m = static_cast<int>(std::nearbyint(std::ldexp(v, -e)));
    if (j >= first && m) d.put(p + (j - first) * d.bytes, m, e);
    v -= std::ldexp(m, e);
  }
}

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
        (b.k_bytes && (b.k_bytes > row_bytes || b.k0 + b.k_bytes > b.row_stride || b.pair || f32)) ||
        (b.bias && (b.R > 16 || b.pair || b.qt || f32 || fi.used_bytes(b.R, b.nsb) + 64 * size_t(b.G) > b.S)) ||
        (b.digits && (!digit_blocks(b.fmt) || b.pair || b.qt || b.digit0 < 0 || !b.k_bytes ||
                      b.k_bytes % digit_blocks(b.fmt)->bytes ||
                      b.k_bytes <= (b.G > 1 ? 0 : size_t(b.n_kc - 1) * b.nsb * fi.block_bytes))))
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
      const uint8_t *rows_a[256], *rows_b[256], **base = rows_a, **next = rows_b;  // (this row tile's rows, the next's)
      uint8_t lo_a[256], lo_b[256], *lo = lo_a, *next_lo = lo_b;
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
      const int qg = b.qt ? b.nsb / b.qt : 1;
      row_bases(it.t0, base, lo);
      for (int64_t rt = it.t0; rt < it.t0 + it.nt; rt++, std::swap(base, next), std::swap(lo, next_lo)) {
        const bool more = rt + 1 < it.t0 + it.nt;
        row_bases(rt + 1, next, next_lo);
        const int odd = b.pair ? int(rt % 2) : 0;
        // (the tail tile of a pair: packed with its first row tile's; of a group: after its last row tile's)
        const int chunks = b.n_kc - (b.qt || odd ? 1 : 0);
        for (int kc = 0; kc < chunks; kc++) {
          const size_t chunk = size_t(b.nsb) * bb, at = kc * chunk;  // (the chunk's first byte in a row)
          // (the next tile's rows on their way from DRAM while this one is packed: a packer is faster than its loads)
          const bool last = kc + 1 == chunks;
          if ((!last || b.qt) && at + chunk < kb)  // (qt: the group's tail tile reads the row's last super-blocks)
            prefetch_rows(base, tile_rows, at + chunk, std::min(kb - at - chunk, chunk));
          if (last && more) prefetch_rows(next, tile_rows, 0, std::min(kb, chunk));
          if (b.pair && !odd && kc == b.n_kc - 2) prefetch_rows(next, tile_rows, at + chunk, kb - at - chunk);
          if (b.pair && kc == b.n_kc - 1) {  // [this row tile's last nsb / 2 super-blocks | the next one's] per tile row
            const int h = b.nsb / 2;
            if (part->size() < size_t(b.R) * b.nsb * bb) part->assign(size_t(b.R) * b.nsb * bb, 0);
            for (int r = 0; r < b.R; r++) {
              uint8_t* p = part->data() + size_t(r) * b.nsb * bb;
              std::memcpy(p, base[r] ? base[r] + at : kZeroRow, h * bb);
              std::memcpy(p + h * bb, next[r] ? next[r] + at : kZeroRow, h * bb);
              src[r] = p;
            }
            fi.pack(tile.get(), src, TileAux{lo, opt.iq1_masks}, b.R, b.nsb);
            memory::stream_copy(col + (b.tile0 + rt / 2 * (2 * b.n_kc - 1) + kc) * b.S, tile.get(), b.S);
            continue;
          }
          // (the padding of row entry e, n bytes, as its value's digits)
          const auto digits = [&](uint8_t* p, size_t n, int e) {
            const int64_t i = b.digits && kc + 1 == b.n_kc ? b.rows[it.col * b.n + rt * tile_rows + e] : -1;
            if (i >= 0) put_digits(p, n, *digit_blocks(b.fmt), b.digits[i], b.digit0);
          };
          // (the chunk's bytes of a row: its super-blocks, a slice's last part of one)
          const size_t have = std::min(kb - std::min(kb, at), chunk);
          if ((have < b.nsb * bb || b.G > 1) && part->size() < size_t(b.R) * b.nsb * bb)
            part->assign(size_t(b.R) * b.nsb * bb, 0);
          for (int r = 0; r < b.R; r++) {
            if (b.G > 1) {  // (a tile row of G rows of nsb / G super-blocks)
              uint8_t* p = part->data() + size_t(r) * b.nsb * bb;
              const size_t gb = size_t(b.nsb) * bb / b.G;
              for (int j = 0; j < b.G; j++) {
                std::memcpy(p + j * gb, base[b.G * r + j] ? base[b.G * r + j] : kZeroRow, kb);
                std::memset(p + j * gb + kb, 0, gb - kb);
                digits(p + j * gb + kb, gb - kb, b.G * r + j);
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
              digits(p + have, b.nsb * bb - have, r);
              src[r] = p;
            }
          }
          fi.pack(tile.get(), src, TileAux{lo, opt.iq1_masks}, b.R, b.nsb);
          const int64_t g = b.kc_group;
          const int64_t idx = b.pair ? b.tile0 + rt / 2 * (2 * b.n_kc - 1) + (odd ? b.n_kc : 0) + kc
                              : b.qt ? b.tile0 + rt / qg * (qg * (b.n_kc - 1) + 1) + rt % qg * (b.n_kc - 1) + kc
                              : b.tile0 >= 0 ? b.tile0 + rt * b.n_kc + kc : (kc / g * b.n_rt + b.rt0 + rt) * g + kc % g;
          const bool bias = b.bias && kc + 1 == b.n_kc;
          if (bias) {  // (the row tile's biases into its last tile's end)
            const int64_t* rows = b.rows + it.col * b.n + rt * tile_rows;
            float* end = reinterpret_cast<float*>(tile.get() + b.S);
            for (int e = 0; e < tile_rows; e++) end[e / b.G - 16 * (e % b.G + 1)] = rows[e] >= 0 ? b.bias[rows[e]] : 0.0f;
          }
          memory::stream_copy(col + idx * b.S, tile.get(), b.S);
          if (bias) std::memset(tile.get() + b.S - 64 * size_t(b.G), 0, 64 * size_t(b.G));
        }
        if (b.qt && (rt % qg == qg - 1 || rt + 1 == tiles)) {
          // the group's tail tile: per tile row its row tiles' last qt super-blocks
          const int64_t g0 = rt / qg * qg, m = rt + 1 - g0;
          const size_t row = size_t(b.nsb) * bb, ts = size_t(b.qt) * bb, at = size_t(b.n_kc - 1) * row;
          part->assign(size_t(b.R) * row, 0);
          uint8_t tlo[256] = {};
          for (int64_t j = 0; j < m; j++) {
            row_bases(g0 + j, base, lo);  // (this row tile's rows are done with)
            for (int r = 0; r < b.R; r++) {
              if (!base[r]) continue;
              std::memcpy(part->data() + r * row + j * ts, base[r] + at, ts);
              tlo[r] = lo[r];  // (F32 planes: a tile row's plane is the same in every row tile of the group)
            }
          }
          for (int r = 0; r < b.R; r++) src[r] = part->data() + r * row;
          fi.pack(tile.get(), src, TileAux{tlo, opt.iq1_masks}, b.R, b.nsb);
          const int64_t idx = b.tile0 + g0 / qg * (qg * (b.n_kc - 1) + 1) + m * (b.n_kc - 1);
          memory::stream_copy(col + idx * b.S, tile.get(), b.S);
        }
      }
    });
  });
}

}  // namespace artlite
