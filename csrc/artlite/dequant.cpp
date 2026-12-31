// GGUF rows dequantized on the host (``gguf_model.GGUFFile.rows``: a decode step's embedding lookup), the fp32
// operations of ``gguf_model.QTensor.dequantize`` in their order: compiled with -ffp-contract=off (CMakeLists.txt);
// bf16 rows quantized to Q8_0 (a weight image's copy of a BF16 matrix in a format its cores read).

#include "artlite/dequant.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "artlite/error.h"
#include "platform.h"

namespace artlite {

namespace {

float f16(const uint8_t* p) {
  uint16_t h;
  std::memcpy(&h, p, 2);
  const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
  if (e == 31) return std::bit_cast<float>(s | 0x7F800000u | m << 13);
  if (e) return std::bit_cast<float>(s | (e + 112) << 23 | m << 13);
  const float v = float(m) * 0x1p-24f;  // (subnormal: m 2^-24, exact)
  return s ? -v : v;
}

// fp32 -> fp16 bits, rounded to nearest even
uint16_t to_f16(float f) {
  const uint32_t x = std::bit_cast<uint32_t>(f), s = (x >> 16) & 0x8000, a = x & 0x7FFFFFFF;
  if (a >= 0x7F800000) return uint16_t(s | 0x7C00 | (a > 0x7F800000 ? 0x200 : 0));
  if (a >= 0x477FF000) return uint16_t(s | 0x7C00);  // (65520 and up: infinity)
  if (a < 0x38800000) return uint16_t(s | uint32_t(std::nearbyint(std::bit_cast<float>(a) * 0x1p24f)));  // (subnormal)
  return uint16_t(s | (a - 0x38000000 + 0xFFF + ((a >> 13) & 1)) >> 13);
}

// Q4_0 (18 B per 32): w = (q - 8) d; values 0 .. 15 the low nibbles, 16 .. 31 the high
void q4_0(const uint8_t* b, float* o) {
  const float d = f16(b);
  for (int j = 0; j < 32; j++) {
    const int q = j < 16 ? b[2 + j] & 15 : b[2 + j - 16] >> 4;
    o[j] = (float(q) - 8.0f) * d;
  }
}

// Q4_1 (20 B per 32): w = d q + m; q as Q4_0's
void q4_1(const uint8_t* b, float* o) {
  const float d = f16(b), m = f16(b + 2);
  for (int j = 0; j < 32; j++) {
    const int q = j < 16 ? b[4 + j] & 15 : b[4 + j - 16] >> 4;
    o[j] = d * float(q) + m;
  }
}

// Q5_0 (22 B per 32): w = (q - 16) d / Q5_1 (24 B, m after d): w = d q + m; a u32 of the values' high bits (bit j:
// value j's), then the low nibbles as Q4_0's
template <bool M>
void q5_01(const uint8_t* b, float* o) {
  const float d = f16(b), m = M ? f16(b + 2) : 0.0f;
  const uint8_t* lo = b + (M ? 8 : 6);
  uint32_t hi;
  std::memcpy(&hi, lo - 4, 4);
  for (int j = 0; j < 32; j++) {
    const int q = (j < 16 ? lo[j] & 15 : lo[j - 16] >> 4) | ((hi >> j) & 1) << 4;
    o[j] = M ? d * float(q) + m : (float(q) - 16.0f) * d;
  }
}

// Q8_0 (34 B per 32): w = d q, q int8
void q8_0(const uint8_t* b, float* o) {
  const float d = f16(b);
  for (int j = 0; j < 32; j++) o[j] = d * float(int8_t(b[2 + j]));
}

// Q2_0 (18 B per 64): w = (q - 1) d, q in two bits: value j bits 2 (j % 4) of byte 2 + j / 4
void q2_0(const uint8_t* b, float* o) {
  const float d = f16(b);
  for (int j = 0; j < 64; j++) o[j] = (float((b[2 + j / 4] >> (2 * (j & 3))) & 3) - 1.0f) * d;
}

// Q4_K (144 B per 256) / Q5_K (176 B: the high bits qh after the scales): w = q (d sc_g) - dmin mn_g, group g = 2
// chunk + half of 32 values; Q5_K: bit g of qh[l] is the high bit of value l of group g
template <bool Q5>
void q45_k(const uint8_t* b, float* o) {
  const float d = f16(b), dmin = f16(b + 2);
  const uint8_t *lo = b + 4, *hi = b + 8, *top = b + 12, *qh = b + 16, *qs = b + (Q5 ? 48 : 16);
  for (int g = 0; g < 8; g++) {
    const int sc = g < 4 ? lo[g] & 63 : (top[g - 4] & 15) | (lo[g - 4] >> 6) << 4;
    const int mn = g < 4 ? hi[g] & 63 : (top[g - 4] >> 4) | (hi[g - 4] >> 6) << 4;
    const float dsc = d * float(sc), dmn = dmin * float(mn);
    for (int l = 0; l < 32; l++) {
      const uint8_t c = qs[32 * (g >> 1) + l];
      const int q = (g & 1 ? c >> 4 : c & 15) | (Q5 ? ((qh[l] >> g) & 1) << 4 : 0);
      const float t = float(q) * dsc;
      o[32 * g + l] = t - dmn;
    }
  }
}

// Q6_K (210 B per 256): w = (q - 32) (sc_j d), value 128 h + 32 jj + l: low nibble (jj < 2) or high of ql[64 h + 32
// (jj & 1) + l], crumb jj of qh[32 h + l]; sc per 16 values
void q6_k(const uint8_t* b, float* o) {
  const uint8_t *ql = b, *qh = b + 128;
  const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
  const float d = f16(b + 208);
  for (int h = 0; h < 2; h++)
    for (int jj = 0; jj < 4; jj++) {
      const uint8_t* c = ql + 64 * h + 32 * (jj & 1);
      const uint8_t* e = qh + 32 * h;
      const int sh = jj < 2 ? 0 : 4;
      float* out = o + 128 * h + 32 * jj;
      const float s0 = float(sc[8 * h + 2 * jj]) * d, s1 = float(sc[8 * h + 2 * jj + 1]) * d;
      for (int l = 0; l < 32; l++) {
        const int q = (((c[l] >> sh) & 15) | ((e[l] >> (2 * jj)) & 3) << 4) - 32;
        out[l] = float(q) * (l < 16 ? s0 : s1);
      }
    }
}

// Q3_K (110 B per 256): w = (d sc_j) (q - 4), j = the 16-value sub-block; value 128 n + 32 j + 16 h + l: crumb j of
// qs[32 n + 16 h + l], high bit 4 n + j of hmask[16 h + l]; the 6-bit scales sc + 32: low nibbles of bytes 0 .. 7
// (scales 0 .. 7) then their high nibbles, the high crumbs of scale 4 k + i in bits 2 k of byte 8 + i
void q3_k(const uint8_t* b, float* o) {
  const uint8_t *hm = b, *qs = b + 32, *s = b + 96;
  const float d = f16(b + 108);
  for (int e = 0; e < 256; e++) {
    const int n = e >> 7, j = (e >> 5) & 3, hl = e & 31, sb = e >> 4;
    const int lo = sb < 8 ? s[sb] & 15 : s[sb - 8] >> 4, hi = (s[8 + (sb & 3)] >> (2 * (sb >> 2))) & 3;
    const int q = ((qs[32 * n + hl] >> (2 * j)) & 3) | (((hm[hl] >> (4 * n + j)) & 1) << 2);
    const float a = d * float((lo | hi << 4) - 32);
    o[e] = a * (float(q) - 4.0f);
  }
}

// IQ4_NL / IQ4_XS's 16 values (ggml's kvalues_iq4nl)
constexpr int8_t IQ4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// IQ4_NL (18 B per 32): w = d IQ4[q]; q as Q4_0's
void iq4_nl(const uint8_t* b, float* o) {
  const float d = f16(b);
  for (int j = 0; j < 32; j++) o[j] = d * float(IQ4[j < 16 ? b[2 + j] & 15 : b[2 + j - 16] >> 4]);
}

// IQ4_XS (136 B per 256): w = (d (ls_g - 32)) IQ4[q], ls_g = nibble g % 2 of byte 4 + g / 2 | (crumb g of the u16 at
// byte 2) << 4; a 32-group's codes as Q4_0's in its 16 bytes from 8 + 16 g
void iq4_xs(const uint8_t* b, float* o) {
  const float d = f16(b);
  const int sh = b[2] | b[3] << 8;
  for (int g = 0; g < 8; g++) {
    const int ls = ((b[4 + g / 2] >> (4 * (g & 1))) & 15) | ((sh >> (2 * g)) & 3) << 4;
    const float dl = d * float(ls - 32);
    const uint8_t* q = b + 8 + 16 * g;
    for (int j = 0; j < 32; j++) o[32 * g + j] = dl * float(IQ4[j < 16 ? q[j] & 15 : q[j - 16] >> 4]);
  }
}

// UE4M3 -> fp32 as ggml_ue4m3_to_fp32: half the value (bits 6-3 the exponent, bias 7; subnormals at 0), 0x7F (its NaN)
// as 0, bit 7 ignored
float ue4m3_half(uint8_t x) {
  if (x == 0 || x == 0x7F) return 0.0f;
  const int e = (x >> 3) & 15, m = x & 7;
  return (e ? std::ldexp(1.0f + float(m) / 8.0f, e - 7) : std::ldexp(float(m), -9)) * 0.5f;
}

// ggml's kvalues_mxfp4: twice the E2M1 values of the codes
constexpr int8_t MXFP4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// NVFP4 (36 B per 64): 4 UE4M3 scales, then per 16-group 8 bytes of codes (Q4_0's order); w = MXFP4[q] d
void nvfp4(const uint8_t* b, float* o) {
  for (int s = 0; s < 4; s++) {
    const float d = ue4m3_half(b[s]);
    const uint8_t* q = b + 4 + 8 * s;
    for (int j = 0; j < 16; j++) o[16 * s + j] = float(MXFP4[j < 8 ? q[j] & 15 : q[j - 8] >> 4]) * d;
  }
}

// MXFP4 (17 B per 32): the block's E8M0 exponent e, then the codes in Q4_0's order; w = MXFP4[q] 2^(e - 128) (half the
// scale's value: the table holds twice the codes')
void mxfp4(const uint8_t* b, float* o) {
  const float d = std::ldexp(1.0f, int(b[0]) - 128);
  for (int j = 0; j < 32; j++) o[j] = float(MXFP4[j < 16 ? b[1 + j] & 15 : b[1 + j - 16] >> 4]) * d;
}

// The plain types, a value per "block": F32, F16, BF16 (its bits, the high half of the fp32 value)
void f32(const uint8_t* b, float* o) { std::memcpy(o, b, 4); }
void f16_1(const uint8_t* b, float* o) { *o = f16(b); }
void bf16(const uint8_t* b, float* o) {
  uint16_t h;
  std::memcpy(&h, b, 2);
  *o = std::bit_cast<float>(uint32_t(h) << 16);
}

struct Type {
  std::string_view name;
  size_t per, bytes;  // values and bytes of a block
  void (*block)(const uint8_t*, float*);
};
constexpr Type TYPES[] = {{"F32", 1, 4, f32},       {"F16", 1, 2, f16_1},          {"BF16", 1, 2, bf16},
                          {"Q4_0", 32, 18, q4_0},   {"Q4_1", 32, 20, q4_1},        {"Q8_0", 32, 34, q8_0},
                          {"Q5_0", 32, 22, q5_01<false>}, {"Q5_1", 32, 24, q5_01<true>}, {"Q2_0", 64, 18, q2_0},
                          {"Q3_K", 256, 110, q3_k}, {"Q4_K", 256, 144, q45_k<false>}, {"Q5_K", 256, 176, q45_k<true>},
                          {"Q6_K", 256, 210, q6_k},   {"IQ4_NL", 32, 18, iq4_nl},    {"IQ4_XS", 256, 136, iq4_xs},
                          {"MXFP4", 32, 17, mxfp4},   {"NVFP4", 64, 36, nvfp4}};

const Type* type_of(std::string_view qtype) {
  for (const Type& t : TYPES)
    if (t.name == qtype) return &t;
  return nullptr;
}

void rows_of(const Type* t, const uint8_t* raw, size_t r0, size_t r1, size_t row_bytes, size_t cols, float* out) {
  for (size_t r = r0; r < r1; r++)
    for (size_t k = 0; k < cols / t->per; k++) t->block(raw + r * row_bytes + k * t->bytes, out + r * cols + k * t->per);
}

}  // namespace

bool dequant_supported(std::string_view qtype) { return type_of(qtype) != nullptr; }

void dequant_rows(std::string_view qtype, const uint8_t* raw, size_t n, size_t row_bytes, size_t cols, float* out) {
  const Type* t = type_of(qtype);
  if (!t) throw Error("dequant_rows: no native " + std::string(qtype));
  if (cols % t->per || cols / t->per * t->bytes > row_bytes)
    throw Error("dequant_rows: " + std::to_string(cols) + " columns of rows of " + std::to_string(row_bytes) + " B");
  // (a prompt's rows on threads of 64 rows at least: a decode step's one row on the caller's)
  const size_t nt = std::min<size_t>(n / 64, std::max(1u, std::thread::hardware_concurrency() / 2));
  if (nt <= 1) {
    rows_of(t, raw, 0, n, row_bytes, cols, out);
    return;
  }
  std::vector<std::thread> ts;
  for (size_t i = 0; i < nt; i++)
    ts.emplace_back(platform::unpinned(&rows_of), t, raw, n * i / nt, n * (i + 1) / nt, row_bytes, cols, out);
  for (auto& th : ts) th.join();
}

void quantize_q8_0(const uint16_t* bf16, size_t n, size_t cols, uint8_t* out) {
  if (cols % 32) throw Error("quantize_q8_0: " + std::to_string(cols) + " columns (blocks of 32)");
  const size_t blocks = n * cols / 32;
  auto run = [&](size_t b0, size_t b1) {
    for (size_t b = b0; b < b1; b++) {
      float v[32], amax = 0.0f;
      for (int j = 0; j < 32; j++) {
        v[j] = std::bit_cast<float>(uint32_t(bf16[32 * b + j]) << 16);
        amax = std::max(amax, std::fabs(v[j]));
      }
      const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
      uint8_t* o = out + 34 * b;
      const uint16_t h = to_f16(d);
      std::memcpy(o, &h, 2);
      for (int j = 0; j < 32; j++) o[2 + j] = uint8_t(int8_t(std::round(v[j] * id)));
    }
  };
  const size_t nt = std::min<size_t>(blocks / 4096, std::max(1u, std::thread::hardware_concurrency() / 2));
  if (nt <= 1) {
    run(0, blocks);
    return;
  }
  std::vector<std::thread> ts;
  for (size_t i = 0; i < nt; i++) ts.emplace_back(platform::unpinned(run), blocks * i / nt, blocks * (i + 1) / nt);
  for (auto& th : ts) th.join();
}

}  // namespace artlite
