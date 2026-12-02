// Derived from PyTorch's CPU normal distribution (aten/src/ATen/native/cpu/DistributionTemplates.h: normal_fill,
// normal_fill_16_AVX2; aten/src/ATen/core/MT19937RNGEngine.h; aten/src/ATen/core/TransformationHelper.h's
// uniform_real) and from avx_mathfun.h's log256_ps and sincos256_ps (as PyTorch ships it in
// aten/src/ATen/native/cpu/avx_mathfun.h). Modified for Artlite: see LICENSE in this directory.
//
// PyTorch: Copyright (c) 2016- Facebook, Inc (Adam Paszke) and the other contributors listed in LICENSE.
//
// avx_mathfun.h:
//   AVX implementation of sin, cos, sincos, exp and log
//
//   Based on "sse_mathfun.h", by Julien Pommier
//   http://gruntthepeon.free.fr/ssemath/
//
//   Copyright (C) 2012 Giovanni Garberoglio
//   Interdisciplinary Laboratory for Computational Science (LISC)
//   Fondazione Bruno Kessler and University of Trento
//   via Sommarive, 18
//   I-38123 Trento (Italy)
//
//  This software is provided 'as-is', without any express or implied
//  warranty.  In no event will the authors be held liable for any damages
//  arising from the use of this software.
//
//  Permission is granted to anyone to use this software for any purpose,
//  including commercial applications, and to alter it and redistribute it
//  freely, subject to the following restrictions:
//
//  1. The origin of this software must not be misrepresented; you must not
//     claim that you wrote the original software. If you use this software
//     in a product, an acknowledgment in the product documentation would be
//     appreciated but is not required.
//  2. Altered source versions must be plainly marked as such, and must not be
//     misrepresented as being the original software.
//  3. This notice may not be removed or altered from any source distribution.
//
//  (this is the zlib license)
//
// The arithmetic is the one PyTorch's x86 binaries run: GCC builds them with floating-point contraction, which fuses
// some of avx_mathfun.h's multiply / add pairs into FMAs. This file is compiled without contraction
// (csrc/CMakeLists.txt) and spells those FMAs out, so each operation rounds where PyTorch's does: the polynomials'
// multiply-adds, in the log y z + e q1 (e q1 rounded first) and e q2 + x, in sincos the three-part range reduction,
// in the cosine y z - z / 2, in the sine y x + x.

#include "artlite/torch_randn.h"

#include <immintrin.h>

#include <cstdint>

#include "artlite/error.h"

namespace artlite {
namespace {

/// The generator's engine (MT19937RNGEngine.h): mt19937 with a 32-bit seed.
class Mt19937 {
 public:
  explicit Mt19937(uint32_t seed) {
    s_[0] = seed;
    for (uint32_t k = 1; k < N; ++k) s_[k] = 1812433253u * (s_[k - 1] ^ (s_[k - 1] >> 30)) + k;
  }

  uint32_t operator()() {
    if (i_ >= N) twist();
    uint32_t y = s_[i_++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    return y ^ (y >> 18);
  }

 private:
  static constexpr uint32_t N = 624, M = 397;

  void twist() {
    for (uint32_t k = 0; k < N; ++k) {
      const uint32_t y = (s_[k] & 0x80000000u) | (s_[(k + 1) % N] & 0x7fffffffu);
      s_[k] = s_[(k + M) % N] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
    }
    i_ = 0;
  }

  uint32_t s_[N];
  uint32_t i_ = N;
};

/// uniform_real_distribution<float>(0, 1): a draw's low 24 bits times 2^-24.
float uniform(Mt19937& g) { return static_cast<float>(g() & 0xffffffu) * 0x1p-24f; }

__m256 ps(float v) { return _mm256_set1_ps(v); }
__m256 bits(uint32_t v) { return _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(v))); }

/// log256_ps.
__m256 log256(__m256 x) {
  const __m256 one = ps(1.0f);
  const __m256 invalid = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LE_OS);
  x = _mm256_max_ps(x, bits(0x00800000u));  // (denormals cut off)
  __m256i imm0 = _mm256_srli_epi32(_mm256_castps_si256(x), 23);
  x = _mm256_or_ps(_mm256_and_ps(x, bits(~0x7f800000u)), ps(0.5f));  // (the mantissa in [0.5, 1))
  imm0 = _mm256_sub_epi32(imm0, _mm256_set1_epi32(0x7f));
  __m256 e = _mm256_add_ps(_mm256_cvtepi32_ps(imm0), one);
  const __m256 mask = _mm256_cmp_ps(x, ps(0.707106781186547524f), _CMP_LT_OS);  // (x < sqrt(1/2): e - 1, 2 x - 1)
  const __m256 tmp = _mm256_and_ps(x, mask);
  x = _mm256_sub_ps(x, one);
  e = _mm256_sub_ps(e, _mm256_and_ps(one, mask));
  x = _mm256_add_ps(x, tmp);
  const __m256 z = _mm256_mul_ps(x, x);
  __m256 y = ps(7.0376836292E-2f);
  for (const float p : {-1.1514610310E-1f, 1.1676998740E-1f, -1.2420140846E-1f, 1.4249322787E-1f, -1.6668057665E-1f,
                        2.0000714765E-1f, -2.4999993993E-1f, 3.3333331174E-1f})
    y = _mm256_fmadd_ps(y, x, ps(p));
  y = _mm256_mul_ps(y, x);
  y = _mm256_fmadd_ps(y, z, _mm256_mul_ps(e, ps(-2.12194440e-4f)));
  y = _mm256_sub_ps(y, _mm256_mul_ps(z, ps(0.5f)));
  x = _mm256_add_ps(x, y);
  x = _mm256_fmadd_ps(e, ps(0.693359375f), x);
  return _mm256_or_ps(x, invalid);  // (a nonpositive argument: NaN)
}

/// sincos256_ps.
void sincos256(__m256 x, __m256* s, __m256* c) {
  __m256 sign_sin = _mm256_and_ps(x, bits(0x80000000u));
  x = _mm256_and_ps(x, bits(0x7fffffffu));
  __m256 y = _mm256_mul_ps(x, ps(1.27323954473516f));  // (4 / pi)
  __m256i j = _mm256_cvttps_epi32(y);
  j = _mm256_and_si256(_mm256_add_epi32(j, _mm256_set1_epi32(1)), _mm256_set1_epi32(~1));
  y = _mm256_cvtepi32_ps(j);
  const __m256 swap_sign_sin = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(j, _mm256_set1_epi32(4)), 29));
  const __m256 poly = _mm256_castsi256_ps(
      _mm256_cmpeq_epi32(_mm256_and_si256(j, _mm256_set1_epi32(2)), _mm256_setzero_si256()));
  x = _mm256_fmadd_ps(y, ps(-0.78515625f), x);  // (x - y pi / 4 in three parts)
  x = _mm256_fmadd_ps(y, ps(-2.4187564849853515625e-4f), x);
  x = _mm256_fmadd_ps(y, ps(-3.77489497744594108e-8f), x);
  const __m256 sign_cos = _mm256_castsi256_ps(_mm256_slli_epi32(
      _mm256_andnot_si256(_mm256_sub_epi32(j, _mm256_set1_epi32(2)), _mm256_set1_epi32(4)), 29));
  sign_sin = _mm256_xor_ps(sign_sin, swap_sign_sin);
  const __m256 z = _mm256_mul_ps(x, x);
  __m256 yc = ps(2.443315711809948E-005f);  // (the cosine's polynomial, 0 <= x <= pi / 4)
  yc = _mm256_fmadd_ps(yc, z, ps(-1.388731625493765E-003f));
  yc = _mm256_fmadd_ps(yc, z, ps(4.166664568298827E-002f));
  yc = _mm256_mul_ps(yc, z);
  yc = _mm256_fmsub_ps(yc, z, _mm256_mul_ps(z, ps(0.5f)));
  yc = _mm256_add_ps(yc, ps(1.0f));
  __m256 ys = ps(-1.9515295891E-4f);  // (the sine's)
  ys = _mm256_fmadd_ps(ys, z, ps(8.3321608736E-3f));
  ys = _mm256_fmadd_ps(ys, z, ps(-1.6666654611E-1f));
  ys = _mm256_mul_ps(ys, z);
  ys = _mm256_fmadd_ps(ys, x, x);
  const __m256 sin1 = _mm256_andnot_ps(poly, yc), sin2 = _mm256_and_ps(poly, ys);  // (each value from one polynomial)
  *s = _mm256_xor_ps(_mm256_add_ps(sin1, sin2), sign_sin);
  *c = _mm256_xor_ps(_mm256_add_ps(_mm256_sub_ps(yc, sin1), _mm256_sub_ps(ys, sin2)), sign_cos);
}

/// normal_fill_16_AVX2 at mean 0, std 1: 16 uniforms -> 16 normal values in place.
void fill16(float* d) {
  const __m256 one = ps(1.0f);
  const __m256 u1 = _mm256_sub_ps(one, _mm256_loadu_ps(d));
  const __m256 u2 = _mm256_loadu_ps(d + 8);
  const __m256 radius = _mm256_sqrt_ps(_mm256_mul_ps(ps(-2.0f), log256(u1)));
  const __m256 theta = _mm256_mul_ps(ps(static_cast<float>(2.0 * 3.14159265358979323846)), u2);
  __m256 s, c;
  sincos256(theta, &s, &c);
  // (times std plus mean as PyTorch writes them: an FMA, which also turns a -0 into +0)
  _mm256_storeu_ps(d, _mm256_fmadd_ps(_mm256_mul_ps(radius, c), one, _mm256_setzero_ps()));
  _mm256_storeu_ps(d + 8, _mm256_fmadd_ps(_mm256_mul_ps(radius, s), one, _mm256_setzero_ps()));
}

}  // namespace

void torch_randn(uint64_t seed, float* out, size_t n) {
  if (n < 16) throw Error("torch_randn: at least 16 values (torch draws fewer through another path)");
  Mt19937 g(static_cast<uint32_t>(seed));
  for (size_t i = 0; i < n; ++i) out[i] = uniform(g);
  for (size_t i = 0; i + 16 <= n; i += 16) fill16(out + i);
  if (n % 16) {
    float* tail = out + n - 16;
    for (size_t i = 0; i < 16; ++i) tail[i] = uniform(g);
    fill16(tail);
  }
}

}  // namespace artlite
