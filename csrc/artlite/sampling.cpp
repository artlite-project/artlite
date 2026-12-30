// Sampling on the host (``models.sampling``): the candidates of a choice in one pass over a vocabulary's logits, the
// choice, a draft's probability. One thread but for screen_tops and q4_0_rows, AVX-512 (-march=znver5: CMakeLists.txt).
//
// The pass compares 32 bf16 (16 fp32) logits per instruction as ordered integer keys against a threshold, the k-th
// largest key of the candidates so far: a logit above it is a candidate. Once the candidates fill a buffer of 4 k,
// the k largest stay and the threshold rises to the k-th, so past the first few thousand logits almost none passes
// and the pass runs at the rate the logits come from memory.

#include "artlite/sampling.h"
#include "artlite/pack_run.h"
#include "platform.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

namespace artlite {

namespace {

// A value's bits as a signed integer with the magnitude bits of the negative ones flipped, plus one for those (-0 as
// +0), compare as the values do; no value has the smallest integer.
int32_t key(uint16_t b) {
  const int32_t s = int16_t(b);
  return (s ^ ((s >> 15) & 0x7FFF)) - (s >> 15);
}
int32_t key(float f) {
  const int32_t s = std::bit_cast<int32_t>(f);
  return (s ^ ((s >> 31) & 0x7FFFFFFF)) - (s >> 31);
}

// A candidate: its key's bits ordered as unsigned, then the complement of its index: the larger, the better (equal
// keys: the lower index).
uint64_t candidate(int32_t k, uint32_t i) { return uint64_t(uint32_t(k) ^ 0x80000000u) << 32 | ~i; }
uint32_t index_of(uint64_t c) { return ~uint32_t(c); }
int32_t key_of(uint64_t c) { return int32_t(uint32_t(c >> 32) ^ 0x80000000u); }

// The candidates of the k largest of x[0 .. n) (k >= 1; ``mask``: of those whose bit is set, nullptr: all), unsorted: at
// most max(4 k, 256), those k among them.
template <class T>
void scan(const T* x, size_t n, size_t k, const uint32_t* mask, std::vector<uint64_t>& c) {
  constexpr bool BF16 = sizeof(T) == 2;
  constexpr size_t L = 64 / sizeof(T);  // lanes of a vector
  const size_t cap = std::max<size_t>(4 * k, 256);
  c.reserve(cap + 4 * L);
  auto splat = [](int32_t t) { return BF16 ? _mm512_set1_epi16(int16_t(t)) : _mm512_set1_epi32(t); };
  int32_t thr = BF16 ? INT16_MIN : INT32_MIN;  // (below every key)
  __m512i t = splat(thr);
  auto keys = [](__m512i v) {
    if constexpr (BF16) {
      const __m512i s = _mm512_srai_epi16(v, 15);
      return _mm512_sub_epi16(_mm512_xor_si512(v, _mm512_and_si512(s, _mm512_set1_epi16(0x7FFF))), s);
    } else {
      const __m512i s = _mm512_srai_epi32(v, 31);
      return _mm512_sub_epi32(_mm512_xor_si512(v, _mm512_and_si512(s, _mm512_set1_epi32(0x7FFFFFFF))), s);
    }
  };
  auto above = [&](__m512i v) -> uint32_t {
    if constexpr (BF16)
      return _mm512_cmpgt_epi16_mask(keys(v), t);
    else
      return _mm512_cmpgt_epi32_mask(keys(v), t);
  };
  auto allowed = [&](size_t i) -> uint32_t {  // (the mask's bits of the L logits from i, a multiple of L)
    if (!mask) return ~0u;
    if constexpr (BF16)
      return mask[i / 32];
    else
      return (mask[i / 32] >> (i % 32)) & 0xFFFFu;
  };
  auto push = [&](size_t i0, uint32_t m) {  // (lanes of a mask taken with an older threshold: the next keep drops them)
    for (; m; m &= m - 1) {
      const size_t i = i0 + std::countr_zero(m);
      c.push_back(candidate(key(x[i]), uint32_t(i)));
    }
    if (c.size() >= cap) {
      std::nth_element(c.begin(), c.begin() + (k - 1), c.end(), std::greater<>());
      c.resize(k);
      thr = key_of(c[k - 1]);
      t = splat(thr);
    }
  };
  size_t i = 0;
  for (; i + 4 * L <= n; i += 4 * L) {
    const uint32_t m0 = above(_mm512_loadu_si512(x + i)) & allowed(i),
                   m1 = above(_mm512_loadu_si512(x + i + L)) & allowed(i + L),
                   m2 = above(_mm512_loadu_si512(x + i + 2 * L)) & allowed(i + 2 * L),
                   m3 = above(_mm512_loadu_si512(x + i + 3 * L)) & allowed(i + 3 * L);
    if (!(m0 | m1 | m2 | m3)) continue;
    push(i, m0);
    push(i + L, m1);
    push(i + 2 * L, m2);
    push(i + 3 * L, m3);
  }
  for (; i < n; i += L) {
    const size_t r = std::min(L, n - i);
    const uint32_t lanes = (r == 32 ? ~0u : (1u << r) - 1) & allowed(i);
    if constexpr (BF16)
      push(i, _mm512_mask_cmpgt_epi16_mask(lanes, keys(_mm512_maskz_loadu_epi16(lanes, x + i)), t));
    else
      push(i, _mm512_mask_cmpgt_epi32_mask(__mmask16(lanes), keys(_mm512_maskz_loadu_epi32(__mmask16(lanes), x + i)),
                                           t));
  }
}

// The candidates of the k largest of the logits (``mask``: of the allowed ones), best first.
const std::vector<uint64_t>& best(Logits x, size_t k, const uint32_t* mask = nullptr) {
  thread_local std::vector<uint64_t> c;
  c.clear();
  if (x.bf16)
    scan(static_cast<const uint16_t*>(x.data), x.n, k, mask, c);
  else
    scan(static_cast<const float*>(x.data), x.n, k, mask, c);
  if (c.size() > k) {
    std::nth_element(c.begin(), c.begin() + (k - 1), c.end(), std::greater<>());
    c.resize(k);
  }
  std::sort(c.begin(), c.end(), std::greater<>());
  return c;
}

float logit(Logits x, size_t i) {
  return x.bf16 ? std::bit_cast<float>(uint32_t(static_cast<const uint16_t*>(x.data)[i]) << 16)
                : static_cast<const float*>(x.data)[i];
}

// 2^t (t <= 0; fp32: 2^f (f = t - round(t), |f| <= 1/2) as its Taylor polynomial of degree 6, relative error < 2e-7,
// times 2^round(t)); t below -150: 0.
__m512 exp2_ps(__m512 t) {
  t = _mm512_max_ps(t, _mm512_set1_ps(-150.0f));
  const __m512 r = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512 f = _mm512_sub_ps(t, r);
  __m512 p = _mm512_set1_ps(1.5403530393381606e-4f);
  for (float c : {1.3333558146428443e-3f, 9.6181291076284772e-3f, 5.5504108664821580e-2f, 2.4022650695910071e-1f,
                  6.9314718055994531e-1f, 1.0f})
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(c));
  return _mm512_scalef_ps(p, r);
}

}  // namespace

size_t top_logits(Logits x, size_t k, float cap, const int32_t* at, const float* counts, size_t m, Penalty p,
                  const int32_t* rows, float* values, int32_t* ids, const uint32_t* mask) {
  k = std::min(k, x.n);
  if (!k) return 0;
  // the k + m largest hold the k largest of the others
  const std::vector<uint64_t>& c = best(x, std::min(k + m, x.n), mask);
  auto capped = [&](size_t i) {
    const float v = logit(x, i);
    return cap > 0 ? std::tanh(v / cap) * cap : v;
  };
  struct Cand {
    float v;
    uint32_t i;
  };
  thread_local std::vector<Cand> out;
  out.clear();
  for (uint64_t e : c) {
    if (out.size() == k) break;
    const uint32_t i = index_of(e);
    if (std::find(at, at + m, int32_t(i)) == at + m) out.push_back({capped(i), i});
  }
  if (m) {
    for (size_t j = 0; j < m; j++) {
      if (mask && !(mask[size_t(at[j]) / 32] >> (size_t(at[j]) % 32) & 1)) continue;
      float v = capped(size_t(at[j]));
      v = v <= 0 ? v * p.repeat : v / p.repeat;
      v = v - p.presence - counts[j] * p.frequency;
      out.push_back({v, uint32_t(at[j])});
    }
    std::stable_sort(out.begin(), out.end(), [](const Cand& a, const Cand& b) { return a.v > b.v; });
    out.resize(std::min(out.size(), k));
  }
  for (size_t j = 0; j < out.size(); j++) {
    values[j] = out[j].v;
    ids[j] = rows ? rows[out[j].i] : int32_t(out[j].i);
  }
  return out.size();
}

size_t pick(const float* values, size_t n, float temp, float top_p, float min_p, double u) {
  thread_local std::vector<double> q;
  q.resize(n);
  double mx = -INFINITY, s = 0.0;
  for (size_t i = 0; i < n; i++) mx = std::max(mx, double(values[i]) / temp);
  for (size_t i = 0; i < n; i++) s += q[i] = std::exp(double(values[i]) / temp - mx);
  const bool filter = top_p < 1.0f || min_p > 0.0f;
  double before = 0.0, kept = 0.0;  // (before: the probability of the candidates before i)
  const double floor = min_p * q[0] / s;
  for (size_t i = 0; i < n; i++) {
    const double pi = q[i] / s;
    const bool keep = !filter || i == 0 || (before < top_p && pi >= floor);
    before += pi;
    q[i] = keep ? pi : 0.0;
    kept += q[i];
  }
  const double target = u * kept;
  double acc = 0.0;
  size_t last = 0;
  for (size_t i = 0; i < n; i++) {
    if (q[i] == 0.0) continue;
    acc += q[i];
    last = i;
    if (target < acc) return i;
  }
  return last;
}

std::pair<size_t, float> max_prob(const uint16_t* x, size_t n) {
  if (!n) return {0, 0.0f};
  const size_t i = index_of(best({x, n, true}, 1)[0]);
  const __m512 mx = _mm512_set1_ps(std::bit_cast<float>(uint32_t(x[i]) << 16)), l2e = _mm512_set1_ps(1.4426950408889634f);
  auto term = [&](__m256i b) {  // (16 bf16 -> exp(l - max))
    const __m512 l = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b), 16));
    return exp2_ps(_mm512_mul_ps(_mm512_sub_ps(l, mx), l2e));
  };
  __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
  size_t j = 0;
  for (; j + 64 <= n; j += 64) {
    s0 = _mm512_add_ps(s0, term(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + j))));
    s1 = _mm512_add_ps(s1, term(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + j + 16))));
    s2 = _mm512_add_ps(s2, term(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + j + 32))));
    s3 = _mm512_add_ps(s3, term(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + j + 48))));
  }
  for (; j < n; j += 16) {
    const __mmask16 lanes = n - j >= 16 ? __mmask16(0xFFFF) : __mmask16((1u << (n - j)) - 1);
    s0 = _mm512_mask_add_ps(s0, lanes, s0, term(_mm256_maskz_loadu_epi16(lanes, x + j)));
  }
  const float s = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
  return {i, 1.0f / s};
}

float logsumexp(Logits x, float cap) {
  if (!x.n) return -INFINITY;
  const float top = logit(x, index_of(best(x, 1)[0]));
  const float mx = cap > 0 ? std::tanh(top / cap) * cap : top;
  const __m512 vmx = _mm512_set1_ps(mx), l2e = _mm512_set1_ps(1.4426950408889634f);
  const __m512 inv = _mm512_set1_ps(cap > 0 ? 1.0f / cap : 0.0f), vcap = _mm512_set1_ps(cap);
  auto term = [&](__m512 l) {  // (exp(capped l - max); tanh(y) = 1 - 2 / (exp(2 y) + 1), y within +-9: +-1 in fp32)
    if (cap > 0) {
      const __m512 y = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(l, inv), _mm512_set1_ps(-9.0f)), _mm512_set1_ps(9.0f));
      const __m512 e = exp2_ps(_mm512_mul_ps(_mm512_add_ps(y, y), l2e));  // (exp(2 y); 2^t holds for t <= 26 too)
      const __m512 t = _mm512_sub_ps(_mm512_set1_ps(1.0f),
                                     _mm512_div_ps(_mm512_set1_ps(2.0f), _mm512_add_ps(e, _mm512_set1_ps(1.0f))));
      l = _mm512_mul_ps(t, vcap);
    }
    return exp2_ps(_mm512_mul_ps(_mm512_sub_ps(l, vmx), l2e));
  };
  auto load = [&](size_t j, __mmask16 lanes) {
    if (x.bf16)
      return _mm512_castsi512_ps(_mm512_slli_epi32(
          _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(lanes, static_cast<const uint16_t*>(x.data) + j)), 16));
    return _mm512_maskz_loadu_ps(lanes, static_cast<const float*>(x.data) + j);
  };
  __m512 s0 = _mm512_setzero_ps(), s1 = s0;
  size_t j = 0;
  for (; j + 32 <= x.n; j += 32) {
    s0 = _mm512_add_ps(s0, term(load(j, 0xFFFF)));
    s1 = _mm512_add_ps(s1, term(load(j + 16, 0xFFFF)));
  }
  for (; j < x.n; j += 16) {
    const __mmask16 lanes = x.n - j >= 16 ? __mmask16(0xFFFF) : __mmask16((1u << (x.n - j)) - 1);
    s0 = _mm512_mask_add_ps(s0, lanes, s0, term(load(j, lanes)));
  }
  return mx + std::log(_mm512_reduce_add_ps(_mm512_add_ps(s0, s1)));
}

namespace {

// 16 bf16 logits as fp32 (bf16: fp32's top half)
inline __m512 bf16_ps(const uint16_t* x) {
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x))), 16));
}

// whether logit i is allowed by a mask (nullptr: all are), the mask's bits of the 16 logits from i (a multiple of 16)
inline bool allowed(const uint32_t* mask, size_t i) { return !mask || (mask[i / 32] >> (i % 32) & 1); }
inline __mmask16 lanes16(const uint32_t* mask, size_t i) {
  return mask ? __mmask16(mask[i / 32] >> (i % 32)) : __mmask16(0xFFFF);
}

// the indices of mask k's lanes (from i) appended to ids[c ..] (the first max in all); the new count
inline size_t append(__mmask16 k, size_t i, int32_t* ids, size_t c, size_t max) {
  if (c + 16 <= max) {
    const __m512i iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    _mm512_mask_compressstoreu_epi32(ids + c, k, _mm512_add_epi32(iota, _mm512_set1_epi32(int32_t(i))));
  } else {
    size_t at = c;
    for (uint32_t b = k; b && at < max; b &= b - 1) ids[at++] = int32_t(i + size_t(std::countr_zero(b)));
  }
  return c + size_t(std::popcount(uint32_t(k)));
}

}  // namespace

void screen_stats(const uint8_t* raw, size_t n, size_t row_bytes, size_t cols, float* scale, float* bound) {
  // (a Q6_K block: screen_exact's layout; the low nibble of value 128 h + 32 j + l: nibble j / 2 of ql[64 h + 32 (j &
  // 1) + l], its crumb: j of qh[32 h + l])
  for (size_t i = 0; i < n; i++) {
    const uint8_t* b = raw + i * row_bytes;
    double rw = 0.0, ww = 0.0, rr = 0.0;
    for (size_t k = 0; k < cols / 256; k++, b += 210) {
      const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
      uint16_t d16;
      std::memcpy(&d16, b + 208, 2);
      const double d = double(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d16))));
      for (int h = 0; h < 2; h++)
        for (int j = 0; j < 4; j++) {
          const uint8_t* ql = b + 64 * h + 32 * (j & 1);
          const uint8_t* qh = b + 128 + 32 * h;
          for (int half = 0; half < 2; half++) {  // (a sub-block: 16 values of one scale)
            int32_t s_rw = 0, s_ww = 0, s_rr = 0;
            for (int l = 16 * half; l < 16 * half + 16; l++) {
              const int lo = (ql[l] >> (4 * (j >> 1))) & 15, hi = (qh[l] >> (2 * j)) & 3;
              const int r = lo - 8, w = 16 * hi + lo - 32;
              s_rw += r * w;
              s_ww += w * w;
              s_rr += r * r;
            }
            const double a = d * double(sc[8 * h + 2 * j + half]), a2 = a * a;
            rw += a2 * s_rw;
            ww += a2 * s_ww;
            rr += a2 * s_rr;
          }
        }
    }
    const double rho = ww > 0 ? rw / ww : 0.0;
    const double nv = std::max(rr - 2 * rho * rw + rho * rho * ww, 0.0) / double(cols);
    scale[i] = float(1.0 / (1.0 - rho));
    bound[i] = float(std::sqrt(nv) / (1.0 - rho));
  }
}

float screen_lower(const uint16_t* x, const float* scale, const float* bound, float gnorm, size_t n,
                   const uint32_t* mask) {
  const __m512 g = _mm512_set1_ps(gnorm);
  __m512 lo = _mm512_set1_ps(-INFINITY);
  size_t i = 0;
  for (; i + 16 <= n; i += 16)
    lo = _mm512_mask_max_ps(lo, lanes16(mask, i), lo,
                            _mm512_fnmadd_ps(_mm512_loadu_ps(bound + i), g, _mm512_mul_ps(bf16_ps(x + i), _mm512_loadu_ps(scale + i))));
  float best = _mm512_reduce_max_ps(lo);
  for (; i < n; i++)
    if (allowed(mask, i)) best = std::max(best, std::bit_cast<float>(uint32_t(x[i]) << 16) * scale[i] - bound[i] * gnorm);
  return best;
}

size_t screen_above(const uint16_t* x, const float* scale, const float* bound, float gnorm, size_t n, float thr,
                    int32_t* ids, size_t max, const uint32_t* mask) {
  const __m512 g = _mm512_set1_ps(gnorm), t = _mm512_set1_ps(thr);
  size_t c = 0, i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m512 up = _mm512_fmadd_ps(_mm512_loadu_ps(bound + i), g, _mm512_mul_ps(bf16_ps(x + i), _mm512_loadu_ps(scale + i)));
    const __mmask16 k = _mm512_mask_cmp_ps_mask(lanes16(mask, i), up, t, _CMP_GE_OQ);
    if (k) c = append(k, i, ids, c, max);
  }
  for (; i < n; i++)
    if (allowed(mask, i) && std::bit_cast<float>(uint32_t(x[i]) << 16) * scale[i] + bound[i] * gnorm >= thr) {
      if (c < max) ids[c] = int32_t(i);
      c++;
    }
  return c;
}

void screen_blocks(const float* scale, const float* bound, size_t n, float* out) {
  for (size_t b = 0; b * SCREEN_BLOCK < n; b++) {
    const size_t i0 = b * SCREEN_BLOCK, i1 = std::min(n, i0 + SCREEN_BLOCK);
    float smax = -INFINITY, smin = INFINITY, bmax = -INFINITY, bmin = INFINITY;
    for (size_t i = i0; i < i1; i++) {
      smax = std::max(smax, scale[i]);
      smin = std::min(smin, scale[i]);
      bmax = std::max(bmax, bound[i]);
      bmin = std::min(bmin, bound[i]);
    }
    const bool valid = smin > 0.0f && bmin >= 0.0f;  // (the bounds of screen_reach need positive scales)
    out[4 * b] = valid ? smax : INFINITY;
    out[4 * b + 1] = valid ? smin : -INFINITY;
    out[4 * b + 2] = bmax;
    out[4 * b + 3] = bmin;
  }
}

size_t screen_seeds(const uint16_t* x, size_t n, size_t k, int32_t* ids, float* xmax) {
  k = std::min(k, n);
  if (k) {
    const std::vector<uint64_t>& c = best(Logits{x, n, true}, k);
    for (size_t j = 0; j < k; j++) ids[j] = int32_t(index_of(c[j]));
  }
  // (a block's largest key: the bf16 logits as ordered int16 keys, ``key``; back to the value's bits after)
  auto keys = [](__m512i v) {
    const __m512i s = _mm512_srai_epi16(v, 15);
    return _mm512_sub_epi16(_mm512_xor_si512(v, _mm512_and_si512(s, _mm512_set1_epi16(0x7FFF))), s);
  };
  auto value = [](int32_t kv) {
    const uint16_t bits = kv >= 0 ? uint16_t(kv) : uint16_t((kv - 1) ^ 0x7FFF);
    return std::bit_cast<float>(uint32_t(bits) << 16);
  };
  size_t b = 0;
  for (; (b + 1) * SCREEN_BLOCK <= n; b++) {
    const uint16_t* p = x + b * SCREEN_BLOCK;
    const __m512i m = _mm512_max_epi16(keys(_mm512_loadu_si512(p)), keys(_mm512_loadu_si512(p + 32)));
    const __m512i w = _mm512_max_epi32(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(m)),
                                       _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(m, 1)));
    xmax[b] = value(_mm512_reduce_max_epi32(w));
  }
  if (b * SCREEN_BLOCK < n) {
    int32_t best_key = INT32_MIN;
    for (size_t i = b * SCREEN_BLOCK; i < n; i++) best_key = std::max(best_key, key(x[i]));
    xmax[b] = value(best_key);
  }
  return k;
}

size_t screen_reach(const uint16_t* x, const float* scale, const float* bound, const float* blocks, const float* xmax,
                    size_t n, float gnorm, float lo, const int32_t* skip, size_t m, int32_t* ids, float* up,
                    size_t max, float* lower) {
  const __m512 g = _mm512_set1_ps(gnorm), t = _mm512_set1_ps(lo);
  const __m512i iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  __m512 lmax = _mm512_set1_ps(-INFINITY);
  float ltail = -INFINITY;
  size_t c = 0, s = 0;
  auto kept = [&](size_t i, uint32_t k, size_t lanes) {  // (k's rows from i less those of skip: both ascending)
    while (s < m && size_t(skip[s]) < i) s++;
    for (size_t t = s; t < m && size_t(skip[t]) < i + lanes; t++) k &= ~(1u << (size_t(skip[t]) - i));
    return k;
  };
  for (size_t b = 0; b * SCREEN_BLOCK < n; b++) {
    // (every upper bound of the block is at most xm sc + gnorm bmax, but for the rows' roundings: sc xm >= scale[i] x[i]
    // with positive scales, sc the largest scale where xm >= 0, else the smallest)
    const float xm = xmax[b], sc = xm >= 0.0f ? blocks[4 * b] : blocks[4 * b + 1];
    const double bg = double(blocks[4 * b + 2]) * gnorm, ub = double(xm) * sc + bg;
    if (ub < double(lo) - 1e-5 * (std::fabs(double(lo)) + bg + 1.0)) continue;  // (a margin over the rows' roundings)
    const size_t i0 = b * SCREEN_BLOCK, i1 = std::min(n, i0 + SCREEN_BLOCK);
    size_t i = i0;
    for (; i + 16 <= i1; i += 16) {
      const __m512 v = _mm512_mul_ps(bf16_ps(x + i), _mm512_loadu_ps(scale + i)), bd = _mm512_loadu_ps(bound + i);
      const __m512 u = _mm512_fmadd_ps(bd, g, v);
      lmax = _mm512_max_ps(lmax, _mm512_fnmadd_ps(bd, g, v));
      __mmask16 k = _mm512_cmp_ps_mask(u, t, _CMP_GE_OQ);
      if (!k || !(k = __mmask16(kept(i, k, 16)))) continue;
      if (c + 16 <= max) {
        _mm512_mask_compressstoreu_epi32(ids + c, k, _mm512_add_epi32(iota, _mm512_set1_epi32(int32_t(i))));
        _mm512_mask_compressstoreu_ps(up + c, k, u);
        c += size_t(std::popcount(uint32_t(k)));
      } else {
        alignas(64) float uv[16];
        _mm512_store_ps(uv, u);
        for (uint32_t r = k; r; r &= r - 1) {
          const size_t j = std::countr_zero(r);
          if (c < max) {
            ids[c] = int32_t(i + j);
            up[c] = uv[j];
          }
          c++;
        }
      }
    }
    for (; i < i1; i++) {  // (as screen_lower's and screen_above's last rows)
      ltail = std::max(ltail, std::bit_cast<float>(uint32_t(x[i]) << 16) * scale[i] - bound[i] * gnorm);
      const float u = std::bit_cast<float>(uint32_t(x[i]) << 16) * scale[i] + bound[i] * gnorm;
      if (u >= lo && kept(i, 1, 1)) {
        if (c < max) {
          ids[c] = int32_t(i);
          up[c] = u;
        }
        c++;
      }
    }
  }
  *lower = std::max(_mm512_reduce_max_ps(lmax), ltail);
  return c;
}

size_t mask_ids(const uint32_t* mask, size_t n, int32_t* ids, size_t max) {
  size_t c = 0, i = 0;
  for (; i + 16 <= n; i += 16)
    if (const __mmask16 k = lanes16(mask, i)) c = append(k, i, ids, c, max);
  for (; i < n; i++)
    if (allowed(mask, i)) {
      if (c < max) ids[c] = int32_t(i);
      c++;
    }
  return c;
}

void screen_dense(const uint16_t* x, const float* scale, size_t n, float floor, float* a) {
  const __m512 f = _mm512_set1_ps(floor);
  size_t i = 0;
  for (; i + 16 <= n; i += 16)
    _mm512_storeu_ps(a + i, _mm512_min_ps(_mm512_mul_ps(bf16_ps(x + i), _mm512_loadu_ps(scale + i)), f));
  for (; i < n; i++) a[i] = std::min(std::bit_cast<float>(uint32_t(x[i]) << 16) * scale[i], floor);
}

void screen_exact(const uint8_t* raw, size_t row_bytes, const int32_t* ids, size_t m, const float* g, size_t cols,
                  float* out) {
  // A Q6_K block (210 B per 256 values): ql 128 B, qh 64 B, 16 int8 scales, fp16 d; value 128 h + 32 j + l: nibble
  // j / 2 of ql[64 h + 32 (j & 1) + l], crumb j of qh[32 h + l]; its scale: sc[8 h + 2 j + l / 16]
  const __m256i m15 = _mm256_set1_epi8(15), m3 = _mm256_set1_epi8(3), c32 = _mm256_set1_epi8(32);
  for (size_t r = 0; r < m; r++) {
    const uint8_t* b = raw + size_t(ids[r]) * row_bytes;
    double total = 0.0;
    for (size_t k = 0; k < cols / 256; k++, b += 210) {
      const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
      const float* gk = g + 256 * k;
      __m512 acc = _mm512_setzero_ps();
      for (int h = 0; h < 2; h++) {
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 128 + 32 * h));
        for (int j = 0; j < 4; j++) {
          __m256i ql = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 64 * h + 32 * (j & 1)));
          if (j & 2) ql = _mm256_srli_epi16(ql, 4);
          const __m256i hi = _mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * j)), m3);
          const __m256i q = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql, m15), _mm256_slli_epi16(hi, 4)), c32);
          const __m512 v0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(q)));
          const __m512 v1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(q, 1)));
          const float* gj = gk + 128 * h + 32 * j;
          acc = _mm512_fmadd_ps(_mm512_mul_ps(v0, _mm512_loadu_ps(gj)), _mm512_set1_ps(float(sc[8 * h + 2 * j])), acc);
          acc = _mm512_fmadd_ps(_mm512_mul_ps(v1, _mm512_loadu_ps(gj + 16)), _mm512_set1_ps(float(sc[8 * h + 2 * j + 1])), acc);
        }
      }
      uint16_t d16;
      std::memcpy(&d16, b + 208, 2);
      total += double(_mm512_reduce_add_ps(acc)) * double(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d16))));
    }
    out[r] = float(total);
  }
}

void screen_stats_q8(const uint8_t* raw, size_t n, size_t row_bytes, size_t cols, float* scale, float* bound) {
  // (a Q8_0 block: fp16 d, 32 int8 codes q = 16 h + l; the plane's part p = 16 h + 7.5, the rest r = l - 7.5)
  const size_t nb = cols / 32;
  std::vector<double> d(nb);
  for (size_t i = 0; i < n; i++) {
    const uint8_t* row = raw + i * row_bytes;
    double rw = 0.0, ww = 0.0;
    for (size_t k = 0; k < nb; k++) {
      const uint8_t* b = row + 34 * k;
      uint16_t d16;
      std::memcpy(&d16, b, 2);
      d[k] = double(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d16))));
      int32_t s_rw = 0, s_ww = 0;  // (twice r: integers)
      for (int j = 0; j < 32; j++) {
        const int q = int8_t(b[2 + j]), r2 = 2 * (q & 15) - 15;
        s_rw += r2 * q;
        s_ww += q * q;
      }
      rw += d[k] * d[k] * 0.5 * s_rw;
      ww += d[k] * d[k] * s_ww;
    }
    const double rho = ww > 0 ? rw / ww : 0.0;
    double nv = 0.0;  // (the largest block's mean a^2 (r - rho w)^2)
    for (size_t k = 0; k < nb; k++) {
      const uint8_t* b = row + 34 * k + 2;
      double e = 0.0;
      for (int j = 0; j < 32; j++) {
        const int q = int8_t(b[j]);
        const double x = ((q & 15) - 7.5) - rho * q;
        e += x * x;
      }
      nv = std::max(nv, d[k] * d[k] * e / 32.0);
    }
    scale[i] = float(1.0 / (1.0 - rho));
    bound[i] = float(std::sqrt(nv) / (1.0 - rho));
  }
}

void screen_exact_q8(const uint8_t* raw, size_t row_bytes, const int32_t* ids, size_t m, const float* g, size_t cols,
                     float* out) {
  // (a Q8_0 block: fp16 d, 32 int8 codes)
  for (size_t r = 0; r < m; r++) {
    const uint8_t* b = raw + size_t(ids[r]) * row_bytes;
    double total = 0.0;
    for (size_t k = 0; k < cols; k += 256) {  // (fp32 sums of 256 products, the row's in fp64)
      __m512 acc = _mm512_setzero_ps();
      for (size_t j = k; j < std::min(cols, k + 256); j += 32, b += 34) {
        uint16_t d16;
        std::memcpy(&d16, b, 2);
        const __m512 d = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d16))));
        const __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 2))));
        const __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 18))));
        acc = _mm512_fmadd_ps(_mm512_mul_ps(q0, d), _mm512_loadu_ps(g + j), acc);
        acc = _mm512_fmadd_ps(_mm512_mul_ps(q1, d), _mm512_loadu_ps(g + j + 16), acc);
      }
      total += double(_mm512_reduce_add_ps(acc));
    }
    out[r] = float(total);
  }
}

namespace {

// 16 half-precision values as fp32
inline __m512 half16(const uint16_t* x, bool bf16) {
  const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
  return bf16 ? _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16)) : _mm512_cvtph_ps(h);
}

// a Q4_0 block's values (18 B: fp16 d, 16 bytes of nibbles, value j < 16 low, j + 16 high) as two fp32 vectors
inline void q4_0_block(const uint8_t* b, __m512& lo, __m512& hi) {
  uint16_t d16;
  std::memcpy(&d16, b, 2);
  const __m512 d = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d16))));
  const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 2));
  const __m128i m15 = _mm_set1_epi8(15), c8 = _mm_set1_epi8(8);
  const __m128i l = _mm_sub_epi8(_mm_and_si128(q, m15), c8), h = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), m15), c8);
  lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(l)), d);
  hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(h)), d);
}

void q4_0_row(const uint16_t* x, bool bf16, size_t cols, uint8_t* out) {
  for (size_t k = 0; k < cols; k += 32, out += 18) {
    float v[32];
    _mm512_storeu_ps(v, half16(x + k, bf16));
    _mm512_storeu_ps(v + 16, half16(x + k + 16, bf16));
    float amax = 0.0f, mx = 0.0f;
    for (int j = 0; j < 32; j++)
      if (std::fabs(v[j]) > amax) {
        amax = std::fabs(v[j]);
        mx = v[j];
      }
    const float d = mx / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    const uint16_t d16 = uint16_t(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT), 0));
    std::memcpy(out, &d16, 2);
    for (int j = 0; j < 16; j++) {
      const int a = std::min(15, int(int8_t(v[j] * id + 8.5f))), b = std::min(15, int(int8_t(v[j + 16] * id + 8.5f)));
      out[2 + j] = uint8_t(a | (b << 4));
    }
  }
}

}  // namespace

void q4_0_rows(const uint16_t* x, bool bf16, size_t stride, size_t n, size_t cols, uint8_t* out, unsigned threads) {
  const size_t rb = cols / 32 * 18;
  const unsigned nt = std::max(1u, threads ? threads : std::thread::hardware_concurrency() / 2);
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < nt; t++)
    pool.emplace_back(platform::unpinned([=] {
      for (size_t i = n * t / nt; i < n * (t + 1) / nt; i++) q4_0_row(x + i * stride, bf16, cols, out + i * rb);
    }));
  for (auto& t : pool) t.join();
}

void screen_stats_plane(const uint16_t* w, bool bf16, size_t stride, const uint8_t* q, size_t n, size_t cols,
                        float* scale, float* bound) {
  const size_t rb = cols / 32 * 18;
  for (size_t i = 0; i < n; i++) {
    const uint16_t* x = w + i * stride;
    const uint8_t* b = q + i * rb;
    __m512 rw = _mm512_setzero_ps(), ww = _mm512_setzero_ps();
    for (size_t k = 0; k < cols; k += 32, b += 18) {
      __m512 lo, hi;
      q4_0_block(b, lo, hi);
      const __m512 w0 = half16(x + k, bf16), w1 = half16(x + k + 16, bf16);
      rw = _mm512_fmadd_ps(_mm512_sub_ps(w0, lo), w0, _mm512_fmadd_ps(_mm512_sub_ps(w1, hi), w1, rw));
      ww = _mm512_fmadd_ps(w0, w0, _mm512_fmadd_ps(w1, w1, ww));
    }
    const double sww = _mm512_reduce_add_ps(ww);
    const double rho = sww > 0 ? double(_mm512_reduce_add_ps(rw)) / sww : 0.0;
    const __m512 vr = _mm512_set1_ps(float(rho));
    double nv = 0.0;  // (the largest block's mean square of r - rho w)
    b = q + i * rb;
    for (size_t k = 0; k < cols; k += 32, b += 18) {
      __m512 lo, hi;
      q4_0_block(b, lo, hi);
      const __m512 w0 = half16(x + k, bf16), w1 = half16(x + k + 16, bf16);
      const __m512 e0 = _mm512_fnmadd_ps(vr, w0, _mm512_sub_ps(w0, lo)), e1 = _mm512_fnmadd_ps(vr, w1, _mm512_sub_ps(w1, hi));
      nv = std::max(nv, double(_mm512_reduce_add_ps(_mm512_fmadd_ps(e0, e0, _mm512_mul_ps(e1, e1)))) / 32.0);
    }
    scale[i] = float(1.0 / (1.0 - rho));
    bound[i] = float(std::sqrt(nv) / (1.0 - rho));
  }
}

void screen_exact_half(const uint16_t* w, bool bf16, size_t stride, const int32_t* ids, size_t m, const float* g,
                       size_t cols, float* out) {
  for (size_t r = 0; r < m; r++) {
    const uint16_t* x = w + size_t(ids[r]) * stride;
    double total = 0.0;
    for (size_t k = 0; k < cols; k += 256) {  // (fp32 sums of 256 products, the row's in fp64)
      __m512 acc = _mm512_setzero_ps();
      for (size_t j = k; j < std::min(cols, k + 256); j += 16)
        acc = _mm512_fmadd_ps(half16(x + j, bf16), _mm512_loadu_ps(g + j), acc);
      total += double(_mm512_reduce_add_ps(acc));
    }
    out[r] = float(total);
  }
}

namespace {

// The exact logits of a screened head's rows ids (of its n logits) onto the end of values.
void append_exact(const ScreenHead& h, const int32_t* ids, size_t m, const float* g, std::vector<float>& values) {
  thread_local std::vector<int32_t> rows;
  if (h.tokens) {
    rows.resize(m);
    for (size_t j = 0; j < m; j++) rows[j] = h.tokens[ids[j]];
    ids = rows.data();
  }
  const size_t at = values.size();
  values.resize(at + m);
  float* out = values.data() + at;
  switch (h.rows) {
    case ScreenHead::Rows::Q6_K:
      return screen_exact(static_cast<const uint8_t*>(h.raw), h.stride, ids, m, g, h.cols, out);
    case ScreenHead::Rows::Q8_0:
      return screen_exact_q8(static_cast<const uint8_t*>(h.raw), h.stride, ids, m, g, h.cols, out);
    case ScreenHead::Rows::BF16:
    case ScreenHead::Rows::F16:
      return screen_exact_half(static_cast<const uint16_t*>(h.raw), h.rows == ScreenHead::Rows::BF16, h.stride, ids, m, g,
                               h.cols, out);
  }
}

}  // namespace

void screen_candidates(const ScreenHead& h, const uint16_t* x, const float* g, float gnorm, size_t k,
                       const ScreenLimits& limits, std::vector<int32_t>& ids, std::vector<float>& values) {
  thread_local std::vector<float> xmax, up;
  thread_local std::vector<int32_t> skip, more;
  thread_local std::vector<uint64_t> order;
  xmax.resize((h.n + SCREEN_BLOCK - 1) / SCREEN_BLOCK);
  ids.resize(std::min(limits.seeds, h.n));
  values.clear();
  if (ids.empty()) return;
  screen_seeds(x, h.n, ids.size(), ids.data(), xmax.data());
  append_exact(h, ids.data(), ids.size(), g, values);
  auto largest = [&] { return *std::max_element(values.begin(), values.end()); };
  // (the rows not taken yet whose upper bound reaches lo, and the largest lower bound of the blocks visited)
  auto reach = [&](float lo) {
    skip = ids;
    std::sort(skip.begin(), skip.end());
    more.resize(std::max<size_t>(more.capacity(), 4096));
    for (float lower;;) {
      up.resize(more.size());
      const size_t c = screen_reach(x, h.scale, h.bound, h.blocks, xmax.data(), h.n, gnorm, lo, skip.data(), skip.size(),
                                    more.data(), up.data(), more.size(), &lower);
      const bool fits = c <= more.size();
      more.resize(c);
      up.resize(c);
      if (fits) return lower;
    }
  };
  // (the rows of ``more`` whose upper bound reaches lo, exact; past ``limits.rows`` of them the highest upper bounds)
  auto take = [&](float lo) {
    size_t c = 0;
    for (size_t j = 0; j < more.size(); j++)
      if (up[j] >= lo) {
        more[c] = more[j];
        up[c++] = up[j];
      }
    if (c > limits.rows) {
      order.resize(c);
      for (size_t j = 0; j < c; j++) order[j] = candidate(key(up[j]), uint32_t(more[j]));
      std::nth_element(order.begin(), order.begin() + limits.rows, order.end(), std::greater<>());
      c = limits.rows;
      for (size_t j = 0; j < c; j++) more[j] = int32_t(index_of(order[j]));
      std::sort(more.begin(), more.begin() + c);
    }
    ids.insert(ids.end(), more.begin(), more.begin() + c);
    append_exact(h, more.data(), c, g, values);
  };
  const float lo = largest();
  take(std::max(lo, reach(lo)));  // (reach's lower bound is the largest of all rows' wherever that is above lo)
  if (k > 1) {
    float thr = float(double(largest()) - double(limits.window));
    if (values.size() >= k) {
      up = values;
      std::nth_element(up.begin(), up.begin() + (k - 1), up.end(), [](float a, float b) { return key(a) > key(b); });
      thr = std::max(thr, up[k - 1]);
    }
    reach(thr);
    take(thr);
  }
}

void screen_tops(const ScreenHead& h, const uint16_t* x, size_t pitch, const float* g, const float* gnorm, size_t m,
                 size_t k, const ScreenLimits& limits, float* values, int32_t* ids, size_t* count, size_t* exact) {
  std::atomic<size_t> next{0};
  const std::function<void()> work = [&] {
    thread_local std::vector<int32_t> rows;
    thread_local std::vector<float> logits;
    thread_local std::vector<std::pair<int32_t, float>> by_row;
    for (size_t s; (s = next.fetch_add(1)) < m;) {
      screen_candidates(h, x + s * pitch, g + s * h.cols, gnorm[s], k, limits, rows, logits);
      const size_t c = std::min(k, rows.size());
      by_row.resize(rows.size());
      for (size_t j = 0; j < rows.size(); j++) by_row[j] = {rows[j], logits[j]};
      std::partial_sort(by_row.begin(), by_row.begin() + c, by_row.end(), [](const auto& a, const auto& b) {
        const int32_t ka = key(a.second), kb = key(b.second);
        return ka != kb ? ka > kb : a.first < b.first;
      });
      for (size_t j = 0; j < c; j++) {
        ids[s * k + j] = by_row[j].first;
        values[s * k + j] = by_row[j].second;
      }
      count[s] = c;
      exact[s] = rows.size();
    }
  };
  const unsigned threads = unsigned(std::min<size_t>(m, std::max(1u, std::thread::hardware_concurrency() / 2)));
  if (threads < 2 || !pack::run_kept(threads, work)) work();
}

}  // namespace artlite
