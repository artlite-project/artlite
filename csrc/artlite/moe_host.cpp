// An MoE layer's host step in the prefill (``moe/prefill.py``): the routing of a chunk's tokens, its plan of
// expert chunks, the columns' control streams.

#include "artlite/moe_host.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <thread>
#include <vector>

#include "artlite/error.h"
#include "artlite/memory.h"
#include "artlite/pack_run.h"

namespace artlite {

namespace {

// numpy's pairwise sum of a short row (its order for n < 8 and 8 <= n <= 128)
double row_sum(const double* a, int n) {
  if (n < 8) {
    double s = 0;
    for (int i = 0; i < n; i++) s += a[i];
    return s;
  }
  double r[8];
  for (int j = 0; j < 8; j++) r[j] = a[j];
  int i = 8;
  for (; i + 8 <= n; i += 8)
    for (int j = 0; j < 8; j++) r[j] += a[i + j];
  double s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
  for (; i < n; i++) s += a[i];
  return s;
}

constexpr double kMinWeightSum = 6.103515625e-5;  // (sigmoid gating: the weights' sum at least 2^-14, llama.cpp's clamp)

// (the reference: per token an insertion sort of ordered keys; NaN logits and the shapes ``route_rows_avx512`` does
// not take)
void route_rows_scalar(const float* logits, int64_t t0, int64_t t1, int64_t row, int per_col, int64_t pitch, int E,
                       int k, bool sigmoid, int32_t* ids, float* weights) {
  // per token the k largest keys, descending: a logit's ordered bits, then ~id (ties to the lower id; -0 as +0)
  std::vector<uint64_t> top(k + 1);
  std::vector<double> e(k);
  for (int64_t t = t0; t < t1; t++) {
    const float* p = logits + t * row;
    int nt = 0;
    for (int c = 0, x = 0; c < E / per_col; c++)
      for (int i = 0; i < per_col; i++, x++) {
        const uint32_t u = std::bit_cast<uint32_t>(p[c * pitch + i] + 0.0f);
        const uint64_t key = uint64_t(u ^ ((u >> 31) ? 0xFFFFFFFFu : 0x80000000u)) << 32 | uint32_t(~x);
        if (nt == k && key <= top[k - 1]) continue;
        int j = nt < k ? nt++ : k - 1;
        for (; j > 0 && top[j - 1] < key; j--) top[j] = top[j - 1];
        top[j] = key;
      }
    const int32_t first = int32_t(~uint32_t(top[0]));
    const double l0 = p[(first / per_col) * pitch + first % per_col];
    for (int j = 0; j < k; j++) {
      const int32_t x = int32_t(~uint32_t(top[j]));
      ids[t * k + j] = x;
      const double l = p[(x / per_col) * pitch + x % per_col];
      e[j] = sigmoid ? 1.0 / (1.0 + std::exp(-l)) : std::exp(l - l0);
    }
    const double s = sigmoid ? std::max(row_sum(e.data(), k), kMinWeightSum) : row_sum(e.data(), k);
    for (int j = 0; j < k; j++) weights[t * k + j] = float(e[j] / s);
  }
}

// e^x of 8 doubles x <= 0 (the routing's l - l_max): x = n ln 2 + r, |r| <= ln 2 / 2, a degree-12 Taylor polynomial in
// r (relative error < 2^-52), times 2^n (n >= -1022: below, 0)
__m512d exp_nonpos(__m512d x) {
  const __m512d log2e = _mm512_set1_pd(1.4426950408889634), ln2hi = _mm512_set1_pd(6.93147180369123816490e-01),
                ln2lo = _mm512_set1_pd(1.90821492927058770002e-10);
  x = _mm512_max_pd(x, _mm512_set1_pd(-708.0));
  const __m512d n = _mm512_roundscale_pd(_mm512_mul_pd(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512d r = _mm512_fnmadd_pd(n, ln2lo, _mm512_fnmadd_pd(n, ln2hi, x));
  static constexpr double c[13] = {1.0,          1.0,          1.0 / 2,       1.0 / 6,        1.0 / 24,
                                   1.0 / 120,    1.0 / 720,    1.0 / 5040,    1.0 / 40320,    1.0 / 362880,
                                   1.0 / 3628800, 1.0 / 39916800, 1.0 / 479001600};
  __m512d p = _mm512_set1_pd(c[12]);
  for (int i = 11; i >= 0; i--) p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(c[i]));
  const __m512i e = _mm512_slli_epi64(_mm512_add_epi64(_mm512_cvtpd_epi64(n), _mm512_set1_epi64(1023)), 52);
  return _mm512_mul_pd(p, _mm512_castsi512_pd(e));
}

// route_rows_scalar's routing, AVX-512 (Zen 5): a token's E logits in E / 16 vectors (a column's per_col from c pitch:
// per_col a multiple of 16). Their lane maxima (a max tree) bound the k largest from below: the k-th largest lane
// maximum t has k logits >= t (one per lane), so the k largest are >= t. The logits >= t (k .. ~20), compressed in id
// order with their ids, go through an insertion sort (larger first; a later equal value stays behind: ties to the lower
// id; -0 == +0 as the scalar path's keys). The weights: exp_nonpos (k == 8) in numpy's summation order. A token with a
// NaN logit goes to the scalar path.
void route_rows_avx512(const float* logits, int64_t t0, int64_t t1, int64_t row, int per_col, int64_t pitch, int E,
                       int k, bool sigmoid, int32_t* ids, float* weights) {
  const int nv = E / 16, vpc = per_col / 16;
  const __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  __m512 v[32];
  alignas(64) float cv[512 + 16];
  alignas(64) int32_t ci[512 + 16];
  constexpr int64_t kAhead = 8;  // (tokens prefetched ahead: the logits come from DRAM, which the NPU keeps busy)
  for (int64_t t = t0; t < t1; t++) {
    const float* p = logits + t * row;
    if (t + kAhead < t1)
      for (int j = 0; j < nv; j++)
        _mm_prefetch(reinterpret_cast<const char*>(p + kAhead * row + (j / vpc) * pitch + (j % vpc) * 16), _MM_HINT_T0);
    __mmask16 nan = 0;
    for (int j = 0; j < nv; j++) {
      v[j] = _mm512_loadu_ps(p + (j / vpc) * pitch + (j % vpc) * 16);
      nan |= _mm512_cmp_ps_mask(v[j], v[j], _CMP_UNORD_Q);
    }
    if (nan) {
      route_rows_scalar(logits, t, t + 1, row, per_col, pitch, E, k, sigmoid, ids, weights);
      continue;
    }
    __m512 m[32];  // (a max tree)
    for (int j = 0; j < nv; j++) m[j] = v[j];
    for (int w = nv; w > 1;) {
      const int h = w / 2;
      for (int j = 0; j < h; j++) m[j] = _mm512_max_ps(m[2 * j], m[2 * j + 1]);
      if (w % 2) m[h] = m[w - 1];
      w = h + w % 2;
    }
    // the k-th largest lane maximum: the least of the lanes that fewer than k lanes exceed (each lane against the
    // 15 rotations, independent compares)
    const __m512 lm = m[0];
    __m512i above = _mm512_setzero_si512();
    for (int r = 1; r < 16; r++) {
      const __m512 rot = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_add_epi32(lane, _mm512_set1_epi32(r)),
                                                                _mm512_set1_epi32(15)), lm);
      above = _mm512_mask_add_epi32(above, _mm512_cmp_ps_mask(rot, lm, _CMP_GT_OQ), above, _mm512_set1_epi32(1));
    }
    const __mmask16 top = _mm512_cmplt_epi32_mask(above, _mm512_set1_epi32(k));
    const __m512 th = _mm512_set1_ps(_mm512_mask_reduce_min_ps(top, lm));
    int n = 0;
    for (int j = 0; j < nv; j++) {
      const __mmask16 ge = _mm512_cmp_ps_mask(v[j], th, _CMP_GE_OQ);
      const int x0 = (j / vpc) * per_col + (j % vpc) * 16;
      // (compresses into registers: a compress into memory is microcoded on Zen 4 / 5)
      _mm512_storeu_ps(cv + n, _mm512_maskz_compress_ps(ge, v[j]));
      _mm512_storeu_si512(ci + n, _mm512_maskz_compress_epi32(ge, _mm512_add_epi32(lane, _mm512_set1_epi32(x0))));
      n += std::popcount(unsigned(ge));
    }
    float tv[16];
    int32_t ti[16];
    int nt = 0;
    for (int i = 0; i < n; i++) {
      const float x = cv[i] + 0.0f;
      if (nt == k && !(x > tv[k - 1])) continue;
      int j = nt < k ? nt++ : k - 1;
      for (; j > 0 && tv[j - 1] < x; j--) tv[j] = tv[j - 1], ti[j] = ti[j - 1];
      tv[j] = x, ti[j] = ci[i];
    }
    for (int j = 0; j < k; j++) ids[t * k + j] = ti[j];
    if (k != 8 || sigmoid) {
      double e[16];
      for (int j = 0; j < k; j++)
        e[j] = sigmoid ? 1.0 / (1.0 + std::exp(-double(tv[j]))) : std::exp(double(tv[j]) - double(tv[0]));
      const double s = sigmoid ? std::max(row_sum(e, k), kMinWeightSum) : row_sum(e, k);
      for (int j = 0; j < k; j++) weights[t * k + j] = float(e[j] / s);
      continue;
    }
    const __m512d l = _mm512_cvtps_pd(_mm256_loadu_ps(tv));
    const __m512d e = exp_nonpos(_mm512_sub_pd(l, _mm512_set1_pd(double(tv[0]))));
    alignas(64) double ev[8];
    _mm512_store_pd(ev, e);
    const double sum = ((ev[0] + ev[1]) + (ev[2] + ev[3])) + ((ev[4] + ev[5]) + (ev[6] + ev[7]));
    _mm256_storeu_ps(weights + t * k, _mm512_cvtpd_ps(_mm512_div_pd(e, _mm512_set1_pd(sum))));
  }
}

__m512d sigmoid(__m512d l) {
  const __m512d one = _mm512_set1_pd(1.0), zero = _mm512_setzero_pd();
  const __m512d e = exp_nonpos(_mm512_sub_pd(zero, _mm512_abs_pd(l)));
  const __m512d r = _mm512_div_pd(one, _mm512_add_pd(one, e));
  return _mm512_mask_mul_pd(r, _mm512_cmp_pd_mask(l, zero, _CMP_LT_OQ), r, e);
}

// sigmoid(l) of 16 fp32 within kSigmoidError: e^-|l| by a polynomial of degree 4, its reciprocal's estimate
constexpr float kSigmoidError = 4.5e-5f;  // (measured: 4.22e-5 at most, over -100 .. 100)
__m512 rough_sigmoid(__m512 l) {
  const __m512 x = _mm512_max_ps(_mm512_or_ps(l, _mm512_set1_ps(-0.0f)), _mm512_set1_ps(-80.0f));  // (-|l|)
  const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)),
                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693147181f), x);
  __m512 p = _mm512_set1_ps(1.0f / 24);
  for (const float c : {1.0f / 6, 0.5f, 1.0f, 1.0f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
  const __m512 e = _mm512_scalef_ps(p, n), s = _mm512_rcp14_ps(_mm512_add_ps(_mm512_set1_ps(1.0f), e));
  return _mm512_mask_mul_ps(s, _mm512_movepi32_mask(_mm512_castps_si512(l)), s, e);
}

__m512 rotated(__m512 x) {  // (lane i + 1's in lane i)
  const __m512i v = _mm512_castps_si512(x);
  return _mm512_castsi512_ps(_mm512_alignr_epi32(v, v, 1));
}

// Where a token's logits lie in its row, 16 experts of consecutive ids a vector: runs of per_col experts, a pitch
// apart; quads of ids (``decode.route.column_experts``); anywhere
enum class Rows { kRuns, kQuads, kAny };

// moe_route_bias's tokens t0 .. t1 (false: one has a NaN logit). The keys of the k largest need sigmoid(l) in double,
// but only ~18 of 160 experts can be among the 16 largest: those whose rough key (rough_sigmoid + bias, within ``err``
// of the key) is not further below a rough key that k others reach. That one comes from the two largest rough keys of
// each of the 16 lanes: of the first ones, the largest that k of the 32 reach. The candidates' keys then rank them (a
// rank: how many keys are larger; equal ones: the earlier, a lower id, first), with no sort. In stages over a few
// tokens, so that no stage loads what the one before has just stored in parts (compressed vectors, single lanes)
template <Rows kRows, class W>
bool route_bias_rows(const float* logits, int64_t t0, int64_t t1, int64_t row, int per_col, int64_t pitch,
                     const int32_t* offsets, int E, int k, const float* bias, const double* dscale, bool clamp,
                     int32_t* ids, W* weights) {
  constexpr int kTokens = 8, kExperts = 512;
  const int nv = E / 16, vpc = per_col / 16;
  int64_t span = 0;  // (a row's floats up to its last logit)
  if constexpr (kRows != Rows::kRuns)
    for (int x = 0; x < E; x++) span = std::max<int64_t>(span, offsets[x] + 1);
  float most = 1.0f;  // (the largest key's magnitude, for its rounding)
  for (int x = 0; x < E; x++) most = std::max(most, 1.0f + std::abs(bias[x]));
  const float err = kSigmoidError + most * std::numeric_limits<float>::epsilon();
  const __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                one = _mm512_set1_epi32(1);
  const __m512 none = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
  // the tokens' candidates, one token's after another's: logit, id, sigmoid, key; by rank: id, sigmoid
  alignas(64) float cl[kTokens * kExperts + 16], key[kTokens * kExperts + 16];
  alignas(64) int32_t ci[kTokens * kExperts + 16], ri[kTokens][kExperts];
  alignas(64) double cs[kTokens * kExperts + 16], rs[kTokens][kExperts];
  const auto load = [&](const float* p, int j) {
    if constexpr (kRows == Rows::kRuns) {
      return _mm512_loadu_ps(p + (j / vpc) * pitch + (j % vpc) * 16);
    } else if constexpr (kRows == Rows::kQuads) {
      const int32_t* o = offsets + 16 * j;
      __m512 x = _mm512_castps128_ps512(_mm_loadu_ps(p + o[0]));
      x = _mm512_insertf32x4(x, _mm_loadu_ps(p + o[4]), 1);
      x = _mm512_insertf32x4(x, _mm_loadu_ps(p + o[8]), 2);
      return _mm512_insertf32x4(x, _mm_loadu_ps(p + o[12]), 3);
    } else {
      return _mm512_i32gather_ps(_mm512_loadu_si512(offsets + 16 * j), p, 4);
    }
  };
  for (int64_t tb = t0; tb < t1; tb += kTokens) {
    const int nb = int(std::min<int64_t>(kTokens, t1 - tb));
    int at[kTokens + 1] = {};
    __mmask16 nan = 0;
    for (int b = 0; b < nb; b++) {
      const float* p = logits + (tb + b) * row;
      if (tb + b + kTokens < t1) {  // (the next tokens' prefetched: the logits come from DRAM, as route_rows_avx512's)
        const auto ahead = [&](int64_t o) {
          _mm_prefetch(reinterpret_cast<const char*>(p + kTokens * row + o), _MM_HINT_T0);
        };
        if constexpr (kRows == Rows::kRuns)
          for (int j = 0; j < nv; j++) ahead((j / vpc) * pitch + (j % vpc) * 16);
        else
          for (int64_t o = 0; o < span; o += 16) ahead(o);
      }
      __m512 l[kExperts / 16], v[kExperts / 16], m1 = none, m2 = none;  // (m1, m2: a lane's two largest rough keys)
      for (int j = 0; j < nv; j++) {
        l[j] = load(p, j);
        nan |= _mm512_cmp_ps_mask(l[j], l[j], _CMP_UNORD_Q);
        v[j] = _mm512_add_ps(rough_sigmoid(l[j]), _mm512_loadu_ps(bias + 16 * j));
        m2 = _mm512_max_ps(m2, _mm512_min_ps(m1, v[j]));
        m1 = _mm512_max_ps(m1, v[j]);
      }
      __m512i reach = _mm512_setzero_si512();  // (per lane of m1 how many of the 32 are as large; the least: 16 >= k)
      __m512 r1 = m1, r2 = m2;
      for (int r = 0; r < 16; r++, r1 = rotated(r1), r2 = rotated(r2)) {
        reach = _mm512_mask_add_epi32(reach, _mm512_cmp_ps_mask(r1, m1, _CMP_GE_OQ), reach, one);
        reach = _mm512_mask_add_epi32(reach, _mm512_cmp_ps_mask(r2, m1, _CMP_GE_OQ), reach, one);
      }
      const float kth = _mm512_mask_reduce_max_ps(_mm512_cmpge_epi32_mask(reach, _mm512_set1_epi32(k)), m1);
      const __m512 least = _mm512_set1_ps(kth - 2.5f * err);
      int n = at[b];
      for (int j = 0; j < nv; j++) {
        const __mmask16 ge = _mm512_cmp_ps_mask(v[j], least, _CMP_GE_OQ);
        // (compresses into registers: a compress into memory is microcoded on Zen 4 / 5)
        _mm512_storeu_ps(cl + n, _mm512_maskz_compress_ps(ge, l[j]));
        _mm512_storeu_si512(ci + n, _mm512_maskz_compress_epi32(ge, _mm512_add_epi32(lane, _mm512_set1_epi32(16 * j))));
        n += std::popcount(unsigned(ge));
      }
      at[b + 1] = n;
    }
    if (nan) return false;
    // (ids for the last gather's lanes past the candidates)
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ci + at[nb]), _mm256_setzero_si256());
    for (int i = 0; i < at[nb]; i += 8) {
      const __m512d s = sigmoid(_mm512_cvtps_pd(_mm256_load_ps(cl + i)));
      const __m256 x = _mm256_i32gather_ps(bias, _mm256_load_si256(reinterpret_cast<const __m256i*>(ci + i)), 4);
      _mm512_store_pd(cs + i, s);
      _mm256_store_ps(key + i, _mm256_add_ps(_mm512_cvtpd_ps(s), x));
    }
    for (int b = 0; b < nb; b++) {
      const float* x = key + at[b];
      const int n = at[b + 1] - at[b], m = (n + 15) / 16;
      __m512 c[kExperts / 16];
      for (int j = 0; j < m; j++) c[j] = _mm512_loadu_ps(x + 16 * j);
      c[m - 1] = _mm512_mask_mov_ps(none, __mmask16(0xFFFFu >> (16 * m - n)), c[m - 1]);
      int rank[kExperts], sum = 0;
      for (int i = 0; i < n; i++) {
        const __m512 y = _mm512_set1_ps(x[i]);
        int r = std::popcount(unsigned(_mm512_cmp_ps_mask(c[0], y, _CMP_GT_OQ)));
        for (int j = 1; j < m; j++) r += std::popcount(unsigned(_mm512_cmp_ps_mask(c[j], y, _CMP_GT_OQ)));
        rank[i] = r, sum += r;
      }
      if (sum != n * (n - 1) / 2) [[unlikely]]  // (equal keys among them)
        for (int i = 0; i < n; i++)
          for (int j = 0; j < i; j++) rank[i] += x[j] == x[i];
      for (int i = 0; i < n; i++) ri[b][rank[i]] = ci[at[b] + i], rs[b][rank[i]] = cs[at[b] + i];
    }
    for (int b = 0; b < nb; b++) {
      const double sum = row_sum(rs[b], k), s = clamp ? std::max(sum, kMinWeightSum) : sum + 1e-20;
      int32_t* id = ids + (tb + b) * k;
      W* w = weights + (tb + b) * k;
      for (int j = 0; j < k; j++) {
        id[j] = ri[b][j];
        w[j] = W(rs[b][j] / s * dscale[ri[b][j]]);
      }
    }
  }
  return true;
}

// fn(t0, t1) over n tokens, in slices of kSliceTokens or more that the calling thread and the kept workers
// (pack::run_kept) take until none is left; while another caller holds the workers, the calling thread takes them all.
// One call below kSliced tokens: at 256 a wake-up costs what a second thread saves (a token takes ~0.25 us on a Zen 5
// core after a sleep). fn must not throw (the row functions allocate only on their scalar path: no memory there ends
// the process)
constexpr int64_t kSliced = 512, kSliceTokens = 128;
constexpr int64_t kThreads = 12;  // (at most, the caller's among them; 16 save under 30 us of 8192 tokens' ~0.4 ms)

template <class F>
void in_slices(int64_t n, const F& fn) {
  if (n < kSliced) return fn(0, n);
  const int64_t slices = n / kSliceTokens;
  std::atomic<int64_t> next{0};
  const auto work = [&]() noexcept {
    for (int64_t s; (s = next++) < slices;) fn(n * s / slices, n * (s + 1) / slices);
  };
  const int64_t cores = std::max(1u, std::thread::hardware_concurrency() / 2);
  if (!pack::run_kept(static_cast<unsigned>(std::min({slices, kThreads, cores})), work)) work();
}

void route_rows(const float* logits, int64_t t0, int64_t t1, int64_t row, int per_col, int64_t pitch, int E, int k,
                bool sigmoid, int32_t* ids, float* weights) {
  if (k <= 16 && per_col % 16 == 0 && E % per_col == 0 && E <= 512)
    route_rows_avx512(logits, t0, t1, row, per_col, pitch, E, k, sigmoid, ids, weights);
  else
    route_rows_scalar(logits, t0, t1, row, per_col, pitch, E, k, sigmoid, ids, weights);
}

}  // namespace

void moe_route(const float* logits, int64_t n, int64_t row, int per_col, int64_t pitch, int E, int k, bool sigmoid,
               int32_t* ids, float* weights) {
  if (k < 1 || k > E || E % per_col) throw Error(std::format("moe_route: k {} of E {} ({} per column)", k, E, per_col));
  in_slices(n, [&](int64_t t0, int64_t t1) {
    route_rows(logits, t0, t1, row, per_col, pitch, E, k, sigmoid, ids, weights);
  });
}

template <class W>
void moe_route_bias(const float* logits, int64_t n, int64_t row, int per_col, int64_t pitch, const int32_t* offsets,
                    int E, int k, const float* bias, const double* dscale, bool clamp, int32_t* ids, W* weights) {
  if (k < 1 || k > 16 || k > E || E > 512 || E % 16 || (!offsets && (per_col < 16 || per_col % 16 || E % per_col)))
    throw Error(std::format("moe_route_bias: k {} of E {} ({} per column)", k, E, per_col));
  bool quads = offsets != nullptr;
  for (int x = 0; quads && x < E; x++) quads = offsets[x] == offsets[x & ~3] + (x & 3);
  const auto rows = !offsets ? route_bias_rows<Rows::kRuns, W>
                    : quads  ? route_bias_rows<Rows::kQuads, W>
                             : route_bias_rows<Rows::kAny, W>;
  std::atomic<bool> nan = false;
  in_slices(n, [&](int64_t t0, int64_t t1) {
    if (!rows(logits, t0, t1, row, per_col, pitch, offsets, E, k, bias, dscale, clamp, ids, weights)) nan = true;
  });
  if (nan) throw Error("moe_route_bias: a NaN logit");
}

template void moe_route_bias(const float*, int64_t, int64_t, int, int64_t, const int32_t*, int, int, const float*,
                             const double*, bool, int32_t*, float*);
template void moe_route_bias(const float*, int64_t, int64_t, int, int64_t, const int32_t*, int, int, const float*,
                             const double*, bool, int32_t*, double*);

void moe_plan(const int32_t* ids, int64_t n, int k, int E, const MoeChunks& p, int32_t* pos) {
  const int cols = p.cols, cap = p.cap, chunk = p.chunk;
  if (cols < 2 || cols % 2 || chunk % MoeChunks::kStrip)
    throw Error(std::format("moe_plan: {} columns, chunks of {} rows", cols, chunk));
  const int64_t pairs = n * k;
  struct Expert {
    int32_t pairs = 0, chunks = 0;  // (its pairs, and their chunks by twos)
    int32_t size = 0;               // (each chunk's pairs, but the last one's)
    int64_t first = 0, last = 0;    // (the places of its chunks by twos, of the chunk left over)
    int32_t done = 0, left = 0;     // (its chunks begun; the rows left in the strip being filled)
    int32_t more = 0, run = 0;      // (the chunk's rows after that strip's; its strips' rows)
    int32_t* rows = nullptr;        // (the next row, and its number)
    int32_t at = 0;
  };
  std::vector<Expert> experts(E);
  for (int64_t i = 0; i < pairs; i++) {
    if (ids[i] < 0 || ids[i] >= E) throw Error(std::format("moe_plan: expert id {} of {}", ids[i], E));
    experts[ids[i]].pairs++;
  }
  // a chunk's place q: slot q / cols of column q % cols
  int64_t q = 0;
  for (Expert& e : experts) {
    e.size = p.deal(e.pairs);
    e.chunks = (e.pairs + chunk - 1) / chunk / 2 * 2;
    e.first = q;
    q += e.chunks;
  }
  const int64_t shared = q;
  for (Expert& e : experts) {
    e.last = q;
    q += (e.pairs + chunk - 1) / chunk - e.chunks;
  }
  if (q > int64_t(cols) * cap) throw Error(std::format("moe_plan: more than {} chunks in a column", cap));
  for (int c = 0; c < cols; c++) {
    p.counts[c] = int32_t((q - c + cols - 1) / cols);
    p.shared[c] = int32_t((shared - c + cols - 1) / cols);
    std::fill(p.sizes + int64_t(c) * cap + p.counts[c], p.sizes + int64_t(c + 1) * cap, 0);
  }
  const auto begin = [&](Expert& e, int32_t x) {  // (its next chunk)
    const int64_t place = e.done < e.chunks ? e.first + e.done : e.last;
    const int64_t s = (place % cols) * cap + place / cols;
    const int32_t size = std::min(e.size, e.pairs - e.done * e.size);
    p.experts[s] = x;
    p.sizes[s] = size;
    e.done++;
    e.run = p.run(size);
    e.left = std::min(e.run, size);
    e.more = size - e.left;
    e.at = int32_t(s * chunk);
    e.rows = p.rows + s * chunk;
  };
  const auto strip = [&](Expert& e) {  // (its chunk's next strip)
    const int skip = MoeChunks::kStrip - e.run;
    e.at += skip;
    e.rows += skip;
    e.left = std::min(e.run, e.more);
    e.more -= e.left;
  };
  for (int64_t t = 0, i = 0; t < n; t++)
    for (int j = 0; j < k; j++, i++) {
      Expert& e = experts[ids[i]];
      if (!e.left) {
        if (e.more)
          strip(e);
        else
          begin(e, ids[i]);
      }
      *e.rows++ = int32_t(t);
      pos[i] = e.at++;
      e.left--;
    }
  for (int c = 0; c < cols && q; c++) {
    if (!p.counts[c]) {  // (every stream has a chunk: its tokens end the column's work)
      const int64_t s = int64_t(c) * cap;
      p.counts[c] = 1;
      p.experts[s] = p.experts[0];
      p.sizes[s] = 1;
      p.rows[s * chunk] = p.rows[0];
    }
    for (int64_t s = int64_t(c) * cap; s < int64_t(c) * cap + p.counts[c]; s++) {
      int32_t* rows = p.rows + s * chunk;
      const int n = p.sizes[s], run = p.run(n);
      for (int at = 0, left = n; at < chunk; at += MoeChunks::kStrip, left -= run)
        std::fill(rows + at + std::clamp(left, 0, run), rows + at + MoeChunks::kStrip, rows[0]);
    }
  }
}

CtlBlocks::CtlBlocks(std::vector<uint32_t> block0_, std::vector<std::pair<int32_t, int32_t>> fields_,
                     std::vector<Body> bodies_, std::vector<uint32_t> tails_, Wait wait_)
    : block0(std::move(block0_)), fields(std::move(fields_)), bodies(std::move(bodies_)), tails(std::move(tails_)),
      wait(wait_) {
  if (tails.size() != 2 * kTail) throw Error("CtlBlocks: two tails");
  const auto inside = [](int64_t i, size_t n) { return i >= 0 && size_t(i) < n; };
  for (const auto& [w, f] : fields)
    if (!inside(w, block0.size()) || !inside(f, 6)) throw Error("CtlBlocks: a field outside block 0");
  if (wait.push >= 0 && (!inside(wait.at, block0.size()) || !inside(wait.push + 1, block0.size())))
    throw Error("CtlBlocks: a wait outside block 0");
  for (const Body& b : bodies)
    for (const Slot& s : b.slots)
      if (!inside(s.lo, b.words.size()) || s.hi >= int64_t(b.words.size()) || s.base < 0)
        throw Error("CtlBlocks: a slot outside its block");
}

CtlWriter::CtlWriter(const CtlBlocks& blocks, uint32_t* out, size_t capacity, uint64_t at, int waits)
    : b_(blocks), out_(out), capacity_(capacity), at_(at) {
  const CtlBlocks::Wait& wait = b_.wait;
  if (waits < 0 || waits > 256 || (waits && wait.push < 0)) throw Error(std::format("control stream: {} waits", waits));
  uint32_t* s = room(b_.block0.size());
  std::copy(b_.block0.begin(), b_.block0.end(), s);
  if (wait.push >= 0) {
    const uint64_t pad = at_ + 4 * uint64_t(wait.at);
    for (const auto& [w, f] : b_.fields)
      if (f >= 4) s[w] |= uint32_t(f == 4 ? pad : pad >> 32);
    if (waits)
      s[wait.push + 1] |= uint32_t(waits - 1) << 16;
    else
      s[wait.push] = wait.idle.first, s[wait.push + 1] = wait.idle.second;
  }
}

uint32_t* CtlWriter::room(size_t n) {
  if (w_ + n > capacity_) throw Error(std::format("control stream: {} words, room for {}", w_ + n, capacity_));
  uint32_t* s = out_ + w_;
  w_ += n;
  return s;
}

void CtlWriter::close(size_t tail) {  // (the block's length, now known, into the BD that starts it)
  const uint32_t n = uint32_t(w_ - start_ + tail);
  if (n_ > 1) {
    bd_[2] = n;
  } else {
    for (const auto& [w, f] : b_.fields)
      if (f == 0) bd_[w] |= n;
  }
}

void CtlWriter::begin(uint32_t lock) {
  if (n_) {
    close(CtlBlocks::kTail);
    bd_ = room(CtlBlocks::kTail);
    std::copy_n(b_.tails.data() + (n_ - 1) % 2 * CtlBlocks::kTail, CtlBlocks::kTail, bd_);
  } else {
    bd_ = out_;
  }
  start_ = w_;
  const uint64_t at = at_ + 4 * w_;
  const uint32_t field[4] = {0, uint32_t(at), uint32_t(at >> 32), lock};
  if (n_) {
    bd_[3] = field[1], bd_[4] = field[2], bd_[11] |= field[3];
  } else {
    for (const auto& [w, f] : b_.fields)
      if (f < 4) bd_[w] |= field[f];
  }
  n_++;
}

void CtlWriter::add(int32_t body, const uint64_t* bases) {
  if (body < 0 || size_t(body) >= b_.bodies.size()) throw Error(std::format("control stream: block {}", body));
  const CtlBlocks::Body& b = b_.bodies[body];
  uint32_t* s = room(b.words.size());
  std::copy(b.words.begin(), b.words.end(), s);
  for (const CtlBlocks::Slot& x : b.slots) {
    const uint64_t a = bases[x.base] + uint64_t(x.offset);
    s[x.lo] = uint32_t(a);
    if (x.hi >= 0) s[x.hi] |= uint32_t(a >> 32);
  }
}

void CtlWriter::end() { close(0); }

namespace {

constexpr int kChain = 8;  // (rows a block: ``moe.gather.CHAIN``)
constexpr int kWrap = 20;  // (a shim BD word's first bit of a dimension's size)

void check(const CtlBlocks& b, size_t bodies, int bases) {
  if (b.bodies.size() < bodies) throw Error(std::format("control streams: {} blocks", bodies));
  for (const auto& body : b.bodies)
    for (const auto& s : body.slots)
      if (s.base >= bases) throw Error("control streams: a block's base");
}

void check(const MoeChunks& p) {
  for (int c = 0; c < p.cols; c++) {
    if (p.counts[c] < 1 || p.counts[c] > p.cap || p.shared[c] < 0 || p.shared[c] > p.counts[c])
      throw Error(std::format("control streams: column {} of {} chunks", c, p.counts[c]));
    for (int k = 0; k < p.counts[c]; k++)
      if (const int32_t n = p.sizes[int64_t(c) * p.cap + k]; n < 1 || n > p.chunk)
        throw Error(std::format("control streams: a chunk of {} rows", n));
  }
}

}  // namespace

void moe_gather_streams(const CtlBlocks& b, const MoeChunks& p, uint64_t x, int64_t pitch, uint64_t xp, int64_t slot,
                        int64_t group, std::pair<int, int> locks, const CtlOut& o) {
  check(b, 9, kChain + 3);
  check(p);
  const uint32_t acquire[2] = {ctl_acquire(locks.first, 1), ctl_acquire(locks.second, 1)};
  for (int c = 0; c < p.cols; c++) {
    CtlWriter w(b, o.out + c * o.words, o.words, o.at + 4 * c * o.words);
    for (int k = 0; k < p.counts[c]; k++) {
      const int64_t s = int64_t(c) * p.cap + k;
      const int32_t* rows = p.rows + s * p.chunk;
      const int groups = (p.sizes[s] + kChain - 1) / kChain, run = p.run(p.sizes[s]) / kChain;  // (a strip's groups)
      const bool last = k + 1 == p.counts[c];
      uint64_t bases[kChain + 3];
      bases[kChain] = xp + s * slot;
      bases[kChain + 1] = groups * group;
      bases[kChain + 2] = uint64_t(run * kChain) << kWrap;
      for (int j = 0; j < groups; j++) {
        const int32_t* r = rows + j / run * MoeChunks::kStrip + j % run * kChain;
        for (int i = 0; i < kChain; i++) bases[i] = x + pitch * r[i];
        w.put(j ? 0 : 1 + 4 * (k == 0) + 2 * (k % 2) + last, bases, j ? 0 : acquire[k % 2], last && j + 1 == groups);
      }
    }
    o.used[c] = int64_t(w.words());
  }
}

ARTLITE_STREAM_FN void moe_marks(const MoeChunks& p, uint8_t* a, int64_t slot, int64_t group) {
  constexpr int kBands = MoeChunks::kStrip / MoeChunks::kBand;
  check(p);
  if (reinterpret_cast<uintptr_t>(a) % 64 || slot % 64 || group % 64)
    throw Error(std::format("moe_marks: slots of {} bytes, groups of {}", slot, group));
  // (a panel's 72 bytes, and the next one's to the end of the line; direct stores: a line that stayed in the cache could
  // be written back over a later layer's rows)
  alignas(64) uint8_t zeros[128] = {}, ones[128];
  std::memset(ones, 0xFF, sizeof ones);
  for (int c = 0; c < p.cols; c++)
    for (int k = 0; k < p.counts[c]; k++) {
      const int64_t s = int64_t(c) * p.cap + k;
      const int n = p.sizes[s], run = p.run(n);
      const int strips = n > MoeChunks::kStrip || k + 1 == p.counts[c] ? p.chunk / MoeChunks::kStrip : 1;
      for (int r = 0; r < strips; r++) {
        uint8_t* strip = a + s * slot + r * (MoeChunks::kStrip / kChain) * group;
        const int rows = std::clamp(n - r * run, 0, run);
        if (!rows) memory::stream_copy(strip, zeros, sizeof zeros);
        const int bands = std::max((rows + MoeChunks::kBand - 1) / MoeChunks::kBand, 1);
        if (bands < kBands)
          memory::stream_copy(strip + bands * (MoeChunks::kBand / kChain) * group, ones, sizeof ones);
      }
    }
  _mm_sfence();
}

void moe_expert_streams(const CtlBlocks& b, const MoeChunks& p, const ExpertStreams& e, const CtlOut& o) {
  constexpr int kWeights = 0, kInputs = 2, kDrains = 6, kParts = 14;  // (the first body of each kind)
  check(b, kParts + 2 * (e.parts - 1), 4);
  check(p);
  const int lock[2] = {e.locks.first, e.locks.second};
  for (int c = 0; c < p.cols; c++) {
    const int n = p.counts[c], shared = p.shared[c];
    const int64_t s = int64_t(c) * p.cap;
    uint32_t* out = o.out + c * o.words;
    CtlWriter w(b, out, o.words - e.marker, o.at + 4 * c * o.words, c / 2 * e.waits);
    const auto active = [&](int k) { return p.sizes[s + k] > e.m || k + 1 == n; };
    // what chunk k's drains release their lock (chunks -2 and -1: its initial 1)
    const auto drained = [&](int k) {
      return ctl_acquire(lock[k & 1], k < 0 ? 1 : e.objects * (1 + active(k)));
    };
    const auto weights = [&](int k) { return k >= shared || c % 2 == 0; };
    const auto inputs = [&](int k) {
      const uint64_t bases[4] = {0, 0, e.a + (s + k) * e.a_slot, o.at + 4 * ((c + 1) * o.words - e.marker)};
      const int set = e.ahead || !weights(k) ? k % 2 : 0;
      w.add(kInputs + 2 * set + active(k), bases);
    };
    bool pushed = false;  // (chunk k's inputs, by the block before)
    for (int k = 0; k < n; k++) {
      const int32_t x = p.experts[s + k];
      if (!e.runs.empty() && (x < 0 || size_t(x) >= e.runs.size() || e.runs[x] < 0))
        throw Error(std::format("control streams: expert {} without a run", x));
      const uint64_t bases[4] = {e.slab + uint64_t(e.runs.empty() ? x * e.stride : e.runs[x]), e.c + (s + k) * e.c_slot};
      // block k waits for chunk k - 2's drains; an odd column's first own weights for all of the pairs' chunks (the
      // last ones' weights come from the other column's channel), chunk k - 2's drains by an empty block before it:
      // a lock holds one chunk's releases at most
      uint32_t acquire = drained(k - 2);
      if (c % 2 && shared && k == shared) {
        w.begin(acquire);
        acquire = drained(k - 1);
      } else if (c % 2 && shared && k == shared + 1) {
        acquire = 0;
      }
      w.begin(acquire);
      if (weights(k)) w.add(kWeights + (k < shared), bases);
      if (!pushed) inputs(k);
      w.add(kDrains + 4 * (k % 2) + 2 * (k + 1 == n) + active(k), bases);
      pushed = e.ahead && weights(k) && k + 1 < n;
      if (pushed) inputs(k + 1);
      for (int i = 1; i < e.parts && weights(k); i++) {
        w.begin(0);
        w.add(kParts + 2 * (i - 1) + (k < shared), bases);
      }
    }
    w.end();
    std::fill(out + o.words - e.marker, out + o.words, 0xFFFFFFFFu);
    o.used[c] = int64_t(w.words());
  }
}

void moe_combine_streams(const CtlBlocks& b, const int32_t* pos, int64_t n, int64_t T, int k, int cols, int tokens,
                         uint64_t y, int64_t span, int64_t row, const CtlOut& o) {
  check(b, 0, kChain);
  const int64_t rows = T / cols * k;  // (a column's)
  if (n < 1 || n > T || T % cols || rows % kChain)
    throw Error(std::format("combine streams: {} tokens' {} rows", T, k));
  for (int c = 0; c < cols; c++) {
    CtlWriter w(b, o.out + c * o.words, o.words, o.at + 4 * c * o.words);
    for (int64_t r = 0; r < rows; r += kChain) {
      uint64_t bases[kChain];
      for (int i = 0; i < kChain; i++) {
        const int64_t at = c * rows + r + i;
        const uint32_t place = uint32_t(pos[at < n * k ? at : 0]);
        bases[i] = y + int64_t(place / tokens) * span + int64_t(place % tokens) * row;
      }
      w.put(r ? 1 : 0, bases, 0, r + kChain == rows);
    }
    o.used[c] = int64_t(w.words());
  }
}

ARTLITE_STREAM_FN void moe_weights(const MoeWeights& m, int64_t T, float* out, int64_t pitch, int width) {
  constexpr int kWidth = 64;
  if (m.k < 1 || m.k + (m.shared > 0) > width || width > kWidth || width % 16 || pitch < width || m.n > T ||
      (m.shared && (m.shared < m.k || m.shared >= width)) || reinterpret_cast<uintptr_t>(out) % 64 || pitch % 16)
    throw Error(std::format("moe_weights: rows of {} at a pitch of {}, {} + 1 weights", width, pitch, m.k));
  alignas(64) float row[kWidth] = {};
  for (int64_t t = 0; t < T; t++) {
    if (t < m.n) {
      std::copy_n(m.w + t * m.k, m.k, row);
      if (m.shared) row[m.shared] = m.gate ? float(1.0 / (1.0 + std::exp(-double(m.gate[t * m.row])))) : 1.0f;
    } else if (t == m.n) {
      std::fill_n(row, width, 0.0f);
    }
    memory::stream_copy(out + t * pitch, row, 4 * width);
  }
  _mm_sfence();
}

}  // namespace artlite
