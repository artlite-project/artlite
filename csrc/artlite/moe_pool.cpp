// An expert pool's host side at a decode step's cuts (``moe/pool.py``): the per-layer LRU over the slots, the
// routing's control packets read from DDR and their addresses rewritten (on the decode's critical path: the NPU waits
// for it at each of the step's 40 cuts).

#include "artlite/moe_pool.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <format>
#include <numeric>
#include <vector>

#include "artlite/error.h"

namespace artlite {

int64_t pool_serve(const int64_t* ids, size_t n, const PoolSlots& s, int64_t clock, int64_t* miss) {
  if (int64_t(n) > s.C) throw Error(std::format("a step of {} experts for {} slots", n, s.C));
  int64_t m = 0;
  for (size_t i = 0; i < n; i++) {
    const int64_t e = ids[i];
    if (e < 0 || e >= s.E) throw Error(std::format("expert {} of {}", e, s.E));
    if (s.slot[e] >= 0)
      s.last[s.slot[e]] = clock;  // (kept from eviction)
    else
      miss[2 * m++] = e;
  }
  if (m) {
    std::vector<int64_t> order(size_t(s.C));
    std::iota(order.begin(), order.end(), int64_t(0));
    std::partial_sort(order.begin(), order.begin() + m, order.end(), [&s](int64_t a, int64_t b) {
      return s.last[a] != s.last[b] ? s.last[a] < s.last[b] : a < b;
    });
    for (int64_t j = 0; j < m; j++) {
      const int64_t f = order[size_t(j)], e = miss[2 * j];
      if (s.expert[f] >= 0) s.slot[s.expert[f]] = -1;
      s.expert[f] = e;
      s.slot[e] = f;
      miss[2 * j + 1] = f;
    }
  }
  for (size_t i = 0; i < n; i++) s.last[s.slot[ids[i]]] = clock;
  return m;
}

std::pair<int64_t, int64_t> pool_cut(uint32_t* words, const int64_t* probe, size_t n_probe, const int64_t* len_w,
                                     size_t n_bd, uint64_t base, int64_t stride, const PoolSlots& s, int64_t clock,
                                     int64_t* miss, double timeout_s) {
  const volatile uint32_t* in = words;  // (the NPU writes them: every read from memory)
  const auto t0 = std::chrono::steady_clock::now();
  for (;;) {  // (each line dropped from the caches, then read from DDR)
    _mm_mfence();
    for (size_t i = 0; i < n_probe; i++) _mm_clflush(words + probe[i]);
    _mm_mfence();
    size_t i = 0;
    while (i < n_probe && in[probe[i]]) i++;
    if (i == n_probe) break;
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s)
      throw Error(std::format("its control packets not written after {} s (probe word {} still zero)", timeout_s,
                              probe[i]));
  }
  std::atomic_signal_fence(std::memory_order_seq_cst);
  struct Run {
    int64_t at, k;
    uint32_t hi;
  };
  std::vector<Run> runs;
  std::vector<int64_t> ids;
  runs.reserve(n_bd);
  ids.reserve(n_bd);
  for (size_t i = 0; i < n_bd; i++) {
    const int64_t at = len_w[i];
    const uint32_t len = in[at];
    if (!len) continue;
    const uint32_t lo = in[at + 1], hi = in[at + 2];
    const uint64_t addr = lo | uint64_t(hi & 0xFFFF) << 32, bytes = uint64_t(len) * 4;
    const int64_t k = addr >= base ? int64_t((addr - base) / uint64_t(stride)) : -1;
    const int64_t r = addr >= base ? int64_t((addr - base) % uint64_t(stride)) : 0;
    const int64_t halves = int64_t(bytes / uint64_t(stride));
    if (k < 0 || k >= 2 * s.E || r || bytes % uint64_t(stride) || halves < 1 || k % 2 + halves > 2)
      throw Error(std::format("control packets of other runs than an expert's halves: half {} + {} halves of {} "
                              "bytes, {} bytes past",
                              k, bytes / double(stride), stride, r));
    runs.push_back({at, k, hi});
    ids.push_back(k / 2);
  }
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  const int64_t m = pool_serve(ids.data(), ids.size(), s, clock, miss);
  for (const Run& r : runs) {
    const uint64_t a = base + uint64_t(2 * s.slot[r.k / 2] + r.k % 2) * uint64_t(stride);
    words[r.at + 1] = uint32_t(a);
    words[r.at + 2] = (r.hi & ~0xFFFFu) | uint32_t(a >> 32);
    _mm_clflush(words + r.at + 1);
    _mm_clflush(words + r.at + 2);  // (its own line for some BDs)
  }
  _mm_mfence();
  return {m, int64_t(ids.size())};
}


int64_t pool_cut_les(uint32_t* words, const int64_t* probe, size_t n_probe, const int64_t* em_at, const int64_t* les_at,
                     const int64_t* pk_at, size_t n_cols, uint64_t base, int64_t stride, PoolSlots s, int64_t clock,
                     int64_t* miss, int64_t* counts, int64_t meta_w, int64_t items_at, int64_t item_words,
                     int64_t n_items, int64_t m_flags, int64_t m_nitem, int64_t m_nt, int64_t m_nth, int64_t les_word,
                     int64_t les_flag, int64_t tpl_at, int64_t pk_len, int64_t les_pk_word, const uint32_t* tpl,
                     const uint32_t* empty_tpl, int64_t max_items, int64_t task2_at, int64_t a_chain, int64_t per,
                     int64_t a_packet_bits, const int64_t* bd_ids, int64_t n_bd, int64_t bd_use_next, int64_t bd_valid,
                     int64_t bd_w4, int64_t bd_w5, uint32_t rel_ch, uint32_t ctl_push, uint32_t ctl_done,
                     uint32_t ctl_lkcp, double timeout_s, double* times) {
  // The LES routing cut (``moe.pool.Cuts.cut_les``): the routing's packets awaited (the probe words of ``words``), the
  // routed experts served (the misses in ``miss``, their slots made resident by the caller's pack), the column's items
  // split into the resident and the missing pass: each pass's metadata (the resident over the routing's at ``em_at``,
  // the missing into the layer's LES region at ``les_at``) and its control packets (built from ``tpl``: the BD words
  // patched from the pass's items: the length, the slot's address, the chain links, the tails); a pass of no items
  // gets ``empty_tpl``. ``counts[0]``: the routed experts' count. Returns the misses.
  const volatile uint32_t* in = words;
  const auto t0 = std::chrono::steady_clock::now();
  for (;;) {
    _mm_mfence();
    for (size_t i = 0; i < n_probe; i++) _mm_clflush(words + probe[i]);
    _mm_mfence();
    size_t i = 0;
    while (i < n_probe && in[probe[i]]) i++;
    if (i == n_probe) break;
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s)
      throw Error(std::format("its control packets not written after {} s (probe word {} still zero)", timeout_s,
                              probe[i]));
  }
  std::atomic_signal_fence(std::memory_order_seq_cst);
  const auto t_poll = std::chrono::steady_clock::now();
  if (times) times[0] = std::chrono::duration<double>(t_poll - t0).count();
  // (the routing's metadata in DDR: its cache lines dropped before the read, as the Python side's fetch did)
  for (size_t c = 0; c < n_cols; c++)
    for (int64_t w = 0; w < meta_w; w += 16) _mm_clflush(words + em_at[c] + w);
  _mm_mfence();
  std::vector<int64_t> ids;
  ids.reserve(n_cols * n_items);
  for (size_t c = 0; c < n_cols; c++) {
    const int32_t* m = reinterpret_cast<const int32_t*>(words + em_at[c]);
    const int64_t n = m[m_nitem];
    for (int64_t i = 0; i < n; i++) ids.push_back(m[items_at + item_words * i] & 255);
  }
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  // (each column's items split by their expert's slot *before* serving: resident (slot >= 0) or missing; their M_NT)
  std::vector<std::vector<int64_t>> ra(static_cast<size_t>(n_cols)), rb(static_cast<size_t>(n_cols));
  std::vector<int64_t> ntA(static_cast<size_t>(n_cols), 0), ntB(static_cast<size_t>(n_cols), 0);
  for (size_t c = 0; c < n_cols; c++) {
    const int32_t* m = reinterpret_cast<const int32_t*>(words + em_at[c]);
    const int64_t n = m[m_nitem];
    for (int64_t i = 0; i < n; i++) {
      const int32_t w = m[items_at + item_words * i];
      const bool res = s.slot[w & 255] >= 0;
      (res ? ra : rb)[c].push_back(i);
      const int64_t halves = ((w >> 9) & 1) - ((w >> 8) & 1) + 1;
      ((res ? ntA : ntB)[c]) += halves * per;
    }
  }
  const int64_t mcount = pool_serve(ids.data(), ids.size(), s, clock, miss);
  counts[0] = int64_t(ids.size());
  const int64_t chains = (task2_at > 0) ? 2 : 1;
  for (size_t c = 0; c < n_cols; c++) {
    int32_t* m = reinterpret_cast<int32_t*>(words + em_at[c]);
    int32_t* ml = reinterpret_cast<int32_t*>(words + les_at[c]);
    uint32_t* pr = words + pk_at[c];
    uint32_t* pm = words + les_at[c] + les_pk_word;
    const int64_t c0 = int64_t(c) - int64_t(c) % a_chain;
    const int32_t src_flags = m[m_flags];
    std::vector<int32_t> src(m, m + (meta_w < tpl_at ? meta_w : tpl_at));
    for (int pass = 0; pass < 2; pass++) {
      const std::vector<int64_t>& its = pass == 0 ? ra[size_t(c)] : rb[size_t(c)];
      int32_t* dst = pass == 0 ? m : ml;
      const int64_t nt = pass == 0 ? ntA[size_t(c)] : ntB[size_t(c)];
      const int64_t nth = pass == 0 ? ntA[size_t(c0)] : ntB[size_t(c0)];
      for (int64_t w = 0; w < src.size(); w++) dst[w] = src[size_t(w)];
      for (int64_t i = 0; i < n_items; i++)
        for (int64_t j = 0; j < item_words; j++)
          if (items_at + item_words * i + j < src.size()) dst[items_at + item_words * i + j] = 0;
      for (size_t k = 0; k < its.size(); k++) {
        const int64_t i = its[k];
        for (int64_t j = 0; j < item_words; j++) dst[items_at + item_words * k + j] = src[size_t(items_at + item_words * i + j)];
        dst[items_at + item_words * k] &= 0x3FF;
      }
      dst[m_nitem] = int32_t(its.size());
      dst[m_nt] = int32_t(nt);
      dst[m_nth] = int32_t(nth);
      dst[les_word] = pass == 0 ? 1 : (ra[size_t(c)].empty() ? 0 : 2);
      dst[m_flags] = src_flags | int32_t(les_flag);
      // (the pass's packets: from the template; the BD words of the pass's items)
      uint32_t* pk = pass == 0 ? pr : pm;
      const int64_t nn = int64_t(its.size());
      std::copy(tpl, tpl + pk_len, pk);
      if (nn == 0) {
        std::copy(empty_tpl, empty_tpl + pk_len, pk);
        continue;
      }
      for (int64_t k = 0; k < nn; k++) {
        const int32_t w = src[size_t(items_at + item_words * its[size_t(k)])];
        const int64_t e = w & 255, h0 = (w >> 8) & 1, h1 = (w >> 9) & 1;
        const int64_t chain = k / 5, idx = k % 5;
        const int64_t off = chain * (chains == 2 ? task2_at : 0) + 12 * idx;
        const uint64_t a = base + uint64_t(2 * s.slot[e] + h0) * uint64_t(stride);
        pk[off + 2] = uint32_t((h1 - h0 + 1) * stride / 4);
        pk[off + 3] = uint32_t(a);
        pk[off + 4] = (pk[off + 4] & ~0xFFFFu) | uint32_t(a >> 32) | uint32_t(a_packet_bits);
        pk[off + 8] = uint32_t(bd_w4);
        pk[off + 9] = uint32_t(bd_w5);
        const bool last = (idx == 4) || (k + 1 == nn) || ((k + 1) / 5 != chain);
        uint32_t w7 = uint32_t(bd_valid);
        if (!last) w7 |= uint32_t(bd_use_next) | (uint32_t(bd_ids[idx + 1]) << 27);
        if (chains == 2 && chain == 0 && last) w7 |= rel_ch;
        pk[off + 11] = w7;
      }
      for (int64_t k = 0; k < chains; k++) {
        const int64_t t = k * (chains == 2 ? task2_at : 0) + 12 * 5;
        const bool push = nn > 5 * k, done = (k + 1 == chains) || (nn <= 5 * (k + 1));
        pk[t + 1] = push ? ctl_push : ctl_lkcp;
        pk[t + 2] = push ? uint32_t(bd_ids[0]) : 0u;
        pk[t + 4] = (push && done) ? ctl_done : ctl_lkcp;
        pk[t + 5] = (push && done) ? 1u : 0u;
      }
    }
  }
  _mm_mfence();
  if (times) times[1] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_poll).count();
  return mcount;
}

}  // namespace artlite

