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
#include "artlite/platform.h"
#include "artlite/spin.h"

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

PoolCut pool_cut(uint32_t* words, const int64_t* probe, size_t n_probe, const int64_t* len_w, size_t n_bd,
                 uint64_t base, int64_t stride, const PoolSlots& s, int64_t clock, int64_t* miss, double timeout_s,
                 int64_t nap_us) {
  const volatile uint32_t* in = words;  // (the NPU writes them: every read from memory)
  auto unwritten = [&]() -> size_t {  // (the first probe word still zero, n_probe: none; each line dropped from the
                                      // caches, then read from DDR)
    _mm_mfence();
    for (size_t i = 0; i < n_probe; i++) _mm_clflush(words + probe[i]);
    _mm_mfence();
    size_t i = 0;
    while (i < n_probe && in[probe[i]]) i++;
    return i;
  };
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now(), until = t0 + std::chrono::microseconds(nap_us);
  const auto nap = std::chrono::microseconds(kNapUs);
  size_t i = unwritten();
  while (i < n_probe && Clock::now() + nap < until) {
    platform::nap(nap);
    i = unwritten();
  }
  if (i < n_probe) {
    platform::nap(std::chrono::duration_cast<std::chrono::microseconds>(until - Clock::now()));
    i = unwritten();
  }
  for (uint32_t spins = 1; i < n_probe; spins++) {
    _mm_pause();
    if (spins % 1024 == 0 && std::chrono::duration<double>(Clock::now() - t0).count() > timeout_s)
      throw Error(std::format("its control packets not written after {} s (probe word {} still zero)", timeout_s,
                              probe[i]));
    i = unwritten();
  }
  const int64_t waited = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count();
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
  return {m, int64_t(ids.size()), waited};
}

}  // namespace artlite
