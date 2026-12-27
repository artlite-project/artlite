// An expert pool's host side of a decode step (``moe/pool.py``, ``moe/mailbox.py``): stride-grouped S3-FIFO over the
// shared slots and the answers to the step's waits, on its critical path (the NPU waits for one after each MoE layer's
// routing).

#include "artlite/moe_pool.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <format>
#include <iterator>
#include <numeric>
#include <utility>
#include <vector>

#include "artlite/error.h"
#include "artlite/memory.h"
#include "artlite/platform.h"
#include "artlite/spin.h"

namespace artlite {

namespace {

// What the host leaves in the words of a routing it waits for: no count, item or address of a half is it.
constexpr uint32_t kUnwritten = ~0u;
constexpr int64_t kLineWords = 16;
constexpr int64_t kUs = 1000;  // (ns)
// The naps end this long before a routing's earliest time in the last steps. A poll through the whole wait would keep a
// core busy for the whole decode; it would save Qwen4's steps ~0.8% where every other core is idle too (the SoC's idle
// states). Qwen4's routings, ~1.1 ms apart, move by up to ~0.4 ms between steps: with a margin of 150 us about one a
// step comes before the poll starts.
constexpr int64_t kMargin = 250 * kUs;
constexpr uint8_t kMaxFreq = 3;  // (S3-FIFO 2-bit access counter per slot)

}  // namespace

PoolMailbox::PoolMailbox(uint32_t* words, size_t n_words, Layout layout, std::vector<Layer> layers,
                         std::vector<PoolGroup> groups, uint32_t wait, uint32_t go, int64_t bound_us,
                         int64_t timeout_us)
    : words_(words), layout_(std::move(layout)), layers_(std::move(layers)), groups_(std::move(groups)),
      fifos_(groups_.size()), wait_(wait), go_(go), bound_(bound_us * kUs), timeout_(timeout_us * kUs),
      came_(layers_.size()) {
  const Layout& l = layout_;
  if (l.items.size() != l.addrs.size() || l.cols < 1 || l.pitch % kLineWords || layers_.empty() || groups_.empty())
    throw Error("a pool mailbox: an address per item, whole lines per column, a layer and group at least");
  for (int64_t c = 0; c < l.cols; c++) {
    const int64_t at = c * l.pitch;
    counts_.push_back(at + l.count);
    marks_.push_back(at + l.count);
    for (size_t i = 0; i < l.items.size(); i++)
      marks_.insert(marks_.end(), {at + l.items[i], at + l.addrs[i], at + l.addrs[i] + 1});
  }
  std::sort(marks_.begin(), marks_.end());
  for (const int64_t m : marks_)
    if (const int64_t line = m / kLineWords * 64; lines_.empty() || lines_.back() != line) lines_.push_back(line);
  const int64_t n = int64_t(n_words);
  for (const Layer& y : layers_) {
    if (y.objects < 0 || y.objects % kLineWords || y.stride <= 0 || marks_.front() < 0 ||
        y.objects + marks_.back() >= n || y.line < 0 || y.line >= n)
      throw Error("a pool mailbox: words outside the buffer");
    if (y.group >= groups_.size() || y.local < 0 || y.local >= groups_[y.group].L)
      throw Error("a pool mailbox: layer group or index out of range");
  }
  for (size_t g = 0; g < groups_.size(); g++) {
    const PoolGroup& pg = groups_[g];
    if (pg.L < 1 || pg.E < 1 || pg.C < 1 || pg.G != pg.L * pg.C || pg.addrs.size() != size_t(pg.G))
      throw Error("a pool mailbox: invalid group dimensions");
    S3Fifo& f = fifos_[g];
    f.small_cap = std::max<size_t>(1, size_t(pg.G) / 10);
    f.main_cap = size_t(pg.G) > f.small_cap ? size_t(pg.G) - f.small_cap : 1;
    f.freq.assign(size_t(pg.G), 0);
    f.in_ghost.assign(size_t(pg.L * pg.E), 0);
    sync(g);
  }
}

int64_t PoolMailbox::group_miss_cap(size_t k) const {
  const PoolGroup& pg = groups_.at(layers_.at(k).group);
  return std::min(pg.E, pg.G);
}

void PoolMailbox::sync(size_t g_idx) {
  const PoolGroup& pg = groups_.at(g_idx);
  S3Fifo& f = fifos_.at(g_idx);
  f.small_q.clear();
  f.main_q.clear();
  f.free_slots.clear();
  std::fill(f.freq.begin(), f.freq.end(), uint8_t(0));
  // Rank occupied slots within each layer first (prefill settles layers in order, so raw clocks bias later layers
  // higher than earlier ones), then interleave layers by rank into small_q (coldest 10%) and main_q (hottest half freq=1).
  std::vector<std::vector<int32_t>> by_layer(size_t(pg.L));
  size_t total_occ = 0;
  for (int32_t s = 0; s < int32_t(pg.G); s++) {
    const int64_t l = pg.owner_layer[s];
    if (l >= 0 && pg.owner_expert[s] >= 0) {
      by_layer[size_t(l)].push_back(s);
      total_occ++;
    } else {
      f.free_slots.push_back(s);
    }
  }
  size_t max_len = 0;
  for (auto& v : by_layer) {
    std::sort(v.begin(), v.end(), [&pg](int32_t a, int32_t b) {
      return pg.last[a] != pg.last[b] ? pg.last[a] < pg.last[b] : a < b;
    });
    max_len = std::max(max_len, v.size());
  }
  std::vector<int32_t> occ;
  occ.reserve(total_occ);
  for (size_t r = 0; r < max_len; r++) {
    // Among layers at the same within-layer rank r, order by clock ascending so truly unused (clock 0) slots go first.
    std::vector<int32_t> row;
    for (const auto& v : by_layer)
      if (r < v.size()) row.push_back(v[r]);
    std::sort(row.begin(), row.end(), [&pg](int32_t a, int32_t b) {
      return pg.last[a] != pg.last[b] ? pg.last[a] < pg.last[b] : a < b;
    });
    occ.insert(occ.end(), row.begin(), row.end());
  }
  const size_t n_small = occ.size() > f.main_cap ? occ.size() - f.main_cap : 0;
  const size_t n_main = occ.size() - n_small;
  for (size_t i = 0; i < n_small; i++) f.small_q.push_back(occ[i]);
  for (size_t i = 0; i < n_main; i++) {
    const int32_t s = occ[n_small + i];
    f.main_q.push_back(s);
    if (i >= n_main / 2) f.freq[size_t(s)] = 1;
  }
}

int64_t PoolMailbox::to_slots(size_t g_idx, int64_t local, const int64_t* ids, size_t n, int64_t clock, int64_t* miss) {
  PoolGroup& pg = groups_[g_idx];
  S3Fifo& q = fifos_[g_idx];
  if (int64_t(n) > pg.G) throw Error(std::format("a step of {} experts for {} slots", n, pg.G));
  int64_t* const layer_slot = pg.slot + local * pg.E;
  int64_t m = 0;
  for (size_t i = 0; i < n; i++) {
    const int64_t e = ids[i];
    const int64_t s = layer_slot[e];
    if (s >= 0) {
      pg.last[s] = clock;  // (pinned against eviction during this step)
      if (q.freq[size_t(s)] < kMaxFreq) q.freq[size_t(s)]++;
    } else {
      miss[2 * m++] = e;
    }
  }
  const int32_t home_lo = int32_t(local * pg.C), home_hi = int32_t((local + 1) * pg.C);
  for (int64_t j = 0; j < m; j++) {
    const int64_t e = miss[2 * j];
    int32_t f = -1;
    if (!q.free_slots.empty()) {
      // Prefer the layer's own home slab first, then the lowest empty slot in the group.
      auto it = std::find_if(q.free_slots.begin(), q.free_slots.end(),
                             [home_lo, home_hi](int32_t s) { return s >= home_lo && s < home_hi; });
      if (it == q.free_slots.end()) it = q.free_slots.begin();
      f = *it;
      q.free_slots.erase(it);
    } else {
      // S3-FIFO eviction: one-hit wonders leave small_q (recorded in ghost_q), promoted items go to main_q;
      // main_q runs a 2-bit second-chance clock. Slots used in this step (last == clock) are never evicted.
      while (f < 0) {
        if (q.small_q.size() >= q.small_cap) {
          const size_t lim = q.small_q.size();
          for (size_t tries = 0; tries < lim && q.small_q.size() >= q.small_cap; tries++) {
            const int32_t x = q.small_q.front();
            q.small_q.pop_front();
            if (pg.last[x] == clock) {
              q.small_q.push_back(x);
              continue;
            }
            if (q.freq[size_t(x)] > 0) {
              q.freq[size_t(x)] = 0;
              q.main_q.push_back(x);
              if (q.main_q.size() > q.main_cap) break;
            } else {
              const int32_t gk = int32_t(pg.owner_layer[x] * pg.E + pg.owner_expert[x]);
              if (!q.in_ghost[size_t(gk)]) {
                q.in_ghost[size_t(gk)] = 1;
                q.ghost_q.push_back(gk);
                while (q.ghost_q.size() > size_t(pg.G)) {
                  q.in_ghost[size_t(q.ghost_q.front())] = 0;
                  q.ghost_q.pop_front();
                }
              }
              f = x;
              break;
            }
          }
          if (f >= 0) break;
        }
        if (!q.main_q.empty()) {
          const size_t lim = q.main_q.size() * (size_t(kMaxFreq) + 2);
          for (size_t tries = 0; tries < lim; tries++) {
            const int32_t x = q.main_q.front();
            q.main_q.pop_front();
            if (pg.last[x] == clock) {
              q.main_q.push_back(x);
              continue;
            }
            if (q.freq[size_t(x)] > 0) {
              q.freq[size_t(x)]--;
              q.main_q.push_back(x);
            } else {
              f = x;
              break;
            }
          }
          if (f >= 0) break;
        }
        // Fallback when every slot in main_q is pinned by this step (only possible for tiny G): evict from small_q.
        const size_t slim = q.small_q.size();
        for (size_t tries = 0; tries < slim; tries++) {
          const int32_t x = q.small_q.front();
          q.small_q.pop_front();
          if (pg.last[x] == clock) {
            q.small_q.push_back(x);
            continue;
          }
          f = x;
          break;
        }
      }
      const int64_t old_l = pg.owner_layer[f], old_e = pg.owner_expert[f];
      if (old_l >= 0 && old_e >= 0) pg.slot[old_l * pg.E + old_e] = -1;
    }
    pg.owner_layer[f] = local;
    pg.owner_expert[f] = e;
    layer_slot[e] = f;
    pg.last[f] = clock;
    q.freq[size_t(f)] = 0;
    const size_t key = size_t(local * pg.E + e);
    if (q.in_ghost[key])
      q.main_q.push_back(f);
    else
      q.small_q.push_back(f);
    miss[2 * j + 1] = f;
  }
  return m;
}

void PoolMailbox::say(size_t k, uint32_t what) {
  uint32_t* const line = words_ + layers_[k].line;
  *line = what;
  memory::flush_lines(line, sizeof *line);
}

void PoolMailbox::reset(size_t k) {
  uint32_t* const objects = words_ + layers_[k].objects;
  for (const int64_t m : marks_) objects[m] = kUnwritten;
  memory::flush_line_offsets(objects, lines_.data(), lines_.size());
  say(k, wait_);
}

void PoolMailbox::begin() {
  for (size_t k = clean_ ? layers_.size() - 1 : 0; k < layers_.size(); k++) reset(k);
  clean_ = false;
  steps_++;
  waited_ = 0;
  went_ = platform::uptime_ns();
}

std::optional<PoolMailbox::Served> PoolMailbox::serve(size_t k, int64_t clock, int64_t* miss) {
  const Layer& layer = layers_.at(k);
  const PoolGroup& pg = groups_[layer.group];
  uint32_t* const objects = words_ + layer.objects;
  const volatile uint32_t* const in = objects;  // (the NPU writes them)
  auto& came = came_[k];
  const int64_t limit = platform::uptime_ns() + timeout_, first = went_ + std::ranges::min(came) - kMargin;
  unwritten_ = went_;
  for (;;) {  // (first the columns' counts, which the NPU writes after the packets; below, all words used here)
    const int64_t t = platform::uptime_ns();
    _mm_mfence();
    for (const int64_t m : counts_) _mm_clflush(objects + m);
    _mm_mfence();
    const auto left = std::ranges::count_if(counts_, [in](int64_t m) { return in[m] == kUnwritten; });
    if (!left) break;
    if (t > limit) return std::nullopt;
    const bool none = left == std::ssize(counts_);
    if (none) unwritten_ = t;
    if (none && t < first)
      platform::nap(std::chrono::microseconds(std::min<int64_t>(kNapUs, (first - t) / kUs)));
    else
      _mm_pause();
  }
  do {
    memory::flush_line_offsets(objects, lines_.data(), lines_.size());
    if (platform::uptime_ns() > limit) return std::nullopt;
  } while (std::ranges::any_of(marks_, [in](int64_t m) { return in[m] == kUnwritten; }));
  came[steps_ % came.size()] = platform::uptime_ns() - went_;

  std::array<uint64_t, 4> used{};  // (a bit per expert: an item's e has 8 bits)
  for (int64_t c = 0; c < layout_.cols; c++) {
    const uint32_t* const col = objects + c * layout_.pitch;
    if (col[layout_.count] > layout_.items.size())
      throw Error(std::format("column {}'s routing: {} items", c, col[layout_.count]));
    for (uint32_t i = 0; i < col[layout_.count]; i++) {
      const uint32_t it = col[layout_.items[i]];
      if (it >> 10 || (it & 255) >= pg.E) throw Error(std::format("column {}'s routing: item {:#x}", c, it));
      used[(it & 255) / 64] |= uint64_t(1) << it % 64;
    }
  }
  std::array<int64_t, 256> ids;
  size_t n = 0;
  for (size_t w = 0; w < used.size(); w++)
    for (uint64_t bbits = used[w]; bbits; bbits &= bbits - 1) ids[n++] = int64_t(64 * w) + std::countr_zero(bbits);
  const int64_t m = to_slots(layer.group, layer.local, ids.data(), n, clock, miss);
  const int64_t* const layer_slot = pg.slot + layer.local * pg.E;
  for (int64_t c = 0; c < layout_.cols; c++) {
    uint32_t* const col = objects + c * layout_.pitch;
    for (uint32_t i = 0; i < col[layout_.count]; i++) {
      const uint32_t it = col[layout_.items[i]];
      const uint64_t a = pg.addrs[size_t(layer_slot[it & 255])] + uint64_t(it >> 8 & 1) * uint64_t(layer.stride);
      uint32_t* const w = col + layout_.addrs[i];
      w[0] = uint32_t(a);
      w[1] = (w[1] & ~0xFFFFu) | uint32_t(a >> 32);  // (its packet bits kept)
      _mm_clflush(w);
      _mm_clflush(w + 1);  // (another line for some items)
    }
  }
  _mm_mfence();
  if (!m && !go(k)) return std::nullopt;
  return Served{int64_t(n), m};
}

bool PoolMailbox::go(size_t k) {
  say(k, go_);
  went_ = platform::uptime_ns();
  waited_ += went_ - unwritten_;
  if (waited_ > bound_) return false;
  if (k) reset(k - 1);  // (layer k's routing came: the NPU has read all of layer k - 1's)
  clean_ = k + 1 == layers_.size();
  return true;
}

void PoolMailbox::release() {
  for (size_t k = 0; k < layers_.size(); k++) say(k, go_);
  clean_ = false;
}

}  // namespace artlite
