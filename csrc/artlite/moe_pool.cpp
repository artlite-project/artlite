// An expert pool's host side of a decode step (``moe/pool.py``, ``moe/mailbox.py``): the per-layer LRU over the slots
// and the answers to the step's waits, on its critical path (the NPU waits for one after each MoE layer's routing).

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
// step comes before the poll starts. On Windows a high-resolution waitable timer wakes on ~0.5 ms ticks (up to ~0.85 ms
// past its request), so a wider margin keeps naps from overshooting the routing.
#ifdef _WIN32
constexpr int64_t kMargin = 900 * kUs;
#else
constexpr int64_t kMargin = 250 * kUs;
#endif

// The slots of a layer's n distinct experts ``ids`` (``PoolMailbox::serve``); returns the misses.
int64_t to_slots(const int64_t* ids, size_t n, const PoolSlots& s, int64_t clock, int64_t* miss) {
  if (int64_t(n) > s.C) throw Error(std::format("a step of {} experts for {} slots", n, s.C));
  int64_t m = 0;
  for (size_t i = 0; i < n; i++) {
    const int64_t e = ids[i];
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

}  // namespace

PoolMailbox::PoolMailbox(uint32_t* words, size_t n_words, Layout layout, std::vector<Layer> layers, uint32_t wait,
                         uint32_t go, int64_t bound_us, int64_t timeout_us)
    : words_(words), layout_(std::move(layout)), layers_(std::move(layers)), wait_(wait), go_(go),
      bound_(bound_us * kUs), timeout_(timeout_us * kUs), buckets_(1) {
  buckets_[0].came.resize(layers_.size());
  const Layout& l = layout_;
  if (l.items.size() != l.addrs.size() || l.cols < 1 || l.pitch % kLineWords || layers_.empty())
    throw Error("a pool mailbox: an address per item, whole lines per column, a layer at least");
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
  for (const Layer& y : layers_)
    if (y.objects < 0 || y.objects % kLineWords || y.stride <= 0 || marks_.front() < 0 ||
        y.objects + marks_.back() >= n || y.line < 0 || y.line >= n)
      throw Error("a pool mailbox: words outside the buffer");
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

void PoolMailbox::begin(size_t slots) {
  for (size_t k = clean_ ? layers_.size() - 1 : 0; k < layers_.size(); k++) reset(k);
  clean_ = false;
  if (slots >= buckets_.size()) buckets_.resize(slots + 1);
  Bucket& b = buckets_[slots];
  if (b.came.empty()) b.came.resize(layers_.size());
  bucket_ = slots;
  b.steps++;
  waited_ = 0;
  went_ = platform::uptime_ns();
}

std::optional<PoolMailbox::Served> PoolMailbox::serve(size_t k, const PoolSlots& s, int64_t clock, int64_t* miss) {
  const Layer& layer = layers_.at(k);
  uint32_t* const objects = words_ + layer.objects;
  const volatile uint32_t* const in = objects;  // (the NPU writes them)
  Bucket& b = buckets_[bucket_];
  auto& came = b.came[k];
  const int64_t limit = platform::uptime_ns() + timeout_, first = went_ + std::ranges::min(came) - kMargin;
  unwritten_ = went_;
  bool slept = false;  // (a nap ran and no poll since saw every column still unwritten: the nap may have overshot)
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
    if (none && t < first) {
      platform::nap(std::chrono::microseconds(std::min<int64_t>(kNapUs, (first - t) / kUs)));
      slept = true;
    } else {
      if (none) slept = false;
      _mm_pause();
    }
  }
  do {
    memory::flush_line_offsets(objects, lines_.data(), lines_.size());
    if (platform::uptime_ns() > limit) return std::nullopt;
  } while (std::ranges::any_of(marks_, [in](int64_t m) { return in[m] == kUnwritten; }));
  // (after an overshot nap, record the last unwritten poll rather than the late wake so min(came) moves down)
  came[b.steps % came.size()] = slept ? unwritten_ - went_ : platform::uptime_ns() - went_;

  std::array<uint64_t, 4> used{};  // (a bit per expert: an item's e has 8 bits)
  for (int64_t c = 0; c < layout_.cols; c++) {
    const uint32_t* const col = objects + c * layout_.pitch;
    if (col[layout_.count] > layout_.items.size())
      throw Error(std::format("column {}'s routing: {} items", c, col[layout_.count]));
    for (uint32_t i = 0; i < col[layout_.count]; i++) {
      const uint32_t it = col[layout_.items[i]];
      if (it >> 10 || (it & 255) >= s.E) throw Error(std::format("column {}'s routing: item {:#x}", c, it));
      used[(it & 255) / 64] |= uint64_t(1) << it % 64;
    }
  }
  std::array<int64_t, 256> ids;
  size_t n = 0;
  for (size_t w = 0; w < used.size(); w++)
    for (uint64_t b = used[w]; b; b &= b - 1) ids[n++] = int64_t(64 * w) + std::countr_zero(b);
  const int64_t m = to_slots(ids.data(), n, s, clock, miss);
  for (int64_t c = 0; c < layout_.cols; c++) {
    uint32_t* const col = objects + c * layout_.pitch;
    for (uint32_t i = 0; i < col[layout_.count]; i++) {
      const uint32_t it = col[layout_.items[i]];
      const uint64_t a = layer.base + uint64_t(2 * s.slot[it & 255] + (it >> 8 & 1)) * uint64_t(layer.stride);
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
