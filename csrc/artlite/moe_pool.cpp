// An expert pool's host side of a decode step (``moe/pool.py``, ``moe/mailbox.py``): the experts' scores and slots and
// the answers to the step's waits, on its critical path (the NPU waits for one after each MoE layer's routing).
// Compiled with -march=znver5 (CMakeLists.txt).

#include "artlite/moe_pool.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <format>
#include <iterator>
#include <limits>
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
constexpr int64_t kMargin = (250 + platform::kNapLateUs) * kUs;

// The m resident experts of the lowest scores, any layer's (ties: the earlier rows', then the lower ids), but the
// step's own (``used``: a bit each of row ``row``'s). One pass over the rows, ~1 us for 40 layers of 256 experts.
std::vector<std::pair<double, int64_t>> lowest(const PoolSlots& s, size_t m, int64_t row,
                                               const std::array<uint64_t, 4>& used) {
  std::vector<std::pair<double, int64_t>> out;  // (score, row times E plus id: a heap, the highest first)
  const int64_t n = s.rows * s.E;
  double bound = std::numeric_limits<double>::infinity();
  for (int64_t k = 0; k < n; k += 8) {
    const __mmask8 in = n - k >= 8 ? 0xFF : __mmask8((1 << (n - k)) - 1);
    const __mmask8 held = _mm512_mask_cmpge_epi64_mask(in, _mm512_maskz_loadu_epi64(in, s.slot + k),
                                                       _mm512_setzero_si512());
    unsigned low = _mm512_mask_cmplt_pd_mask(held, _mm512_maskz_loadu_pd(in, s.score + k), _mm512_set1_pd(bound));
    for (; low; low &= low - 1) {
      const int64_t x = k + std::countr_zero(low), e = x - row * s.E;
      if (s.score[x] >= bound || (e >= 0 && e < s.E && used[size_t(e / 64)] >> e % 64 & 1)) continue;
      out.emplace_back(s.score[x], x);
      std::push_heap(out.begin(), out.end());
      if (out.size() > m) {
        std::pop_heap(out.begin(), out.end());
        out.pop_back();
      }
      if (out.size() == m) bound = out.front().first;
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

// A step's experts of the layer at row ``row`` (a bit each) in slots (``PoolMailbox::serve``); returns the misses.
int64_t to_slots(const std::array<uint64_t, 4>& used, const PoolSlots& s, int64_t row, double decay, int64_t* miss) {
  int64_t* const slot = s.slot + row * s.E;
  double* const score = s.score + row * s.E;
  miss[0] = -1;
  for (int64_t e = 0; e < s.E; e++) score[e] *= decay;
  int64_t m = 0;
  for (size_t w = 0; w < used.size(); w++)
    for (uint64_t b = used[w]; b; b &= b - 1) {
      const int64_t e = int64_t(64 * w) + std::countr_zero(b);
      score[e] += 1;
      if (slot[e] < 0) miss[2 * m++] = e;
    }
  if (!m) return 0;
  int64_t empty = 0, j = 0;
  for (int64_t f = 0; f < s.G; f++) empty += s.expert[f] < 0;
  const auto out = m > empty ? lowest(s, size_t(m - empty), row, used) : std::vector<std::pair<double, int64_t>>{};
  if (empty + std::ssize(out) < m) throw Error(std::format("a step of more experts than the {} slots", s.G));
  const auto take = [&](int64_t f) {
    const int64_t e = miss[2 * j];
    s.expert[f] = row * s.E + e;
    slot[e] = f;
    miss[2 * j++ + 1] = f;
  };
  for (int64_t f = 0; empty && f < s.G && j < m; f++)
    if (s.expert[f] < 0) take(f);
  for (const auto& [score, x] : out) take(std::exchange(s.slot[x], -1));
  miss[2 * m] = -1;
  return m;
}

}  // namespace

PoolMailbox::PoolMailbox(uint32_t* words, size_t n_words, Layout layout, std::vector<Layer> layers, uint64_t base,
                         double decay, uint32_t wait, uint32_t go, int64_t bound_us, int64_t timeout_us)
    : words_(words), layout_(std::move(layout)), layers_(std::move(layers)), base_(base), decay_(decay), wait_(wait),
      go_(go), bound_(bound_us * kUs), timeout_(timeout_us * kUs) {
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

void PoolMailbox::begin(int64_t S) {
  for (size_t k = clean_ ? layers_.size() - 1 : 0; k < layers_.size(); k++) reset(k);
  clean_ = false;
  arrivals_ = &arrivals_of_[S];
  arrivals_->came.resize(layers_.size());
  arrivals_->steps++;
  waited_ = 0;
  went_ = platform::uptime_ns();
}

std::optional<PoolMailbox::Served> PoolMailbox::serve(size_t k, const PoolSlots& s, int64_t row, int64_t* miss) {
  const Layer& layer = layers_.at(k);
  uint32_t* const objects = words_ + layer.objects;
  const volatile uint32_t* const in = objects;  // (the NPU writes them)
  auto& came = arrivals_->came[k];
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
  came[arrivals_->steps % came.size()] = unwritten_ - went_;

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
  const int64_t m = to_slots(used, s, row, decay_, miss);
  const int64_t* const slot = s.slot + row * s.E;
  for (int64_t c = 0; c < layout_.cols; c++) {
    uint32_t* const col = objects + c * layout_.pitch;
    for (uint32_t i = 0; i < col[layout_.count]; i++) {
      const uint32_t it = col[layout_.items[i]];
      const uint64_t a = base_ + uint64_t(s.at[slot[it & 255]] + (it >> 8 & 1) * layer.stride);
      uint32_t* const w = col + layout_.addrs[i];
      w[0] = uint32_t(a);
      w[1] = (w[1] & ~0xFFFFu) | uint32_t(a >> 32);  // (its packet bits kept)
      _mm_clflush(w);
      _mm_clflush(w + 1);  // (another line for some items)
    }
  }
  _mm_mfence();
  if (!m && !go(k)) return std::nullopt;
  int64_t n = 0;
  for (const uint64_t w : used) n += std::popcount(w);
  return Served{n, m};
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
