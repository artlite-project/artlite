#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

namespace artlite {

/// One MoE layer's slots of an expert pool (``moe.pool.ExpertPool``): each of the E experts' slot (-1: not resident),
/// each of the C slots' expert (-1: empty) and last use (a clock; 0: never).
struct PoolSlots {
  int64_t* slot;
  int64_t* expert;
  int64_t* last;
  int64_t E, C;
};

/// The host's side of a pooled decode step's waits (``moe.mailbox``: the protocol). After each MoE layer's routing the
/// shims read the layer's line until it says go; the host waits for the routing in ``words`` (memory that the NPU reads
/// and writes past the CPU's caches), makes the experts named there resident, writes their slots' addresses into the
/// layer's control packets, then the go. Positions are indices of 32-bit words.
///
/// The shims stop waiting after a number of reads a step, and layers they ran without an answer computed with other
/// experts. So the time they may have waited is summed over the step, from the last poll that found no column's routing
/// to the go in memory (the time the system slept included): past ``bound_us`` the step does not count, and its caller
/// runs it again.
class PoolMailbox {
 public:
  /// A column's routing objects (``cols`` of them, ``pitch`` words apart): its number of items, its items (expert e |
  /// first half h0 << 8 | last half << 9), the first of the two address words of each item's BD in the control packets.
  struct Layout {
    int64_t cols, pitch, count;
    std::vector<int64_t> items, addrs;
  };
  /// A layer: column 0's routing objects, its line's word that says ``wait`` or ``go``, the device address of slot 0,
  /// the bytes of an expert's half (slot s's half h: at base + (2 s + h) stride).
  struct Layer {
    int64_t objects, line;
    uint64_t base;
    int64_t stride;
  };
  struct Served {
    int64_t experts, misses;
  };

  /// ``timeout_us``: a layer's routing has not come by then (the dispatch failed or hangs: its own wait says which).
  PoolMailbox(uint32_t* words, size_t n_words, Layout layout, std::vector<Layer> layers, uint32_t wait, uint32_t go,
              int64_t bound_us, int64_t timeout_us);

  /// Before a step of S tokens is dispatched, with none running: every layer's routing unwritten, every line says wait.
  void begin(int64_t S);
  /// Layer k's experts (the layers in turn) in slots, once its routing is in memory: naps until shortly before it came
  /// in the last steps of as many tokens, then polls. A resident expert keeps its slot; the others take, in the order of
  /// their ids, the least recently used slots that hold none of the layer's (empty ones first, ties to the lower slot);
  /// every one's last use becomes ``clock`` (larger than every clock in ``s.last``). Without a miss the go follows at
  /// once; else the caller packs the missed experts (``miss``: (expert, slot) pairs, 2 C words) and calls ``go``.
  /// Nothing: the step does not count (nor where no routing came in time). Throws where the words are no routing's, or
  /// it names more than C experts.
  std::optional<Served> serve(size_t k, const PoolSlots& s, int64_t clock, int64_t* miss);
  /// Layer k's experts are in their slots. False: the step does not count.
  bool go(size_t k);
  /// Every line says go: a step given up runs to its end.
  void release();

 private:
  void say(size_t k, uint32_t what);
  void reset(size_t k);

  uint32_t* words_;
  Layout layout_;
  std::vector<Layer> layers_;
  uint32_t wait_, go_;
  int64_t bound_, timeout_;  // (ns, as the times below)
  // of a layer's routing objects: the columns' counts, all words the host reads or rewrites, their lines (byte offsets)
  std::vector<int64_t> counts_, marks_, lines_;
  // the last steps of one size: per layer the time from the go before its routing to the last poll that did not find it
  // (a nap may end long after it came: no later than it, the next steps' naps end in time again)
  struct Arrivals {
    std::vector<std::array<int64_t, 8>> came;
    size_t steps = 0;
  };
  std::map<int64_t, Arrivals> arrivals_of_;  // (by a step's tokens: the layers of more tokens take longer)
  Arrivals* arrivals_ = nullptr;             // (the running step's)
  int64_t went_ = 0, unwritten_ = 0, waited_ = 0;  // (the last go; the last poll before a layer's routing; the sum)
  bool clean_ = false;  // (every layer but the last one is reset: ``go``)
};

}  // namespace artlite
