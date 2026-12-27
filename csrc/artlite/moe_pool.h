#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

namespace artlite {

/// Equal-stride MoE layers sharing G = L * C slots of an expert pool (``moe.pool.ExpertPool``):
/// ``slot`` is (L, E) (-1: not resident, else 0 .. G - 1), ``owner_layer`` and ``owner_expert`` are (G,) (-1: empty),
/// ``last`` is (G,) (access clock; 0: never), ``addrs`` is (G,) (device address of each slot's half 0).
struct PoolGroup {
  int64_t* slot;
  int64_t* owner_layer;
  int64_t* owner_expert;
  int64_t* last;
  std::vector<uint64_t> addrs;
  int64_t L, E, C, G;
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
  /// A layer: column 0's routing objects, its line's word that says ``wait`` or ``go``, its stride group and index
  /// within that group, and the bytes of an expert's half (slot s's half h: at group.addrs[s] + h * stride).
  struct Layer {
    int64_t objects, line;
    size_t group;
    int64_t local;
    int64_t stride;
  };
  struct Served {
    int64_t experts, misses;
  };

  /// ``timeout_us``: a layer's routing has not come by then (the dispatch failed or hangs: its own wait says which).
  PoolMailbox(uint32_t* words, size_t n_words, Layout layout, std::vector<Layer> layers, std::vector<PoolGroup> groups,
              uint32_t wait, uint32_t go, int64_t bound_us, int64_t timeout_us);

  /// Rebuild group ``g``'s S3-FIFO queues from its current slot table (after prefill settling or ``forget``).
  void sync(size_t g);
  /// Before a step is dispatched, with none running: every layer's routing unwritten, every line says wait.
  void begin();
  /// Layer k's experts (the layers in turn) in slots, once its routing is in memory: naps until shortly before it came
  /// in the last steps, then polls. A resident expert keeps its slot; misses take empty slots (preferring the layer's
  /// home slab) or evict from the layer's stride group via S3-FIFO, never evicting experts used in the current step;
  /// every one's last use becomes ``clock`` (larger than every clock in ``group.last``). Without a miss the go follows
  /// at once; else the caller packs the missed experts (``miss``: (expert, slot) pairs) and calls ``go``. Nothing: the
  /// step does not count (nor where no routing came in time). Throws where the words are no routing's, or it names
  /// more than G experts.
  std::optional<Served> serve(size_t k, int64_t clock, int64_t* miss);
  /// Layer k's experts are in their slots. False: the step does not count.
  bool go(size_t k);
  /// Every line says go: a step given up runs to its end.
  void release();

  size_t group_count() const { return groups_.size(); }
  int64_t group_miss_cap(size_t k) const;

 private:
  struct S3Fifo {
    std::deque<int32_t> small_q, main_q, ghost_q;
    std::vector<int32_t> free_slots;
    std::vector<uint8_t> freq;      // [G] 0 .. 3
    std::vector<uint8_t> in_ghost;  // [L * E] 0 or 1
    size_t small_cap = 1, main_cap = 1;
  };

  void say(size_t k, uint32_t what);
  void reset(size_t k);
  int64_t to_slots(size_t g_idx, int64_t local, const int64_t* ids, size_t n, int64_t clock, int64_t* miss);

  uint32_t* words_;
  Layout layout_;
  std::vector<Layer> layers_;
  std::vector<PoolGroup> groups_;
  std::vector<S3Fifo> fifos_;
  uint32_t wait_, go_;
  int64_t bound_, timeout_;  // (ns, as the times below)
  // of a layer's routing objects: the columns' counts, all words the host reads or rewrites, their lines (byte offsets)
  std::vector<int64_t> counts_, marks_, lines_;
  std::vector<std::array<int64_t, 8>> came_;  // (per layer, in the last steps: from the go before it to its routing)
  size_t steps_ = 0;
  int64_t went_ = 0, unwritten_ = 0, waited_ = 0;  // (the last go; the last poll before a layer's routing; the sum)
  bool clean_ = false;  // (every layer but the last one is reset: ``go``)
};

}  // namespace artlite
