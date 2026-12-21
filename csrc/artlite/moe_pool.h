#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

namespace artlite {

/// One MoE layer's slots of an expert pool (``moe.pool.ExpertPool``): each of the E experts' slot (-1: not resident),
/// each of the C slots' expert (-1: empty) and last use (a clock; 0: never).
struct PoolSlots {
  int64_t* slot;
  int64_t* expert;
  int64_t* last;
  int64_t E, C;
};

/// The slots of a step's n distinct experts ``ids`` at clock ``clock`` (larger than every clock in ``last``): a resident
/// expert keeps its slot, the others take, in the order of ids, the least recently used slots that hold none of them
/// (empty ones first, ties to the lower slot); every one's last use becomes clock. Writes the m misses' (expert, slot)
/// pairs to miss (2 m words) and returns m. Throws where n > C or an id is not an expert.
int64_t pool_serve(const int64_t* ids, size_t n, const PoolSlots& s, int64_t clock, int64_t* miss);

/// A cut's outcome (``pool_cut``): the misses, the distinct experts, the microseconds it waited for the packets.
struct PoolCut {
  int64_t misses, experts, waited_us;
};

/// A decode step's cut (``moe.pool.Cuts``): waits until the layer's control packets are in DDR (each probe word of
/// ``words`` nonzero, its line flushed before every read; naps of ``kNapUs`` until ``nap_us`` after the call, then
/// polls; at most ``timeout_s``), takes each pushed BD's run of expert halves k = 2 e + h (len_w: the BDs' length
/// words, a BD pushed where it is nonzero, its address words after it; addresses base + k stride, a run within one
/// expert's two halves), serves the BDs' experts (``pool_serve``) and rewrites their addresses to base + (2 slot + h)
/// stride (the high word's packet bits kept), the lines flushed. The misses' pairs in miss. Throws on the timeout or a
/// run of other halves.
PoolCut pool_cut(uint32_t* words, const int64_t* probe, size_t n_probe, const int64_t* len_w, size_t n_bd,
                 uint64_t base, int64_t stride, const PoolSlots& s, int64_t clock, int64_t* miss, double timeout_s,
                 int64_t nap_us);

}  // namespace artlite
