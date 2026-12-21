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

/// A decode step's cut (``moe.pool.Cuts``): waits until the layer's control packets are in DDR (each probe word of
/// ``words`` nonzero, its line flushed before every read; at most ``timeout_s``), takes each pushed BD's run of expert
/// halves k = 2 e + h (len_w: the BDs' length words, a BD pushed where it is nonzero, its address words after it;
/// addresses base + k stride, a run within one expert's two halves), serves the BDs' experts (``pool_serve``) and
/// rewrites their addresses to base + (2 slot + h) stride (the high word's packet bits kept), the lines flushed.
/// Returns (misses, distinct experts), the misses' pairs in miss. Throws on the timeout or a run of other halves.
std::pair<int64_t, int64_t> pool_cut(uint32_t* words, const int64_t* probe, size_t n_probe, const int64_t* len_w,
                                     size_t n_bd, uint64_t base, int64_t stride, const PoolSlots& s, int64_t clock,
                                     int64_t* miss, double timeout_s);

/// A decode step's LES routing cut (``moe.pool.Cuts.cut_les``): the routing's packets awaited (the probe words of
/// ``words``; at most ``timeout_s``), the routed experts served (``pool_serve``: the misses in ``miss``), the column's
/// items split into the resident and the missing pass (each pass's metadata: the resident over the routing's at
/// ``em_at``, the missing into the layer's LES region at ``les_at``; the pass's packets from ``tpl`` (``pk_len`` words)
/// with each item's BD words patched; a pass of no items ``empty_tpl``); ``counts[0]`` the routed experts' count.
/// Returns the misses. ``meta_w``: the metadata's words from the object's start to the templates (``tpl_at``); the
/// items at ``items_at``, ``item_words`` words each; ``m_flags``, ``m_nitem``, ``m_nt``, ``m_nth``, ``les_word`` and
/// ``les_flag``: the metadata's words; the shim BD words' constants: ``bd_first`` (the first BD's index), ``bd_step``
/// (its increment), ``bd_use_next``, ``bd_valid``, ``bd_w4``, ``bd_w5``, ``rel_ch``; the control words ``ctl_push``,
/// ``ctl_done``, ``ctl_lkcp``; ``max_items`` (a chain's items) and ``task2_at`` (the second chain's first word; 0: one);
/// ``a_chain``, ``per`` (a half's A objects): the passes' M_NTH.
int64_t pool_cut_les(uint32_t* words, const int64_t* probe, size_t n_probe, const int64_t* em_at, const int64_t* les_at,
                     const int64_t* pk_at, size_t n_cols, uint64_t base, int64_t stride, PoolSlots s, int64_t clock,
                     int64_t* miss, int64_t* counts, int64_t meta_w, int64_t items_at, int64_t item_words,
                     int64_t n_items, int64_t m_flags, int64_t m_nitem, int64_t m_nt, int64_t m_nth, int64_t les_word,
                     int64_t les_flag, int64_t tpl_at, int64_t pk_len, int64_t les_pk_word, const uint32_t* tpl,
                     const uint32_t* empty_tpl, int64_t max_items, int64_t task2_at, int64_t a_chain, int64_t per,
                     int64_t a_packet_bits, const int64_t* bd_ids, int64_t n_bd, int64_t bd_use_next, int64_t bd_valid,
                     int64_t bd_w4, int64_t bd_w5, uint32_t rel_ch, uint32_t ctl_push, uint32_t ctl_done,
                     uint32_t ctl_lkcp, double timeout_s, double* times);

}  // namespace artlite
