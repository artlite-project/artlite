#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "artlite/error.h"
#include "artlite/moe_host.h"
#include "artlite/moe_pool.h"
#include "bindings/bindings.h"

using namespace nb::literals;

namespace artlite::bindings {

void bind_moe(nb::module_& m) {
  // --- The MoE prefill's host step (artlite/moe: plan, ctl) ---
  m.def(
      "moe_route",
      [](Array<const float> logits, int64_t n, int64_t row, int per_col, int64_t pitch, int E, Array<int32_t, 2> ids,
         Array<float, 2> weights, bool sigmoid) {
        const int k = int(ids.shape(1));
        if (ids.shape(0) < size_t(n) || weights.shape(0) < size_t(n) || weights.shape(1) != ids.shape(1) ||
            (n && logits.shape(0) < size_t((n - 1) * row + (E / per_col - 1) * pitch + per_col)))
          throw artlite::Error("moe_route: arrays too small");
        nb::gil_scoped_release release;
        artlite::moe_route(logits.data(), n, row, per_col, pitch, E, k, sigmoid, ids.data(), weights.data());
      },
      "logits"_a, "n"_a, "row"_a, "per_col"_a, "pitch"_a, "E"_a, "ids"_a.noconvert(), "weights"_a.noconvert(),
      "sigmoid"_a = false,
      "The top k of n tokens' E logits (token t's at logits[t row ..], expert e at (e / per_col) pitch + e % per_col) "
      "into ids and weights (n x k), softmax or (sigmoid) sigmoid weights over the k: artlite::moe_route.");
  m.def(
      "moe_route_bias",
      [](Array<const float> logits, std::optional<Array<const float>> lo, int64_t n, int64_t row, int per_col,
         int64_t pitch, int E, Array<const float> bias, Array<const double> dscale, Array<int32_t, 2> ids,
         Array<double, 2> weights) {
        const int k = int(ids.shape(1));
        const size_t need = n && per_col ? size_t((n - 1) * row + (E / per_col - 1) * pitch + per_col) : 0;
        if (bias.shape(0) != size_t(E) || dscale.shape(0) != size_t(E) || ids.shape(0) < size_t(n) ||
            weights.shape(0) < size_t(n) || weights.shape(1) != size_t(k) || logits.shape(0) < need ||
            (lo && lo->shape(0) < need))
          throw artlite::Error("moe_route_bias: array shapes");
        nb::gil_scoped_release release;
        artlite::moe_route_bias(logits.data(), lo ? lo->data() : nullptr, n, row, per_col, pitch, E, k, bias.data(),
                                dscale.data(), ids.data(), weights.data());
      },
      "logits"_a, "lo"_a.none(), "n"_a, "row"_a, "per_col"_a, "pitch"_a, "E"_a, "bias"_a, "dscale"_a,
      "ids"_a.noconvert(), "weights"_a.noconvert(),
      "The top k (ids.shape[1]) of n tokens' biased keys float(sigmoid(l)) + bias into ids, and weights sigmoid(l) / "
      "(their sum + 1e-20) times dscale; logits as moe_route's, plus lo's (None: none): artlite::moe_route_bias.");
  m.def(
      "moe_plan",
      [](Array<const int32_t, 2> ids, int E, int chunk, Array<int32_t, 2> experts, Array<int32_t> counts,
         Array<int32_t, 2> sizes, Array<int32_t, 3> rows, Array<int64_t, 2> pos) {
        const int cols = int(experts.shape(0)), cap = int(experts.shape(1));
        if (counts.shape(0) != size_t(cols) || sizes.shape(0) != size_t(cols) || sizes.shape(1) != size_t(cap) ||
            rows.shape(0) != size_t(cols) || rows.shape(1) != size_t(cap) || rows.shape(2) != size_t(chunk) ||
            pos.shape(0) != ids.shape(0) || pos.shape(1) != ids.shape(1))
          throw artlite::Error("moe_plan: array shapes");
        nb::gil_scoped_release release;
        artlite::moe_plan(ids.data(), int64_t(ids.shape(0)), int(ids.shape(1)), E, cols, cap, chunk, experts.data(),
                          counts.data(), sizes.data(), rows.data(), pos.data());
      },
      "ids"_a, "E"_a, "chunk"_a, "experts"_a.noconvert(), "counts"_a.noconvert(), "sizes"_a.noconvert(),
      "rows"_a.noconvert(), "pos"_a.noconvert(),
      "The chunks of a routing (ids n x k) dealt to experts.shape[0] columns of experts.shape[1] chunks: "
      "artlite::moe_plan.");
  m.def(
      "ctl_assemble",
      [](Array<uint32_t> out, uint64_t base, Array<const uint32_t> block0,
         const std::vector<std::pair<Array<const uint32_t>, Array<const int64_t, 2>>>& templates,
         Array<const int32_t> blocks, Array<const uint64_t, 2> bases, Array<const uint32_t> tails,
         std::optional<Array<const uint32_t>> lock_bits) {
        std::vector<artlite::CtlTemplate> ts;
        ts.reserve(templates.size());
        for (const auto& [w, s] : templates) {
          if (s.shape(0) && s.shape(1) != 4) throw artlite::Error("ctl_assemble: slots of 4");
          ts.push_back({{w.data(), w.shape(0)}, {s.data(), s.shape(0) * (s.shape(0) ? 4 : 0)}});
        }
        const size_t n = blocks.shape(0);
        if (bases.shape(0) < n || (lock_bits && lock_bits->shape(0) < n))
          throw artlite::Error("ctl_assemble: a base row (and lock bits) per block");
        nb::gil_scoped_release release;
        return artlite::ctl_assemble(out.data(), out.shape(0), base, {block0.data(), block0.shape(0)}, ts,
                                     {blocks.data(), n}, bases.data(), int(bases.shape(1)),
                                     {tails.data(), tails.shape(0)}, lock_bits ? lock_bits->data() : nullptr);
      },
      "out"_a.noconvert(), "base"_a, "block0"_a.noconvert(), "templates"_a.noconvert(), "blocks"_a,
      "bases"_a.noconvert(), "tails"_a.noconvert(), "lock_bits"_a.noconvert() = nb::none(),
      "A control stream into out (artlite::ctl_assemble): block 0, then block i from template blocks[i] (words, "
      "slots (S, 4): lo, hi (-1: lo alone), base index, offset) patched from bases[i], each with the tail that writes "
      "and pushes the next. Returns its words.");

  // --- An expert pool's decode (artlite/moe/pool.py) ---
  auto slots = [](Array<int64_t>& slot, Array<int64_t>& expert, Array<int64_t>& last, Array<int64_t, 2>& miss) {
    const size_t C = expert.shape(0);
    if (last.shape(0) != C || miss.shape(0) < C || miss.shape(1) != 2)
      throw artlite::Error("moe_pool: a slot table, its clocks and the misses' pairs of C entries");
    return artlite::PoolSlots{slot.data(), expert.data(), last.data(), int64_t(slot.shape(0)), int64_t(C)};
  };
  m.def(
      "moe_pool_serve",
      [slots](Array<const int64_t> ids, Array<int64_t> slot, Array<int64_t> expert, Array<int64_t> last, int64_t clock,
              Array<int64_t, 2> miss) {
        const artlite::PoolSlots s = slots(slot, expert, last, miss);
        nb::gil_scoped_release release;
        return artlite::pool_serve(ids.data(), ids.shape(0), s, clock, miss.data());
      },
      "ids"_a, "slot"_a.noconvert(), "expert"_a.noconvert(), "last"_a.noconvert(), "clock"_a, "miss"_a.noconvert(),
      "The slots of a step's distinct experts ids at clock (artlite::pool_serve): slot (E), expert and last (C) "
      "updated, the misses' (expert, slot) in miss (C x 2). Returns the misses.");
  m.def(
      "moe_pool_cut",
      [slots](Array<uint32_t> words, Array<const int64_t> probe, Array<const int64_t> len_w, uint64_t base,
              int64_t stride, Array<int64_t> slot, Array<int64_t> expert, Array<int64_t> last, int64_t clock,
              Array<int64_t, 2> miss, double timeout_s) {
        const artlite::PoolSlots s = slots(slot, expert, last, miss);
        const int64_t n = int64_t(words.shape(0));
        const auto outside = [n](const auto& a, int64_t past) {
          return std::any_of(a.data(), a.data() + a.shape(0), [&](int64_t i) { return i < 0 || i + past >= n; });
        };
        if (stride <= 0 || outside(probe, 0) || outside(len_w, 2))
          throw artlite::Error("moe_pool_cut: words outside the buffer");
        nb::gil_scoped_release release;
        return artlite::pool_cut(words.data(), probe.data(), probe.shape(0), len_w.data(), len_w.shape(0), base,
                                 stride, s, clock, miss.data(), timeout_s);
      },
      "words"_a.noconvert(), "probe"_a, "len_w"_a, "base"_a, "stride"_a, "slot"_a.noconvert(), "expert"_a.noconvert(),
      "last"_a.noconvert(), "clock"_a, "miss"_a.noconvert(), "timeout_s"_a,
      "A decode step's cut (artlite::pool_cut): the layer's control packets awaited in words (the probe words), their "
      "experts served at clock and their addresses rewritten to the slots. Returns (misses, distinct experts).");
  m.def(
      "moe_pool_cut_les",
      [slots](Array<uint32_t> words, Array<const int64_t> probe, Array<const int64_t> em_at, Array<const int64_t> les_at,
              Array<const int64_t> pk_at, uint64_t base, int64_t stride, Array<int64_t> slot, Array<int64_t> expert,
              Array<int64_t> last, int64_t clock, Array<int64_t, 2> miss, int64_t meta_w, int64_t items_at,
              int64_t item_words, int64_t n_items, int64_t m_flags, int64_t m_nitem, int64_t m_nt, int64_t m_nth,
              int64_t les_word, int64_t les_flag, int64_t tpl_at, Array<const uint32_t> tpl, Array<const uint32_t> empty_tpl,
              int64_t les_pk_word, int64_t max_items, int64_t task2_at, int64_t a_chain, int64_t per,
              int64_t a_packet_bits, Array<const int64_t> bd_ids, int64_t bd_use_next, int64_t bd_valid,
              int64_t bd_w4, int64_t bd_w5, uint32_t rel_ch, uint32_t ctl_push, uint32_t ctl_done, uint32_t ctl_lkcp,
              double timeout_s, Array<double> times) {
        const artlite::PoolSlots s = slots(slot, expert, last, miss);
        const int64_t n = int64_t(words.shape(0));
        const int64_t ncol = em_at.shape(0);
        const auto outside = [n](const auto& a, int64_t past) {
          return std::any_of(a.data(), a.data() + a.shape(0), [&](int64_t i) { return i < 0 || i + past >= n; });
        };
        const bool timed = times.shape(0) >= 2;
        if (stride <= 0 || les_at.shape(0) != ncol || pk_at.shape(0) != ncol || outside(probe, 0) ||
            outside(em_at, meta_w) || outside(les_at, les_pk_word) || outside(pk_at, 0) || tpl.shape(0) < 66 ||
            empty_tpl.shape(0) < 66 || bd_ids.shape(0) < 5)
          throw artlite::Error("moe_pool_cut_les: arrays outside the buffer");
        int64_t counts[1] = {0};
        nb::gil_scoped_release release;
        const int64_t m = artlite::pool_cut_les(words.data(), probe.data(), probe.shape(0), em_at.data(), les_at.data(),
                                                pk_at.data(), size_t(ncol), base, stride, s, clock, miss.data(), counts,
                                                meta_w, items_at, item_words, n_items, m_flags, m_nitem, m_nt, m_nth,
                                                les_word, les_flag, tpl_at, tpl.shape(0), les_pk_word, tpl.data(),
                                                empty_tpl.data(), max_items, task2_at, a_chain, per, a_packet_bits,
                                                bd_ids.data(), int64_t(bd_ids.shape(0)), bd_use_next, bd_valid, bd_w4,
                                                bd_w5, rel_ch, ctl_push, ctl_done, ctl_lkcp, timeout_s,
                                                timed ? times.data() : nullptr);
        return std::make_pair(m, counts[0]);
      },
      "words"_a.noconvert(), "probe"_a, "em_at"_a, "les_at"_a, "pk_at"_a, "base"_a, "stride"_a, "slot"_a.noconvert(),
      "expert"_a.noconvert(), "last"_a.noconvert(), "clock"_a, "miss"_a.noconvert(), "meta_w"_a, "items_at"_a,
      "item_words"_a, "n_items"_a, "m_flags"_a, "m_nitem"_a, "m_nt"_a, "m_nth"_a, "les_word"_a, "les_flag"_a,
      "tpl_at"_a, "tpl"_a, "empty_tpl"_a, "les_pk_word"_a, "max_items"_a, "task2_at"_a, "a_chain"_a, "per"_a,
      "a_packet_bits"_a, "bd_ids"_a, "bd_use_next"_a, "bd_valid"_a, "bd_w4"_a, "bd_w5"_a, "rel_ch"_a,
      "ctl_push"_a, "ctl_done"_a, "ctl_lkcp"_a, "timeout_s"_a, "times"_a,
      "A decode step's LES routing cut (artlite::pool_cut_les): the routing's packets awaited in words, the routed "
      "experts served at clock, the items split into the resident (over the routing's metadata) and the missing pass "
      "(its own region: les_at, its packets les_pk_word words on) with their packets from the templates. Returns "
      "(misses, distinct experts).");
}

}  // namespace artlite::bindings
