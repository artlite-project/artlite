#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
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
         Array<double, 2> weights, std::optional<Array<const int32_t>> offsets, bool clamp) {
        const int k = int(ids.shape(1));
        int64_t span = per_col ? (E / per_col - 1) * pitch + per_col : 0;  // (a row's floats read)
        if (offsets) {
          if (offsets->shape(0) != size_t(E)) throw artlite::Error("moe_route_bias: array shapes");
          span = 0;
          for (int e = 0; e < E; e++) {
            const int32_t at = offsets->data()[e];
            if (at < 0) throw artlite::Error("moe_route_bias: a negative offset");
            span = std::max<int64_t>(span, int64_t(at) + 1);
          }
        }
        const size_t need = n && span ? size_t((n - 1) * row + span) : 0;
        if (bias.shape(0) != size_t(E) || dscale.shape(0) != size_t(E) || ids.shape(0) < size_t(n) ||
            weights.shape(0) < size_t(n) || weights.shape(1) != size_t(k) || logits.shape(0) < need ||
            (lo && lo->shape(0) < need))
          throw artlite::Error("moe_route_bias: array shapes");
        nb::gil_scoped_release release;
        artlite::moe_route_bias(logits.data(), lo ? lo->data() : nullptr, n, row, per_col, pitch,
                                offsets ? offsets->data() : nullptr, E, k, bias.data(), dscale.data(), clamp,
                                ids.data(), weights.data());
      },
      "logits"_a, "lo"_a.none(), "n"_a, "row"_a, "per_col"_a, "pitch"_a, "E"_a, "bias"_a, "dscale"_a,
      "ids"_a.noconvert(), "weights"_a.noconvert(), "offsets"_a.noconvert() = nb::none(), "clamp"_a = false,
      "The top k (ids.shape[1]) of n tokens' biased keys float(sigmoid(l)) + bias into ids, and weights sigmoid(l) / "
      "(their sum + 1e-20; clamp: their sum, at least 2^-14) times dscale; logits as moe_route's, or (offsets) expert "
      "e's at offsets[e] of a token's row, plus lo's (None: none): artlite::moe_route_bias.");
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

  // --- An expert pool's decode (artlite/moe/mailbox.py) ---
  using Mailbox = artlite::PoolMailbox;
  nb::class_<Mailbox>(m, "PoolMailbox",
                      "The host's side of a pooled decode step's waits (artlite::PoolMailbox; artlite.moe.mailbox): "
                      "begin before the step's dispatch, then serve for each MoE layer, and go once its misses are "
                      "packed.")
      .def(
          "__init__",
          [](Mailbox* self, Array<uint32_t> words, int64_t cols, int64_t pitch, int64_t count,
             std::vector<int64_t> items, std::vector<int64_t> addrs,
             const std::vector<std::tuple<int64_t, int64_t, uint64_t, int64_t>>& layers, uint32_t wait, uint32_t go,
             int64_t bound_us, int64_t timeout_us) {
            std::vector<Mailbox::Layer> ls;
            for (const auto& [objects, line, base, stride] : layers) ls.push_back({objects, line, base, stride});
            new (self) Mailbox(words.data(), words.shape(0),
                               {cols, pitch, count, std::move(items), std::move(addrs)}, std::move(ls), wait, go,
                               bound_us, timeout_us);
          },
          "words"_a.noconvert(), nb::kw_only(), "cols"_a, "pitch"_a, "count"_a, "items"_a, "addrs"_a, "layers"_a,
          "wait"_a, "go"_a, "bound_us"_a, "timeout_us"_a, nb::keep_alive<1, 2>(),
          "words: the buffer as uint32; a column's routing objects (cols of them, pitch words apart): the words of its "
          "item count, its items and their BDs' addresses (low, then high); layers: (column 0's objects, the line's "
          "word, slot 0's device address, an expert half's bytes) each; wait, go: what a line says; bound_us: the "
          "waits of a step that counts, at most; timeout_us: a routing that has not come by then does not come.")
      .def("begin", &Mailbox::begin, "Before a step's dispatch: every routing unwritten, every line says wait.")
      .def(
          "serve",
          [](Mailbox& self, size_t k, Array<int64_t> slot, Array<int64_t> expert, Array<int64_t> last, int64_t clock,
             Array<int64_t, 2> miss) -> std::optional<std::pair<int64_t, int64_t>> {
            const size_t E = slot.shape(0), C = expert.shape(0);
            if (last.shape(0) != C || miss.shape(0) < C || miss.shape(1) != 2)
              throw artlite::Error("PoolMailbox.serve: the slots' experts, clocks and the misses' pairs: C entries");
            nb::gil_scoped_release release;
            const auto got = self.serve(k, {slot.data(), expert.data(), last.data(), int64_t(E), int64_t(C)}, clock,
                                        miss.data());
            if (!got) return std::nullopt;
            return std::pair(got->experts, got->misses);
          },
          "k"_a, "slot"_a.noconvert(), "expert"_a.noconvert(), "last"_a.noconvert(), "clock"_a,
          "miss"_a.noconvert(),
          "Layer k's experts in slots once its routing came: slot (E), expert and last (C) updated at clock, the "
          "misses' (expert, slot) in miss (C x 2). Returns (experts, misses), the go given where nothing missed; None: "
          "too late, the step does not count.")
      .def("go", &Mailbox::go, "k"_a, "Layer k's go, its misses packed; False: too late, the step does not count.")
      .def("release", &Mailbox::release, "Every layer's go: a step given up runs to its end.");
}

}  // namespace artlite::bindings
