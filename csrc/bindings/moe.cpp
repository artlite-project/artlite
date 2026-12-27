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
  const auto route_bias = [&]<class W>(W) {
    m.def(
        "moe_route_bias",
        [](Array<const float> logits, int64_t n, int64_t row, int per_col, int64_t pitch, int E,
           Array<const float> bias, Array<const double> dscale, Array<int32_t, 2> ids, Array<W, 2> weights,
           std::optional<Array<const int32_t>> offsets, bool clamp) {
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
              weights.shape(0) < size_t(n) || weights.shape(1) != size_t(k) || logits.shape(0) < need)
            throw artlite::Error("moe_route_bias: array shapes");
          nb::gil_scoped_release release;
          artlite::moe_route_bias(logits.data(), n, row, per_col, pitch, offsets ? offsets->data() : nullptr, E, k,
                                  bias.data(), dscale.data(), clamp, ids.data(), weights.data());
        },
        "logits"_a, "n"_a, "row"_a, "per_col"_a, "pitch"_a, "E"_a, "bias"_a, "dscale"_a,
        "ids"_a.noconvert(), "weights"_a.noconvert(), "offsets"_a.noconvert() = nb::none(), "clamp"_a = false,
        "The top k (ids.shape[1]) of n tokens' biased keys float(sigmoid(l)) + bias into ids, and weights sigmoid(l) / "
        "(their sum + 1e-20; clamp: their sum, at least 2^-14) times dscale; logits as moe_route's, or (offsets) "
        "expert e's at offsets[e] of a token's row: artlite::moe_route_bias.");
  };
  route_bias(double());
  route_bias(float());

  // (a plan's arrays: experts, counts, shared, sizes, rows)
  using Chunks = std::tuple<Array<int32_t, 2>, Array<int32_t>, Array<int32_t>, Array<int32_t, 2>, Array<int32_t, 3>>;
  static const auto chunks = [](const Chunks& p) {
    const auto& [experts, counts, shared, sizes, rows] = p;
    const size_t cols = experts.shape(0), cap = experts.shape(1);
    if (counts.shape(0) != cols || shared.shape(0) != cols || sizes.shape(0) != cols || sizes.shape(1) != cap ||
        rows.shape(0) != cols || rows.shape(1) != cap)
      throw artlite::Error("moe chunks: array shapes");
    return artlite::MoeChunks{int(cols),     int(cap),      int(rows.shape(2)), experts.data(),
                              counts.data(), shared.data(), sizes.data(),       rows.data()};
  };
  // (columns' streams: a row of out each, at device address ``at`` on; the words written)
  static const auto streams = [](Array<uint32_t, 2>& out, uint64_t at, size_t cols, const auto& fn) {
    if (out.shape(0) != cols) throw artlite::Error("control streams: a row of words per column");
    std::vector<int64_t> used(cols);
    {
      nb::gil_scoped_release release;
      fn(artlite::CtlOut{out.data(), out.shape(1), at, used.data()});
    }
    return used;
  };
  m.def(
      "moe_plan",
      [](Array<const int32_t, 2> ids, int E, const Chunks& p, Array<int32_t, 2> pos) {
        const artlite::MoeChunks c = chunks(p);
        if (pos.shape(0) != ids.shape(0) || pos.shape(1) != ids.shape(1)) throw artlite::Error("moe_plan: array shapes");
        nb::gil_scoped_release release;
        artlite::moe_plan(ids.data(), int64_t(ids.shape(0)), int(ids.shape(1)), E, c, pos.data());
      },
      "ids"_a, "E"_a, "chunks"_a, "pos"_a.noconvert(),
      "The chunks of a routing (ids n x k) into a plan's arrays (experts, counts, shared, sizes, rows), its pairs' rows "
      "into pos: artlite::moe_plan.");
  nb::class_<artlite::CtlBlocks>(m, "CtlBlocks",
                                 "What an operator's control streams are made of (artlite::CtlBlocks, "
                                 "artlite.moe.ctl.blocks).")
      .def(
          "__init__",
          [](artlite::CtlBlocks* self, Array<const uint32_t> block0, std::vector<std::pair<int32_t, int32_t>> fields,
             const std::vector<std::pair<Array<const uint32_t>, Array<const int64_t, 2>>>& bodies,
             Array<const uint32_t> tails, std::optional<std::tuple<int32_t, int32_t, uint32_t, uint32_t>> wait) {
            const auto words = [](const Array<const uint32_t>& a) {
              return std::vector<uint32_t>(a.data(), a.data() + a.shape(0));
            };
            std::vector<artlite::CtlBlocks::Body> bs;
            for (const auto& [w, s] : bodies) {
              if (s.shape(0) && s.shape(1) != 4) throw artlite::Error("CtlBlocks: slots of 4");
              auto& b = bs.emplace_back(words(w));
              for (size_t i = 0; i < s.shape(0); i++) {
                const int64_t* x = s.data() + 4 * i;
                b.slots.push_back({int32_t(x[0]), int32_t(x[1]), int32_t(x[2]), x[3]});
              }
            }
            artlite::CtlBlocks::Wait wt;
            if (wait) wt = {std::get<0>(*wait), std::get<1>(*wait), {std::get<2>(*wait), std::get<3>(*wait)}};
            new (self) artlite::CtlBlocks(words(block0), std::move(fields), std::move(bs), words(tails), wt);
          },
          "block0"_a, "fields"_a, "bodies"_a, "tails"_a, "wait"_a = nb::none(),
          "block0: the first block's words; fields: (word, field) of the first body's BD in it (0: length, 1, 2: "
          "address, 3: lock bits; 4, 5: the wait's address); bodies: (words, slots (S, 4): lo, hi (-1: lo alone), "
          "base, offset); tails: 2 x 15 words; wait: (its first word, its push's, the two words of no push).");
  m.def(
      "ctl_stream",
      [](const artlite::CtlBlocks& blocks, Array<uint32_t> out, uint64_t at, Array<const int32_t> bodies,
         Array<const uint64_t, 2> bases, std::optional<Array<const uint32_t>> locks) {
        const size_t n = bodies.shape(0);
        if (bases.shape(0) != n || (locks && locks->shape(0) != n)) throw artlite::Error("ctl_stream: array shapes");
        for (const auto& b : blocks.bodies)
          for (const auto& s : b.slots)
            if (size_t(s.base) >= bases.shape(1)) throw artlite::Error("ctl_stream: a block's base");
        nb::gil_scoped_release release;
        artlite::CtlWriter w(blocks, out.data(), out.shape(0), at);
        for (size_t i = 0; i < n; i++)
          w.put(bodies.data()[i], bases.data() + i * bases.shape(1), locks ? locks->data()[i] : 0, i + 1 == n);
        return w.words();
      },
      "blocks"_a, "out"_a.noconvert(), "at"_a, "bodies"_a, "bases"_a, "locks"_a = nb::none(),
      "A control stream into out, which the device reads at address at (artlite::CtlWriter): block 0, then body "
      "bodies[i] with the bases bases[i], its BD with the acquire bits locks[i]. Returns its words.");
  m.def(
      "moe_gather_streams",
      [](const artlite::CtlBlocks& blocks, const Chunks& p, uint64_t x, int64_t pitch, uint64_t xp, int64_t slot,
         int64_t group, std::pair<int, int> locks, Array<uint32_t, 2> out, uint64_t at) {
        const artlite::MoeChunks c = chunks(p);
        return streams(out, at, c.cols, [&](const artlite::CtlOut& o) {
          artlite::moe_gather_streams(blocks, c, x, pitch, xp, slot, group, locks, o);
        });
      },
      "blocks"_a, "chunks"_a, nb::kw_only(), "x"_a, "pitch"_a, "xp"_a, "slot"_a, "group"_a, "locks"_a,
      "out"_a.noconvert(), "at"_a, "The gathered norm's streams, column c's into out[c]: artlite::moe_gather_streams.");
  m.def(
      "moe_marks",
      [](const Chunks& p, Array<uint8_t> a, int64_t slot, int64_t group) {
        const artlite::MoeChunks c = chunks(p);
        if (a.shape(0) < size_t(int64_t(c.cols) * c.cap * slot) || slot < c.chunk / 8 * group)
          throw artlite::Error("moe_marks: the slots' room");
        nb::gil_scoped_release release;
        artlite::moe_marks(c, a.data(), slot, group);
      },
      "chunks"_a, "a"_a.noconvert(), nb::kw_only(), "slot"_a, "group"_a,
      "The markers of an expert GEMM's inputs a (bytes), in DRAM: artlite::moe_marks.");
  m.def(
      "moe_expert_streams",
      [](const artlite::CtlBlocks& blocks, const Chunks& p, uint64_t slab, int64_t stride,
         std::optional<Array<const int64_t>> runs, uint64_t a, int64_t a_slot, uint64_t c, int64_t c_slot, int m,
         int objects, size_t marker, std::pair<int, int> locks, bool ahead, int waits, int parts,
         Array<uint32_t, 2> out, uint64_t at) {
        const artlite::MoeChunks chunks_ = chunks(p);
        if (marker > out.shape(1)) throw artlite::Error("moe_expert_streams: the marker's room");
        if (parts < 1) throw artlite::Error("moe_expert_streams: the weights' parts");
        artlite::ExpertStreams e{slab, stride, {}, a, c, a_slot, c_slot, m, objects, marker, locks, ahead, waits, parts};
        if (runs) e.runs = {runs->data(), runs->shape(0)};
        return streams(out, at, chunks_.cols,
                       [&](const artlite::CtlOut& o) { artlite::moe_expert_streams(blocks, chunks_, e, o); });
      },
      "blocks"_a, "chunks"_a, nb::kw_only(), "slab"_a, "stride"_a, "runs"_a = nb::none(), "a"_a, "a_slot"_a, "c"_a,
      "c_slot"_a, "m"_a, "objects"_a, "marker"_a, "locks"_a, "ahead"_a = false, "waits"_a = 0, "parts"_a = 1,
      "out"_a.noconvert(), "at"_a, "An expert GEMM's streams, column c's into out[c]: artlite::moe_expert_streams.");
  m.def(
      "moe_combine_streams",
      [](const artlite::CtlBlocks& blocks, Array<const int32_t, 2> pos, int64_t T, int tokens, uint64_t y,
         int64_t span, int64_t row, Array<uint32_t, 2> out, uint64_t at) {
        if (tokens < 1) throw artlite::Error("moe_combine_streams: a mini-block's tokens");
        return streams(out, at, out.shape(0), [&](const artlite::CtlOut& o) {
          artlite::moe_combine_streams(blocks, pos.data(), int64_t(pos.shape(0)), T, int(pos.shape(1)),
                                       int(out.shape(0)), tokens, y, span, row, o);
        });
      },
      "blocks"_a, "pos"_a, nb::kw_only(), "T"_a, "tokens"_a, "y"_a, "span"_a, "row"_a,
      "out"_a.noconvert(), "at"_a,
      "The combine's streams, column c's into out[c]; y: the outputs' address, tokens, span: a mini-block's rows and "
      "bytes, row: a row's bytes: artlite::moe_combine_streams.");
  m.def(
      "moe_weights",
      [](Array<const float, 2> w, int64_t T, Array<float> out, int64_t pitch, int width, int shared,
         std::optional<Array<const float>> gate, int64_t row) {
        const int64_t n = int64_t(w.shape(0));
        if (T < 1 || out.shape(0) < size_t((T - 1) * pitch + width) ||
            (gate && n && gate->shape(0) < size_t((n - 1) * row + 1)))
          throw artlite::Error("moe_weights: arrays too small");
        nb::gil_scoped_release release;
        artlite::moe_weights({w.data(), n, int(w.shape(1)), shared, gate ? gate->data() : nullptr, row}, T, out.data(),
                             pitch, width);
      },
      "w"_a, "T"_a, "out"_a.noconvert(), "pitch"_a, "width"_a, "shared"_a = 0, "gate"_a = nb::none(), "row"_a = 0,
      "The combine's weights of T tokens (w: n x k, then zeros) into rows of width floats, pitch apart, in DRAM; at "
      "shared the shared expert's: sigmoid(gate[t row]), or 1: artlite::moe_weights.");

  // --- An expert pool's decode (artlite/moe/mailbox.py) ---
  using Mailbox = artlite::PoolMailbox;
  using GroupArg = std::tuple<Array<int64_t, 2>, Array<int64_t>, Array<int64_t>, Array<int64_t>, std::vector<uint64_t>, int64_t>;
  nb::class_<Mailbox>(m, "PoolMailbox",
                      "The host's side of a pooled decode step's waits (artlite::PoolMailbox; artlite.moe.mailbox): "
                      "begin before the step's dispatch, then serve for each MoE layer, and go once its misses are "
                      "packed.")
      .def(
          "__init__",
          [](Mailbox* self, Array<uint32_t> words, int64_t cols, int64_t pitch, int64_t count,
             std::vector<int64_t> items, std::vector<int64_t> addrs,
             const std::vector<std::tuple<int64_t, int64_t, size_t, int64_t, int64_t>>& layers,
             const std::vector<GroupArg>& groups, uint32_t wait, uint32_t go, int64_t bound_us, int64_t timeout_us) {
            std::vector<Mailbox::Layer> ls;
            ls.reserve(layers.size());
            for (const auto& [objects, line, group, local, stride] : layers)
              ls.push_back({objects, line, group, local, stride});
            std::vector<artlite::PoolGroup> gs;
            gs.reserve(groups.size());
            for (const auto& [slot, owner_layer, owner_expert, last, slot_addrs, C] : groups) {
              const int64_t L = int64_t(slot.shape(0)), E = int64_t(slot.shape(1));
              const int64_t G = int64_t(owner_layer.shape(0));
              if (owner_expert.shape(0) != size_t(G) || last.shape(0) != size_t(G) || slot_addrs.size() != size_t(G) ||
                  G != L * C)
                throw artlite::Error("PoolMailbox: group array shapes");
              gs.push_back({slot.data(), owner_layer.data(), owner_expert.data(), last.data(), slot_addrs, L, E, C, G});
            }
            new (self) Mailbox(words.data(), words.shape(0),
                               {cols, pitch, count, std::move(items), std::move(addrs)}, std::move(ls), std::move(gs),
                               wait, go, bound_us, timeout_us);
          },
          "words"_a.noconvert(), nb::kw_only(), "cols"_a, "pitch"_a, "count"_a, "items"_a, "addrs"_a, "layers"_a,
          "groups"_a, "wait"_a, "go"_a, "bound_us"_a, "timeout_us"_a, nb::keep_alive<1, 2>(), nb::keep_alive<1, 9>(),
          "words: the buffer as uint32; a column's routing objects (cols of them, pitch words apart): the words of its "
          "item count, its items and their BDs' addresses (low, then high); layers: (column 0's objects, the line's "
          "word, group id, local layer index, half stride) each; groups: (slot (L,E), owner_layer (G), owner_expert "
          "(G), last (G), slot device addresses (G), C) each; wait, go: what a line says; bound_us: the waits of a "
          "step that counts, at most; timeout_us: a routing that has not come by then does not come.")
      .def("sync", &Mailbox::sync, "group"_a,
           "Rebuild group's S3-FIFO queues from its current slot table (after prefill settling or forget).")
      .def("begin", &Mailbox::begin, "Before a step's dispatch: every routing unwritten, every line says wait.")
      .def(
          "serve",
          [](Mailbox& self, size_t k, int64_t clock, Array<int64_t, 2> miss) -> std::optional<std::pair<int64_t, int64_t>> {
            if (miss.shape(0) < size_t(self.group_miss_cap(k)) || miss.shape(1) != 2)
              throw artlite::Error("PoolMailbox.serve: miss array too small");
            nb::gil_scoped_release release;
            const auto got = self.serve(k, clock, miss.data());
            if (!got) return std::nullopt;
            return std::pair(got->experts, got->misses);
          },
          "k"_a, "clock"_a, "miss"_a.noconvert(),
          "Layer k's experts in slots once its routing came: group slot state updated at clock, the misses' (expert, "
          "slot) in miss. Returns (experts, misses), the go given where nothing missed; None: too late, the step does "
          "not count.")
      .def("go", &Mailbox::go, "k"_a, "Layer k's go, its misses packed; False: too late, the step does not count.")
      .def("release", &Mailbox::release, "Every layer's go: a step given up runs to its end.");
}

}  // namespace artlite::bindings
