#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "artlite/error.h"
#include "artlite/sampling.h"
#include "artlite/torch_randn.h"
#include "bindings/bindings.h"

using namespace nb::literals;
using artlite::bindings::Array;
using artlite::bindings::owned;

namespace {

// Sampling's arguments: a vocabulary's logits (any dtype: checked by logits_arg), candidates' ids and values, masks
// (outputs and masks are noconvert: bindings.h)
using Vector = nb::ndarray<nb::ro, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Ints = Array<const int32_t>;
using Floats = Array<const float>;
using FloatsOut = Array<float>;
using IntsOut = Array<int32_t>;
using Mask = Array<const uint32_t>;
// A half-precision matrix's rows (bf16 or fp16 words; the rows may be strided): noconvert
using HalfRows = nb::ndarray<const uint16_t, nb::ndim<2>, nb::device::cpu>;

artlite::Logits logits_arg(const Vector& x) {
  const nb::dlpack::dtype d = x.dtype();
  const bool bf16 = d == nb::dtype<uint16_t>() || d == nb::dtype<int16_t>() ||
                    (d.code == uint8_t(nb::dlpack::dtype_code::Bfloat) && d.bits == 16 && d.lanes == 1);
  if (!bf16 && d != nb::dtype<float>()) throw artlite::Error("logits: bf16 (or their bits as int16 / uint16) or fp32");
  return {x.data(), x.shape(0), bf16};
}

// A mask of n logits (artlite::top_logits' ``mask``): a word per 32 of them, or none.
const uint32_t* mask_arg(const std::optional<Mask>& mask, size_t n) {
  if (!mask) return nullptr;
  if (mask->shape(0) < (n + 31) / 32) throw artlite::Error("mask: a bit per logit (uint32 words)");
  return mask->data();
}

// A screened head over the arrays of an ``artlite.decode.screen.Screen``, which it keeps.
class HeadChoices {
 public:
  using Raw = nb::ndarray<nb::ro, nb::ndim<2>, nb::device::cpu>;

  HeadChoices(Raw raw, const std::string& qtype, size_t cols, Floats scale, Floats bound, Floats blocks,
              std::optional<Ints> tokens, size_t rows, float window)
      : raw_(raw), scale_(scale), bound_(bound), blocks_(blocks), tokens_(tokens), rows_(rows), window_(window) {
    using Rows = artlite::ScreenHead::Rows;
    const size_t n = scale.shape(0);
    Rows of;
    size_t need;  // (elements of a row)
    if (qtype == "Q6_K")
      of = Rows::Q6_K, need = cols / 256 * 210;
    else if (qtype == "Q8_0")
      of = Rows::Q8_0, need = cols / 32 * 34;
    else if (qtype == "BF16" || qtype == "F16")
      of = qtype == "F16" ? Rows::F16 : Rows::BF16, need = cols;
    else
      throw artlite::Error("ScreenHead: a Q6_K, Q8_0, F16 or BF16 head");
    const bool half = of == Rows::BF16 || of == Rows::F16;
    if (raw.dtype() != (half ? nb::dtype<uint16_t>() : nb::dtype<uint8_t>()) || raw.stride(1) != 1 ||
        need > raw.shape(1) || cols % (of == Rows::Q6_K ? 256 : of == Rows::Q8_0 ? 32 : 16))
      throw artlite::Error("ScreenHead: the head's rows as its type stores them");
    if (bound.shape(0) != n || (tokens ? tokens->shape(0) != n : n > raw.shape(0)) ||
        blocks.shape(0) != 4 * ((n + artlite::SCREEN_BLOCK - 1) / artlite::SCREEN_BLOCK))
      throw artlite::Error("ScreenHead: a scale, a bound and a row per logit, 4 numbers per block of SCREEN_BLOCK");
    head_ = {of,           raw.data(),    size_t(raw.stride(0)), cols, tokens ? tokens->data() : nullptr,
             scale.data(), bound.data(), blocks.data(),         n};
  }

  // The slots' choices: (values, ids, exact) of artlite::screen_tops, a (values, ids) pair per slot.
  nb::tuple tops(HalfRows logits, Array<const float, 2> g, Floats gnorm, size_t k, size_t seeds) const {
    const size_t m = logits.shape(0);
    if (logits.shape(1) != head_.n || logits.stride(1) != 1 || g.shape(0) != m || g.shape(1) != head_.cols ||
        gnorm.shape(0) != m || !k)
      throw artlite::Error("ScreenHead.tops: a slot's bf16 logits, the head's input and its norm each");
    k = std::min(k, head_.n);
    std::vector<float> values(m * k);
    std::vector<int32_t> ids(m * k);
    std::vector<size_t> count(m), exact(m);
    {
      nb::gil_scoped_release release;
      artlite::screen_tops(head_, logits.data(), size_t(logits.stride(0)), g.data(), gnorm.data(), m, k,
                           {seeds, rows_, window_}, values.data(), ids.data(), count.data(), exact.data());
    }
    nb::list out;
    size_t taken = 0;
    for (size_t s = 0; s < m; s++) {
      out.append(nb::make_tuple(owned(std::vector<float>(&values[s * k], &values[s * k] + count[s])),
                                owned(std::vector<int32_t>(&ids[s * k], &ids[s * k] + count[s]))));
      taken += exact[s];
    }
    return nb::make_tuple(out, taken);
  }

  // A slot's rows computed exactly: (ids, values) of artlite::screen_candidates.
  nb::tuple candidates(Array<const uint16_t> logits, Floats g, float gnorm, size_t k, size_t seeds) const {
    if (logits.shape(0) != head_.n || g.shape(0) != head_.cols)
      throw artlite::Error("ScreenHead.candidates: the slot's bf16 logits and the head's input");
    std::vector<float> values;
    std::vector<int32_t> ids;
    {
      nb::gil_scoped_release release;
      artlite::screen_candidates(head_, logits.data(), g.data(), gnorm, k, {seeds, rows_, window_}, ids, values);
    }
    return nb::make_tuple(owned(std::move(ids)), owned(std::move(values)));
  }

 private:
  Raw raw_;
  Floats scale_, bound_, blocks_;
  std::optional<Ints> tokens_;
  size_t rows_;
  float window_;
  artlite::ScreenHead head_;
};

}  // namespace

namespace artlite::bindings {

void bind_sampling(nb::module_& m) {
  // --- Sampling (models.sampling) ---
  m.def(
      "top_logits",
      [](Vector logits, size_t k, float cap, std::optional<Ints> at, std::optional<Floats> counts, float repeat,
         float presence, float frequency, std::optional<Ints> rows, std::optional<Mask> mask) {
        const artlite::Logits x = logits_arg(logits);
        const uint32_t* bits = mask_arg(mask, x.n);
        const size_t m = at ? at->shape(0) : 0;
        if ((counts ? counts->shape(0) : 0) != m) throw artlite::Error("top_logits: a count per recent logit");
        if (rows && rows->shape(0) != x.n) throw artlite::Error("top_logits: a row per logit");
        for (size_t j = 0; j < m; j++)
          if (size_t(at->data()[j]) >= x.n) throw artlite::Error("top_logits: a recent logit past the logits");
        k = std::min(k, x.n);
        std::vector<float> values(k);
        std::vector<int32_t> ids(k);
        {
          nb::gil_scoped_release release;
          const size_t n = artlite::top_logits(x, k, cap, m ? at->data() : nullptr, m ? counts->data() : nullptr, m,
                                               {repeat, presence, frequency}, rows ? rows->data() : nullptr,
                                               values.data(), ids.data(), bits);
          values.resize(n);
          ids.resize(n);
        }
        return std::make_pair(owned(std::move(values)), owned(std::move(ids)));
      },
      "logits"_a, "k"_a, "cap"_a = 0.0f, "at"_a = nb::none(), "counts"_a = nb::none(), "repeat"_a = 1.0f,
      "presence"_a = 0.0f, "frequency"_a = 0.0f, "rows"_a = nb::none(), "mask"_a.noconvert() = nb::none(),
      "The k largest of a vocabulary's logits (bf16 - a DLPack bfloat16 tensor or the bits as int16 / uint16 - or "
      "fp32) after a soft cap (cap > 0: tanh(l / cap) cap), the logits at ``at`` penalized (counts: their tokens' "
      "occurrences; repeat, presence, frequency: llama.cpp's penalties) and ranked with the others: their values "
      "(fp32, descending) and ids (the logits' indices, or rows[index]); mask: of the logits whose bit is set only (bit "
      "i % 32 of word i / 32): artlite::top_logits.");
  m.def(
      "mask_ids",
      [](Mask mask, size_t n, IntsOut ids) {
        const uint32_t* bits = mask_arg(mask, n);
        return artlite::mask_ids(bits, n, ids.data(), ids.shape(0));
      },
      "mask"_a.noconvert(), "n"_a, "ids"_a.noconvert(),
      "The logits a mask of n allows (bit i % 32 of word i / 32), ascending, into ids (the first len(ids)); how many "
      "there are: artlite::mask_ids.");
  m.def(
      "pick",
      [](Floats values, float temp, float top_p, float min_p, double u) {
        if (!values.shape(0)) throw artlite::Error("pick: no candidates");
        return artlite::pick(values.data(), values.shape(0), temp, top_p, min_p, u);
      },
      "values"_a, "temp"_a, "top_p"_a, "min_p"_a, "u"_a,
      "The index of the candidate (values descending) drawn by u in [0, 1) after softmax at temp, top_p, min_p: "
      "artlite::pick.");
  m.def(
      "max_prob",
      [](Vector logits) {
        const artlite::Logits x = logits_arg(logits);
        if (!x.bf16) throw artlite::Error("max_prob: bf16 logits");
        nb::gil_scoped_release release;
        return artlite::max_prob(static_cast<const uint16_t*>(x.data), x.n);
      },
      "logits"_a,
      "The largest of bf16 logits (its index, the first of equal ones) and its probability: artlite::max_prob.");
  m.def(
      "logsumexp",
      [](Vector logits, float cap) {
        const artlite::Logits x = logits_arg(logits);
        nb::gil_scoped_release release;
        return artlite::logsumexp(x, cap);
      },
      "logits"_a, "cap"_a = 0.0f,
      "log(sum(exp(l))) of a vocabulary's logits (bf16 or fp32, as top_logits takes them) after a soft cap (cap > 0: "
      "tanh(l / cap) cap): artlite::logsumexp.");
  // --- A screened LM head (artlite.decode.screen) ---
  m.def(
      "screen_stats",
      [](Array<const uint8_t, 2> raw, size_t cols, FloatsOut scale, FloatsOut bound) {
        const size_t n = scale.shape(0);
        if (cols % 256 || cols / 256 * 210 > raw.shape(1) || n > raw.shape(0) || bound.shape(0) != n)
          throw artlite::Error("screen_stats: Q6_K rows of cols columns, a scale and a bound per row");
        nb::gil_scoped_release release;
        artlite::screen_stats(raw.data(), n, raw.shape(1), cols, scale.data(), bound.data());
      },
      "raw"_a.noconvert(), "cols"_a, "scale"_a.noconvert(), "bound"_a.noconvert(),
      "Per row of a Q6_K matrix (raw: (rows, row bytes) of its GGUF blocks; the first len(scale) rows) what its high "
      "plane says of its logits: scale = 1 / (1 - rho), bound = the left-over deviation per unit of |g|, scaled: "
      "artlite::screen_stats.");
  m.def(
      "screen_lower",
      [](Vector logits, Floats scale, Floats bound, float gnorm, std::optional<Mask> mask) {
        const artlite::Logits x = logits_arg(logits);
        if (!x.bf16 || bound.shape(0) != x.n || scale.shape(0) != x.n)
          throw artlite::Error("screen_lower: bf16 logits, a scale and a bound per logit");
        nb::gil_scoped_release release;
        return artlite::screen_lower(static_cast<const uint16_t*>(x.data), scale.data(), bound.data(), gnorm, x.n,
                                     mask_arg(mask, x.n));
      },
      "logits"_a, "scale"_a, "bound"_a, "gnorm"_a, "mask"_a.noconvert() = nb::none(),
      "The largest lower bound of a screened head's logits (bf16), max(scale x - gnorm bound) (mask: of the allowed "
      "ones): artlite::screen_lower.");
  m.def(
      "screen_above",
      [](Vector logits, Floats scale, Floats bound, float gnorm, float thr, IntsOut ids, std::optional<Mask> mask) {
        const artlite::Logits x = logits_arg(logits);
        if (!x.bf16 || bound.shape(0) != x.n || scale.shape(0) != x.n)
          throw artlite::Error("screen_above: bf16 logits, a scale and a bound per logit");
        nb::gil_scoped_release release;
        return artlite::screen_above(static_cast<const uint16_t*>(x.data), scale.data(), bound.data(), gnorm, x.n, thr,
                                     ids.data(), ids.shape(0), mask_arg(mask, x.n));
      },
      "logits"_a, "scale"_a, "bound"_a, "gnorm"_a, "thr"_a, "ids"_a.noconvert(),
      "mask"_a.noconvert() = nb::none(),
      "The indices of a screened head's logits (bf16) with scale x + gnorm bound >= thr (mask: of the allowed ones), "
      "ascending, into ids (the first len(ids)); how many there are: artlite::screen_above.");
  m.def(
      "screen_dense",
      [](Vector logits, Floats scale, float floor, FloatsOut a) {
        const artlite::Logits x = logits_arg(logits);
        if (!x.bf16 || a.shape(0) != x.n || scale.shape(0) != x.n)
          throw artlite::Error("screen_dense: bf16 logits, a scale and a value per logit");
        nb::gil_scoped_release release;
        artlite::screen_dense(static_cast<const uint16_t*>(x.data), scale.data(), x.n, floor, a.data());
      },
      "logits"_a, "scale"_a, "floor"_a, "a"_a.noconvert(),
      "a = min(scale logits, floor) (bf16 logits as fp32): artlite::screen_dense.");
  m.attr("SCREEN_BLOCK") = artlite::SCREEN_BLOCK;
  m.def(
      "screen_blocks",
      [](Floats scale, Floats bound, FloatsOut out) {
        const size_t n = scale.shape(0);
        if (bound.shape(0) != n || out.shape(0) != 4 * ((n + artlite::SCREEN_BLOCK - 1) / artlite::SCREEN_BLOCK))
          throw artlite::Error("screen_blocks: a bound per scale, 4 numbers per block of SCREEN_BLOCK rows");
        artlite::screen_blocks(scale.data(), bound.data(), n, out.data());
      },
      "scale"_a, "bound"_a, "out"_a.noconvert(),
      "A screened head's extremes per block of SCREEN_BLOCK rows into out: artlite::screen_blocks.");
  m.def(
      "screen_seeds",
      [](Vector logits, IntsOut ids, FloatsOut xmax) {
        const artlite::Logits x = logits_arg(logits);
        if (!x.bf16 || xmax.shape(0) != (x.n + artlite::SCREEN_BLOCK - 1) / artlite::SCREEN_BLOCK)
          throw artlite::Error("screen_seeds: bf16 logits, a maximum per block of SCREEN_BLOCK");
        nb::gil_scoped_release release;
        return artlite::screen_seeds(static_cast<const uint16_t*>(x.data), x.n, ids.shape(0), ids.data(), xmax.data());
      },
      "logits"_a, "ids"_a.noconvert(), "xmax"_a.noconvert(),
      "The len(ids) largest screened logits (bf16) into ids, best first, and each block's largest into xmax; how many: "
      "artlite::screen_seeds.");
  m.def(
      "screen_reach",
      [](Vector logits, Floats scale, Floats bound, Floats blocks, Floats xmax, float gnorm, float lo, Ints skip,
         IntsOut ids, FloatsOut up) {
        const artlite::Logits x = logits_arg(logits);
        const size_t nblk = (x.n + artlite::SCREEN_BLOCK - 1) / artlite::SCREEN_BLOCK;
        if (!x.bf16 || bound.shape(0) != x.n || scale.shape(0) != x.n || blocks.shape(0) != 4 * nblk ||
            xmax.shape(0) != nblk || up.shape(0) != ids.shape(0))
          throw artlite::Error("screen_reach: bf16 logits, a scale and a bound per logit, a block's numbers");
        float lower = 0.0f;
        size_t c;
        {
          nb::gil_scoped_release release;
          c = artlite::screen_reach(static_cast<const uint16_t*>(x.data), scale.data(), bound.data(), blocks.data(),
                                    xmax.data(), x.n, gnorm, lo, skip.data(), skip.shape(0), ids.data(), up.data(),
                                    ids.shape(0), &lower);
        }
        return nb::make_tuple(c, lower);
      },
      "logits"_a, "scale"_a, "bound"_a, "blocks"_a, "xmax"_a, "gnorm"_a, "lo"_a, "skip"_a, "ids"_a.noconvert(),
      "up"_a.noconvert(),
      "The rows of a screened head's logits (bf16) with upper bound >= lo, not in skip (ascending), into ids and up, and "
      "the largest lower bound of the rows visited: (how many, that bound): artlite::screen_reach.");
  m.def(
      "screen_exact",
      [](Array<const uint8_t, 2> raw, Ints ids, Floats g) {
        const size_t rows = raw.shape(0), cols = g.shape(0), m = ids.shape(0);
        if (cols % 256 || cols / 256 * 210 > raw.shape(1)) throw artlite::Error("screen_exact: g's columns in Q6_K rows");
        for (size_t j = 0; j < m; j++)
          if (size_t(ids.data()[j]) >= rows) throw artlite::Error("screen_exact: a row past the matrix");
        std::vector<float> out(m);
        {
          nb::gil_scoped_release release;
          artlite::screen_exact(raw.data(), raw.shape(1), ids.data(), m, g.data(), cols, out.data());
        }
        return owned(std::move(out));
      },
      "raw"_a.noconvert(), "ids"_a, "g"_a,
      "The exact logits of rows ids of a Q6_K matrix (raw: (rows, row bytes) of its GGUF blocks) against g (cols,) "
      "fp32: artlite::screen_exact.");
  m.def(
      "screen_stats_q8",
      [](Array<const uint8_t, 2> raw, size_t cols, FloatsOut scale, FloatsOut bound) {
        const size_t n = scale.shape(0);
        if (cols % 32 || cols / 32 * 34 > raw.shape(1) || n > raw.shape(0) || bound.shape(0) != n)
          throw artlite::Error("screen_stats_q8: Q8_0 rows of cols columns, a scale and a bound per row");
        nb::gil_scoped_release release;
        artlite::screen_stats_q8(raw.data(), n, raw.shape(1), cols, scale.data(), bound.data());
      },
      "raw"_a.noconvert(), "cols"_a, "scale"_a.noconvert(), "bound"_a.noconvert(),
      "Per row of a Q8_0 matrix (raw: (rows, row bytes) of its GGUF blocks; the first len(scale) rows) what its high "
      "plane says of its logits (screen_stats'): artlite::screen_stats_q8.");
  m.def(
      "screen_exact_q8",
      [](Array<const uint8_t, 2> raw, Ints ids, Floats g) {
        const size_t rows = raw.shape(0), cols = g.shape(0), m = ids.shape(0);
        if (cols % 32 || cols / 32 * 34 > raw.shape(1)) throw artlite::Error("screen_exact_q8: g's columns in Q8_0 rows");
        for (size_t j = 0; j < m; j++)
          if (size_t(ids.data()[j]) >= rows) throw artlite::Error("screen_exact_q8: a row past the matrix");
        std::vector<float> out(m);
        {
          nb::gil_scoped_release release;
          artlite::screen_exact_q8(raw.data(), raw.shape(1), ids.data(), m, g.data(), cols, out.data());
        }
        return owned(std::move(out));
      },
      "raw"_a.noconvert(), "ids"_a, "g"_a,
      "The exact logits of rows ids of a Q8_0 matrix (raw: (rows, row bytes) of its GGUF blocks) against g (cols,) "
      "fp32: artlite::screen_exact_q8.");
  m.def(
      "q4_0_rows",
      [](HalfRows raw, bool bf16, size_t cols, Array<uint8_t, 2> out, unsigned threads) {
        const size_t n = out.shape(0);
        if (cols % 32 || cols > raw.shape(1) || raw.stride(1) != 1 || n > raw.shape(0) || out.shape(1) != cols / 32 * 18)
          throw artlite::Error("q4_0_rows: half-precision rows of cols columns, Q4_0 rows of cols / 32 blocks");
        nb::gil_scoped_release release;
        artlite::q4_0_rows(raw.data(), bf16, size_t(raw.stride(0)), n, cols, out.data(), threads);
      },
      "raw"_a.noconvert(), "bf16"_a, "cols"_a, "out"_a.noconvert(), "threads"_a = 0,
      "The first len(out) rows of a half-precision matrix (bf16 or fp16 words) as Q4_0 GGUF rows (a screened head's "
      "plane): artlite::q4_0_rows.");
  m.def(
      "screen_stats_plane",
      [](HalfRows raw, bool bf16, Array<const uint8_t, 2> q, size_t cols, FloatsOut scale, FloatsOut bound) {
        const size_t n = scale.shape(0);
        if (cols % 32 || cols > raw.shape(1) || raw.stride(1) != 1 || n > raw.shape(0) || n > q.shape(0) ||
            q.shape(1) != cols / 32 * 18 || bound.shape(0) != n)
          throw artlite::Error("screen_stats_plane: half-precision rows, their Q4_0 plane, a scale and a bound per row");
        nb::gil_scoped_release release;
        artlite::screen_stats_plane(raw.data(), bf16, size_t(raw.stride(0)), q.data(), n, cols, scale.data(),
                                    bound.data());
      },
      "raw"_a.noconvert(), "bf16"_a, "q"_a.noconvert(), "cols"_a, "scale"_a.noconvert(), "bound"_a.noconvert(),
      "Per half-precision row what its Q4_0 plane says of its logits (screen_stats'): artlite::screen_stats_plane.");
  m.def(
      "screen_exact_half",
      [](HalfRows raw, bool bf16, Ints ids, Floats g) {
        const size_t rows = raw.shape(0), cols = g.shape(0), m = ids.shape(0);
        if (cols % 16 || cols > raw.shape(1) || raw.stride(1) != 1)
          throw artlite::Error("screen_exact_half: g's columns in half-precision rows");
        for (size_t j = 0; j < m; j++)
          if (size_t(ids.data()[j]) >= rows) throw artlite::Error("screen_exact_half: a row past the matrix");
        std::vector<float> out(m);
        {
          nb::gil_scoped_release release;
          artlite::screen_exact_half(raw.data(), bf16, size_t(raw.stride(0)), ids.data(), m, g.data(), cols,
                                     out.data());
        }
        return owned(std::move(out));
      },
      "raw"_a.noconvert(), "bf16"_a, "ids"_a, "g"_a,
      "The exact logits of rows ids of a half-precision matrix (bf16 or fp16 words) against g (cols,) fp32: "
      "artlite::screen_exact_half.");
  nb::class_<HeadChoices>(m, "ScreenHead",
                         "A screened head's choices (artlite.decode.screen.Screen's arrays, read at every call): the "
                         "rows each computes exactly at most a step, and how far below the largest logit it reaches.")
      .def(nb::init<HeadChoices::Raw, const std::string&, size_t, Floats, Floats, Floats, std::optional<Ints>, size_t,
                    float>(),
           "raw"_a.noconvert(), "qtype"_a, "cols"_a, "scale"_a.noconvert(), "bound"_a.noconvert(),
           "blocks"_a.noconvert(), "tokens"_a.noconvert().none(), "rows"_a, "window"_a)
      .def("tops", &HeadChoices::tops, "logits"_a.noconvert(), "g"_a, "gnorm"_a, "k"_a, "seeds"_a,
           "Per slot (its bf16 logits' bits, its head input and that one's norm) the k largest exact logits, "
           "descending, and their ids; and how many rows were computed exactly: artlite::screen_tops.")
      .def("candidates", &HeadChoices::candidates, "logits"_a.noconvert(), "g"_a, "gnorm"_a, "k"_a, "seeds"_a,
           "A slot's rows computed exactly for its k largest logits, and their logits: artlite::screen_candidates.");
  // --- An image's initial noise (models.moss_image.sampling) ---
  m.def(
      "torch_randn",
      [](uint64_t seed, FloatsOut out) {
        nb::gil_scoped_release release;
        artlite::torch_randn(seed, out.data(), out.shape(0));
      },
      "seed"_a, "out"_a.noconvert(),
      "out (n >= 16 fp32) = torch.randn(n, generator=torch.Generator(\"cpu\").manual_seed(seed)) bit for bit: "
      "artlite::torch_randn.");
}

}  // namespace artlite::bindings
