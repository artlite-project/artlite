#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <string>
#include <vector>

#include "artlite/bpe.h"
#include "artlite/error.h"
#include "bindings/bindings.h"

using namespace nb::literals;

namespace artlite::bindings {

void bind_text(nb::module_& m) {
  using U32 = Array<const uint32_t>;
  using U8 = Array<const uint8_t>;
  auto pre = [&](const char* name, std::vector<uint32_t> (*fn)(const uint32_t*, const uint8_t*, size_t)) {
    m.def(
        name,
        [name, fn](U32 cp, U8 cls) {
          if (cls.shape(0) != cp.shape(0)) throw artlite::Error(std::string(name) + ": a class per codepoint");
          std::vector<uint32_t> v;
          {
            nb::gil_scoped_release nogil;
            v = fn(cp.data(), cls.data(), cp.shape(0));
          }
          return owned(std::move(v));
        },
        "cp"_a, "cls"_a,
        "The pieces' lengths (codepoints, uint32) of a llama.cpp pre-tokenizer over a text's codepoints and their "
        "classes (models.tokenizer.unicode_classes).");
  };
  pre("pretokenize_spark2_5", artlite::pretokenize_spark2_5);
  pre("pretokenize_flint", artlite::pretokenize_flint);
  pre("pretokenize_gpt4o", artlite::pretokenize_gpt4o);
  pre("pretokenize_minicpm5", artlite::pretokenize_minicpm5);
  nb::class_<artlite::BpeEncoder>(m, "BpeEncoder",
                                  "A byte-level BPE vocabulary's merges (the lowest rank first, as llama.cpp).")
      .def(nb::init<const std::vector<std::string>&, const std::vector<std::string>&, bool>(), "tokens"_a, "merges"_a,
           "ignore_merges"_a = false,
           "tokens: the vocabulary's strings (GPT-2's byte-level form), merges: 'a b' in rank order; ignore_merges: a "
           "piece that is a token is that token (llama.cpp's ignore_merges).")
      .def(
          "encode",
          [](const artlite::BpeEncoder& e, U32 cp, U32 lens) {
            std::vector<int32_t> v;
            {
              nb::gil_scoped_release nogil;
              v = e.encode(cp.data(), cp.shape(0), lens.data(), lens.shape(0));
            }
            return owned(std::move(v));
          },
          "cp"_a, "lens"_a, "The ids (int32) of a text's pieces: its codepoints and the pieces' lengths in codepoints.");
}

}  // namespace artlite::bindings
