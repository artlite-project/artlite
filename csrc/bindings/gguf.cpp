#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>

#include "artlite/dequant.h"
#include "artlite/error.h"
#include "artlite/file_io.h"
#include "artlite/gguf_json.h"
#include "bindings/bindings.h"

using namespace nb::literals;

namespace artlite::bindings {

void bind_gguf(nb::module_& m) {
  m.def(
      "page_hint",
      [](Array<const uint8_t> map, std::string hint, Array<const int64_t> offsets, size_t nbytes) {
        const bool need = hint == "willneed", drop = hint == "dontneed";
        if (!need && !drop && hint != "populate") throw artlite::Error("page_hint: hint " + hint);
        nb::gil_scoped_release release;
        artlite::page_hint(map.data(), map.shape(0),
                           need ? artlite::PageHint::will_need : drop ? artlite::PageHint::dont_need
                                                                      : artlite::PageHint::populate,
                           {offsets.data(), offsets.shape(0)}, nbytes);
      },
      "map"_a.noconvert(), "hint"_a, "offsets"_a, "nbytes"_a,
      "A hint for the pages of the ranges [offset, offset + nbytes) of a file mapping (gguf_model.GGUFFile's): "
      "\"willneed\" reads them ahead into the file cache at once, \"dontneed\" gives the whole pages inside back "
      "(they stay in the file cache and come back on the next access), \"populate\" maps cached ones into the "
      "process ahead of its reads (Linux). On Linux madvise; on Windows PrefetchVirtualMemory and VirtualUnlock.");

  m.def(
      "gguf_strings_json",
      [](Array<const uint8_t> data, size_t pos, uint64_t count, std::optional<Array<const int64_t>> ids) {
        std::string json;
        {
          nb::gil_scoped_release release;
          json = artlite::gguf_strings_json({data.data(), data.shape(0)}, pos, count,
                                            ids ? std::span<const int64_t>(ids->data(), ids->shape(0))
                                                : std::span<const int64_t>());
        }
        return nb::bytes(json.data(), json.size());
      },
      "data"_a.noconvert(), "pos"_a, "count"_a, "ids"_a = nb::none(),
      "The JSON text of a GGUF metadata string array at byte pos of data (count x [u64 length, UTF-8 bytes]): "
      "without ids the array of the strings, with ids the object {string: id} of those strings.");

  m.def(
      "dequant_rows",
      [](std::string qtype, Array<const uint8_t, 2> raw, Array<float, 2> out) {
        if (out.shape(0) != raw.shape(0)) throw artlite::Error("dequant_rows: out's rows are not raw's");
        nb::gil_scoped_release release;  // (a prompt's rows: the worker thread that prepares the next chunk's)
        artlite::dequant_rows(qtype, raw.data(), raw.shape(0), raw.shape(1), out.shape(1), out.data());
      },
      "qtype"_a, "raw"_a.noconvert(), "out"_a.noconvert(),
      "GGUF rows (raw: (n, row bytes) of a tensor's blocks, a type of dequant_supported) dequantized into out (n, cols) fp32, "
      "its first cols columns: the values of gguf_model.QTensor.dequantize (its fp32 operations in their order).");
  m.def(
      "dequant_supported", [](std::string qtype) { return artlite::dequant_supported(qtype); }, "qtype"_a,
      "Whether dequant_rows reads the GGUF type.");
  m.def(
      "quantize_q8_0",
      [](Array<const uint16_t, 2> bf16, Array<uint8_t, 2> out) {
        if (out.shape(0) != bf16.shape(0) || out.shape(1) != bf16.shape(1) / 32 * 34)
          throw artlite::Error("quantize_q8_0: out is (rows, cols / 32 x 34)");
        nb::gil_scoped_release release;
        artlite::quantize_q8_0(bf16.data(), bf16.shape(0), bf16.shape(1), out.data());
      },
      "bf16"_a.noconvert(), "out"_a.noconvert(),
      "bf16 rows (their bits, (rows, cols)) as Q8_0 blocks into out (rows, cols / 32 x 34): ggml's "
      "quantize_row_q8_0_ref.");
}

}  // namespace artlite::bindings
