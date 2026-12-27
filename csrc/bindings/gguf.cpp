#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "artlite/dequant.h"
#include "artlite/engram.h"
#include "artlite/error.h"
#include "artlite/file_reads.h"
#include "artlite/gguf_json.h"
#include "bindings/bindings.h"

using namespace nb::literals;

namespace artlite::bindings {

namespace {

struct PyReadStream {
  nb::object keep_parent;
  nb::object keep_out;
  std::unique_ptr<artlite::FileReads::Stream> stream;

  void finish() {
    if (stream) {
      {
        nb::gil_scoped_release release;
        stream->finish();
      }
      stream.reset();
    }
    keep_out = nb::none();
    keep_parent = nb::none();
  }

  ~PyReadStream() { finish(); }
};

std::vector<artlite::FileReads::Read> parse_reads(Array<uint8_t> out, Array<const int64_t, 2> reads) {
  if (reads.shape(1) != 4) throw artlite::Error("FileReads.read: reads are rows of (file, offset, bytes, at)");
  std::vector<artlite::FileReads::Read> rs(reads.shape(0));
  for (size_t i = 0; i < rs.size(); i++) {
    const int64_t* r = reads.data() + 4 * i;
    if (r[0] < 0 || r[1] < 0 || r[2] < 0 || r[3] < 0 || size_t(r[3]) > out.shape(0) ||
        size_t(r[2]) > out.shape(0) - size_t(r[3]))
      throw artlite::Error("FileReads.read: a read outside out");
    rs[i] = {uint32_t(r[0]), uint64_t(r[1]), size_t(r[2]), out.data() + r[3]};
  }
  return rs;
}

}  // namespace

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

  m.def(
      "engram_rows",
      [](Array<const int32_t> window, int ngram, int per, int32_t eos, Array<const uint64_t> mult,
         Array<const uint32_t> offset, Array<const uint32_t> size, Array<int32_t, 2> rows) {
        artlite::EngramHash h{ngram, per, eos, {mult.data(), mult.data() + mult.shape(0)},
                              {offset.data(), offset.data() + offset.shape(0)}, {size.data(), size.data() + size.shape(0)}};
        if (rows.shape(1) != size_t(h.heads()) || window.shape(0) != rows.shape(0) + size_t(ngram - 1))
          throw artlite::Error("engram_rows: rows (n, heads) of a window of ngram - 1 + n tokens");
        artlite::engram_rows(h, window.data(), rows.shape(0), rows.data());
      },
      "window"_a, "ngram"_a, "per"_a, "eos"_a, "mult"_a, "offset"_a, "size"_a, "rows"_a.noconvert(),
      "The n-gram table rows (n, heads) of the n positions at the end of window (the ngram - 1 tokens before them first, "
      "a negative id where the sequence has none): artlite::engram_rows (model_config.EngramConfig's hash).");
  m.def(
      "engram_gather",
      [](std::string qtype, Array<const uint8_t, 2> table, Array<const int32_t> rows, Array<uint16_t, 2> out) {
        if (out.shape(0) != rows.shape(0)) throw artlite::Error("engram_gather: out's rows are not rows'");
        nb::gil_scoped_release release;  // (a prompt's rows: the thread that gathers a chunk ahead)
        artlite::engram_gather(qtype, table.data(), table.shape(0), table.shape(1), out.shape(1), rows.data(),
                               rows.shape(0), out.data());
      },
      "qtype"_a, "table"_a.noconvert(), "rows"_a, "out"_a.noconvert(),
      "Rows of a table (table: (rows, row bytes) of a GGUF type, a type of dequant_supported) decoded into out (n, cols) "
      "as bf16 bits rounded to nearest even: artlite::engram_gather.");

  nb::class_<PyReadStream>(m, "FileReadStream")
      .def(
          "__enter__", [](PyReadStream& self) -> PyReadStream& { return self; }, nb::rv_policy::reference)
      .def("__exit__", [](PyReadStream& self, nb::args) { self.finish(); })
      .def("finish", &PyReadStream::finish,
           "Stop claiming new pieces and wait for all active workers to finish touching out.")
      .def(
          "next",
          [](PyReadStream& self) {
            if (!self.stream) return std::vector<uint32_t>{};
            nb::gil_scoped_release release;
            return self.stream->next();
          },
          "Wait until at least one group not yet returned completes, returning all newly completed group ids.");

  nb::class_<artlite::FileReads>(m, "FileReads")
      .def(nb::init<const std::vector<std::string>&, bool, unsigned>(), "paths"_a, "direct"_a, "threads"_a = 8,
           "The files of paths read at scattered offsets by threads threads (the caller among them): direct, past the "
           "system's file cache (Linux O_DIRECT, Windows unbuffered reads) where the file system allows it, else "
           "buffered without read-ahead: artlite::FileReads.")
      .def_prop_ro("direct", &artlite::FileReads::direct, "Whether every file reads past the file cache.")
      .def_ro_static("ALIGN", &artlite::FileReads::kAlign, "A direct read's alignment: its offset, length and buffer.")
      .def(
          "read",
          [](artlite::FileReads& self, Array<uint8_t> out, Array<const int64_t, 2> reads) {
            auto rs = parse_reads(out, reads);
            nb::gil_scoped_release release;
            self.read(rs);
          },
          "out"_a.noconvert(), "reads"_a,
          "Read each (file, offset, bytes, at) of reads (int64, n x 4) into out[at:at + bytes] (direct: offset, bytes "
          "and out's address at at multiples of 4096; a file's last read may end past it, those bytes left as they "
          "are).")
      .def(
          "stream",
          [](nb::object self_obj, nb::object out_obj, Array<const int64_t, 2> reads, Array<const int32_t> groups) {
            auto& self = nb::cast<artlite::FileReads&>(self_obj);
            auto out = nb::cast<Array<uint8_t>>(out_obj, false);
            auto rs = parse_reads(out, reads);
            if (groups.shape(0) != rs.size())
              throw artlite::Error("FileReads.stream: groups must have one entry per read");
            std::vector<uint32_t> gs(rs.size());
            for (size_t i = 0; i < rs.size(); i++) {
              if (groups.data()[i] < 0) throw artlite::Error("FileReads.stream: group ids must be non-negative");
              gs[i] = static_cast<uint32_t>(groups.data()[i]);
            }
            auto out_st = std::make_unique<PyReadStream>();
            out_st->keep_parent = std::move(self_obj);
            out_st->keep_out = std::move(out_obj);
            out_st->stream = std::make_unique<artlite::FileReads::Stream>(self, rs, gs);
            return out_st;
          },
          "out"_a.noconvert(), "reads"_a, "groups"_a,
          "Start a grouped read on the pool's workers, returning a FileReadStream context manager whose next() yields "
          "completed group ids as their reads finish while remaining reads continue in the background.")
      .def(
          "read_rows",
          [](artlite::FileReads& self, uint32_t file, uint64_t base, uint64_t stride, Array<const int32_t> rows,
             Array<uint8_t, 2> out) {
            if (out.shape(0) != rows.shape(0)) throw artlite::Error("FileReads.read_rows: out's rows are not rows'");
            nb::gil_scoped_release release;
            self.read_rows(file, base, stride, out.shape(1), {rows.data(), rows.shape(0)}, out.data());
          },
          "file"_a, "base"_a, "stride"_a, "rows"_a, "out"_a.noconvert(),
          "Rows of out.shape[1] bytes at file offset base + row stride of file `file` into out (n x row bytes), "
          "through the file cache (a FileReads opened without direct), none of the file's pages staying in the "
          "process; a row outside the file raises Error before any is read.");
}

}  // namespace artlite::bindings
