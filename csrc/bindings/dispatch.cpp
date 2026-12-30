#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <functional>
#include <vector>

#include "artlite/error.h"
#include "artlite/kernel.h"
#include "artlite/shim.h"
#include "bindings/bindings.h"

using namespace nb::literals;

namespace {

using Buffers = nb::typed<nb::list, shim_xdna::bo>;
using BufferArg = nb::pointer_and_handle<shim_xdna::bo>;

// The Kernel Python sees. A pending asynchronous dispatch keeps its buffers referenced (inflight) until a wait retires
// it: the driver does not keep them alive. Members are destroyed in reverse order: the kernel, whose destructor waits
// for its pending dispatches, before the references.
struct PyKernel {
  std::vector<nb::object> inflight;
  artlite::Kernel k;

  PyKernel(shim_xdna::device& dev, shim_xdna::hw_ctx& ctx) : k(dev, ctx) {}
};

std::vector<std::reference_wrapper<shim_xdna::bo>> buffer_refs(const Buffers& data_bufs) {
  std::vector<std::reference_wrapper<shim_xdna::bo>> refs;
  refs.reserve(data_bufs.size());
  for (nb::handle b : data_bufs) refs.emplace_back(nb::cast<shim_xdna::bo&>(b));
  return refs;
}

void keep_inflight(PyKernel& self, const BufferArg& first, Buffers data_bufs) {
  self.inflight.push_back(nb::borrow(first.h));
  self.inflight.push_back(std::move(data_bufs));
}

// Run a blocking dispatch or wait without the GIL; afterwards drop the buffer references of the
// async dispatches it retired (all of them unless a wait kept some pending).
template <typename F>
void retire(PyKernel& self, F&& f) {
  auto drop = [&] {
    if (!self.inflight.empty() && self.k.dispatch_poll()) self.inflight.clear();
  };
  try {
    nb::gil_scoped_release release;
    f();
  } catch (...) {
    drop();
    throw;
  }
  drop();
}

}  // namespace

namespace artlite::bindings {

void bind_dispatch(nb::module_& m) {
  // --- Kernel ---
  nb::class_<PyKernel>(m, "Kernel")
      .def(nb::init<shim_xdna::device&, shim_xdna::hw_ctx&>(), "dev"_a, "ctx"_a,
           nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>())
      .def(
          "dispatch",
          [](PyKernel& self, shim_xdna::bo& ctrl_code, const Buffers& data_bufs, int64_t spin_after_us, int spin_cpu,
             size_t instr_bytes) {
            auto refs = buffer_refs(data_bufs);
            retire(self, [&] { self.k.dispatch(ctrl_code, refs, spin_after_us, spin_cpu, instr_bytes); });
          },
          "ctrl_code"_a, "data_bufs"_a, "spin_after_us"_a = -1, "spin_cpu"_a = 0, "instr_bytes"_a = 0,
          "Run a transaction and wait for it. spin_after_us >= 0: sleep that long after the submit, then poll for "
          "the end on CPU spin_cpu (the one taking the NPU's interrupts: awake when the completion comes); "
          "instr_bytes: its length from the BO's start (0: the whole BO).")
      .def(
          "dispatch_elf",
          [](PyKernel& self, shim_xdna::bo& instr_bo, const Buffers& data_bufs, size_t instr_bytes) {
            auto refs = buffer_refs(data_bufs);
            retire(self, [&] { self.k.dispatch_elf(instr_bo, refs, instr_bytes); });
          },
          "instr_bo"_a, "data_bufs"_a, "instr_bytes"_a = 0)
      // --- Async dispatch ---
      .def(
          "dispatch_elf_async",
          [](PyKernel& self, BufferArg instr_bo, Buffers data_bufs, size_t instr_bytes) {
            auto refs = buffer_refs(data_bufs);
            {
              nb::gil_scoped_release release;  // (the NPU's turn may be another process's)
              self.k.dispatch_elf_async(*instr_bo.p, refs, instr_bytes);
            }
            keep_inflight(self, instr_bo, std::move(data_bufs));
          },
          "instr_bo"_a, "data_bufs"_a, "instr_bytes"_a = 0)
      .def(
          "dispatch_async",
          [](PyKernel& self, BufferArg ctrl_code, Buffers data_bufs, size_t instr_bytes) {
            auto refs = buffer_refs(data_bufs);
            {
              nb::gil_scoped_release release;  // (the NPU's turn may be another process's)
              self.k.dispatch_async(*ctrl_code.p, refs, instr_bytes);
            }
            keep_inflight(self, ctrl_code, std::move(data_bufs));
          },
          "ctrl_code"_a, "data_bufs"_a, "instr_bytes"_a = 0,
          "Submit a transaction and return (dispatch_wait waits for it); instr_bytes as dispatch's.")
      .def(
          "dispatch_wait",
          [](PyKernel& self, int64_t spin_after_us, int spin_cpu, size_t keep) {
            retire(self, [&] { self.k.dispatch_wait(spin_after_us, spin_cpu, keep); });
          },
          "spin_after_us"_a = -1, "spin_cpu"_a = 0, "keep"_a = 0,
          "Wait for every pending dispatch but the last ``keep`` (they run on, in order); raises DispatchError on a "
          "failure. spin_after_us >= 0: sleep until that long after the last "
          "asynchronous dispatch's submit, then poll on CPU spin_cpu (as dispatch does).")
      .def(
          "dispatch_poll", [](const PyKernel& self) { return self.k.dispatch_poll(); },
          "Whether every pending dispatch has finished (reads the command states, no syscall).")
      .def(
          "watch", [](PyKernel& self, std::vector<uint32_t> words) { self.k.watch(std::move(words)); }, "words"_a,
          "Words of the design's own (column, row, address: 3 values each) that a long dispatch's wait reads with the "
          "hang probe's registers (set_hang_probe; DispatchError.registers); on XRT nothing.");
  // --- The words of a transaction's transfers (a step's position: artlite.decode.model) ---
  m.def(
      "bd_words",
      [](Array<uint32_t> words, Array<const int64_t> at, Array<const int64_t> address, Array<const int64_t> nbytes) {
        const size_t n = at.shape(0), size = words.shape(0);
        if (address.shape(0) != n || nbytes.shape(0) != n) throw artlite::Error("bd_words: an address and a length per BD");
        for (size_t i = 0; i < n; i++) {
          const uint64_t w = uint64_t(at.data()[i]), a = uint64_t(address.data()[i]), b = uint64_t(nbytes.data()[i]);
          if (w >= size || w + 2 >= size || a >> 48 || !b || b % 4 || b >> 34) return int64_t(i);
          uint32_t* bd = words.data() + w;
          bd[0] = uint32_t(b / 4);
          bd[1] = uint32_t(a);
          bd[2] = (bd[2] & 0xFFFF0000u) | uint32_t(a >> 32);
        }
        return int64_t(-1);
      },
      "words"_a.noconvert(), "at"_a, "address"_a, "nbytes"_a,
      "The length, address low and address high of BDs at words[at ..] (word 2's packet bits stay); -1, or the first BD "
      "that does not fit the words or the hardware.");
}

}  // namespace artlite::bindings
