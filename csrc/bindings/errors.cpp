#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cerrno>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include "artlite/error.h"
#include "artlite/shim.h"
#include "bindings/bindings.h"

using namespace nb::literals;

namespace artlite::bindings {

void bind_errors(nb::module_& m) {
  // --- Errors ---
  auto exc_error = nb::exception<artlite::Error>(m, "Error");
  nb::exception<artlite::ExecutableError>(m, "ExecutableError", exc_error);
  auto exc_dispatch = nb::exception<artlite::DispatchError>(m, "DispatchError", exc_error);
  // DispatchError carries .state (ert_cmd_state), .state_name, .health (the firmware's report
  // on a TIMEOUT as a dict, else None), .dump / .registers (a hang's array state, artlite.coredump;
  // else None) and .dump_note (where it comes from, or why there is none).
  nb::register_exception_translator(
      [](const std::exception_ptr& p, void* type) {
        try {
          std::rethrow_exception(p);
        } catch (const artlite::DispatchError& e) {
          nb::handle t(static_cast<PyObject*>(type));
          nb::object exc = t(e.what());
          exc.attr("state") = e.state;
          exc.attr("state_name") = std::string(shim_xdna::ert_cmd_state_name(e.state));
          if (e.health) {
            const auto& h = *e.health;
            nb::dict d;
            d["txn_op_idx"] = h.txn_op_idx;
            d["ctx_pc"] = h.ctx_pc;
            d["fatal_error_type"] = h.fatal_error_type;
            d["fatal_error_exception_type"] = h.fatal_error_exception_type;
            d["fatal_error_exception_pc"] = h.fatal_error_exception_pc;
            d["fatal_error_app_module"] = h.fatal_error_app_module;
            exc.attr("health") = d;
          } else {
            exc.attr("health") = nb::none();
          }
          if (e.dump) {  // (the words: 1 MB a tile, see HwContext.coredump)
            auto* keep = new std::shared_ptr<const std::vector<uint8_t>>(e.dump);
            nb::capsule owner(keep, [](void* p) noexcept {
              delete static_cast<std::shared_ptr<const std::vector<uint8_t>>*>(p);
            });
            exc.attr("dump") = nb::ndarray<nb::numpy, const uint32_t, nb::ndim<1>>(
                reinterpret_cast<const uint32_t*>(e.dump->data()), {e.dump->size() / 4}, owner);
          } else {
            exc.attr("dump") = nb::none();
          }
          if (e.registers) {  // (rows of column, row, address, value)
            auto* keep = new std::shared_ptr<const std::vector<uint32_t>>(e.registers);
            nb::capsule owner(keep, [](void* p) noexcept {
              delete static_cast<std::shared_ptr<const std::vector<uint32_t>>*>(p);
            });
            exc.attr("registers") = nb::ndarray<nb::numpy, const uint32_t, nb::ndim<2>>(
                e.registers->data(), {e.registers->size() / 4, 4}, owner);
          } else {
            exc.attr("registers") = nb::none();
          }
          exc.attr("dump_note") = e.dump_note;
          PyErr_SetObject(t.ptr(), exc.ptr());
        }
      },
      exc_dispatch.ptr());
  // (nanobind's std::function takes the GIL for each call, and drops its reference unless the interpreter has ended)
  m.def(
      "set_hang_probe",
      [](uint32_t ms, std::vector<uint32_t> shim, std::vector<uint32_t> memtile, std::vector<uint32_t> core) {
        artlite::set_hang_probe({ms, std::move(shim), std::move(memtile), std::move(core)});
      },
      "ms"_a, "shim"_a, "memtile"_a, "core"_a,
      "A dispatch still running after ms of a wait has these registers read in every tile of its context (per tile "
      "kind; 0 ms: never): the DispatchError of a hang carries them (artlite.npu_regs.hang_registers).");
  m.def("set_heap_reclaim", &shim_xdna::set_heap_reclaim, "f"_a,
        "f() is called when an instruction buffer does not fit: a DEV BO in a device heap that cannot grow (Linux "
        "before 7.2: one heap of 64 MB) or is at its maximum, or one XRT cannot make (it places them in the driver's "
        "heap). f frees an instruction buffer the process can spare and returns True for the allocation to be tried "
        "again (f is called again while it does not fit), False when nothing is left to free.");
  // A full device heap (ENOSPC: a DEV BO that does not fit): HeapFullError, an Error.
  static PyObject* heap_full = PyErr_NewException("artlite._native.HeapFullError", exc_error.ptr(), nullptr);
  m.attr("HeapFullError") = nb::handle(heap_full);
  // A request the driver does not serve (EOPNOTSUPP: e.g. reading AIE tiles on Linux's own driver):
  // NotImplementedError, a RuntimeError.
  nb::register_exception_translator([](const std::exception_ptr& p, void*) {
    try {
      std::rethrow_exception(p);
    } catch (const std::system_error& e) {
      if (e.code().value() == ENOSPC) {
        PyErr_SetString(heap_full, e.what());
        return;
      }
      if (e.code().value() != EOPNOTSUPP) throw;
      PyErr_SetString(PyExc_NotImplementedError, e.what());
    }
  });
}

}  // namespace artlite::bindings
