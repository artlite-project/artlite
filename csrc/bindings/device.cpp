#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "artlite/error.h"
#include "artlite/executable.h"
#include "artlite/file_io.h"
#include "artlite/shim.h"
#include "artlite/turn.h"
#include "bindings/bindings.h"

using namespace nb::literals;
using artlite::bindings::Array;

namespace {

std::atomic<size_t> user_bo_bytes{size_t(2) << 20};  // (alloc_host_buffer: from this size on, alloc_user_bo)

using IntDict = nb::typed<nb::dict, nb::str, int>;

}  // namespace

namespace artlite::bindings {

void bind_device(nb::module_& m) {
  m.def(
      "set_user_bo_bytes", [](size_t nbytes) { user_bo_bytes = nbytes; }, "nbytes"_a,
      "Device.alloc_host_buffer's buffers from this size on are user BOs (2 MB pages; 2 MB by default), smaller ones "
      "the driver's (4 KB pages): artlite-probe --diagnose measures both.");
  m.def("user_bo_bytes", [] { return size_t(user_bo_bytes); }, "set_user_bo_bytes' size.");
  m.def(
      "large_pages",
      []() -> std::optional<IntDict> {
#ifdef ARTLITE_SHIM_XRT
        const shim_xdna::large_pages_state s = shim_xdna::large_pages();
        IntDict d;
        d["page"] = s.page;
        d["asked"] = s.asked;
        d["privilege"] = s.privilege;
        d["large_bytes"] = s.large_bytes;
        d["small_bytes"] = s.small_bytes;
        d["refused"] = s.refused;
        return d;
#else
        return std::nullopt;
#endif
      },
      "The XRT backend's host allocations of a large page or more so far (None on the xdna backend, whose pages "
      "transparent huge pages decide): page (the large page's size; 0 unless ARTLITE_LARGE_PAGES=1 on Windows "
      "found the account's 'Lock pages in memory' right), asked (ARTLITE_LARGE_PAGES=1), privilege, large_bytes "
      "(on large pages), small_bytes (on 4 KB pages), refused (large-page allocations Windows refused).");

  // --- The NPU's turn between processes (turn.h) ---
  m.def(
      "turn_enter",
      [] {
        nb::gil_scoped_release release;
        artlite::turn::enter();
      },
      "Until this process holds the NPU's turn (nested holds count, each pending dispatch's among them): no other "
      "process's dispatch runs meanwhile. turn_leave gives a hold back.");
  m.def("turn_leave", [] { artlite::turn::leave(); }, "Give back a turn_enter hold.");
  m.def("turn_foreign", &artlite::turn::foreign,
        "The turns this process took after another process's: a change means another process's hardware context "
        "may have run on the NPU since.");
  m.def("turn_waited", &artlite::turn::waited,
        "Seconds this process has waited, over its lifetime, for another process's NPU turn to end; subtract it when "
        "timing this process's own work.");
  m.def("turn_contended", &artlite::turn::contended, "Whether another process waits for the NPU's turn.");
  m.def("turn_peers", &artlite::turn::peers,
        "Whether another process uses the NPU (any of these functions called, the process not ended): its turns may "
        "come between this process's dispatches.");
  m.def(
      "turn_pass",
      [] {
        nb::gil_scoped_release release;
        artlite::turn::pass();
      },
      "Holding nothing: until a process waiting for the NPU's turn has taken it (at most 50 ms), so that this "
      "process's next dispatch comes after its turn.");

  // --- Buffer (wraps shim_xdna::bo directly) ---
  nb::class_<shim_xdna::bo>(m, "Buffer")
      .def("__repr__",
           [](shim_xdna::bo& self) -> std::string {
             auto props = self.get_properties();
             return std::format("Buffer(type={}, size={} bytes, paddr=0x{:x})", self.type_to_name(),
                                props.size, props.paddr);
           })
      .def_prop_ro("size", [](shim_xdna::bo& self) -> size_t { return self.size(); })
      .def(
          "map",
          [](shim_xdna::bo& self) { return nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>(self.map(), {self.size()}); },
          nb::rv_policy::reference_internal,  // (the array's owner: the Buffer)
          "The buffer's host mapping as a uint8 array.")
      .def(
          "write",
          [](shim_xdna::bo& self, Array<const uint8_t> data, size_t offset) {
            size_t nbytes = data.shape(0);
            if (offset > self.size() || nbytes > self.size() - offset)
              throw artlite::Error("write: offset + nbytes exceeds buffer size");
            std::memcpy(static_cast<uint8_t*>(self.map()) + offset, data.data(), nbytes);
          },
          "data"_a, "offset"_a = 0)
      .def(
          "read_file",
          [](shim_xdna::bo& self, const std::string& path, size_t offset, uint64_t file_offset,
             int64_t nbytes) {
            if (nbytes < 0) nbytes = static_cast<int64_t>(artlite::file_size(path)) - static_cast<int64_t>(file_offset);
            nb::gil_scoped_release release;
            artlite::read_file(self, offset, path, file_offset, static_cast<size_t>(nbytes));
          },
          "path"_a, "offset"_a = 0, "file_offset"_a = 0, "nbytes"_a = -1,
          "Copy nbytes (default: the rest) of a file from file_offset into the buffer at offset: "
          "parallel reads, direct stores into DRAM (no sync needed before the device reads it).")
      .def("sync_to_device",
           [](shim_xdna::bo& self) { self.sync(shim_xdna::direction::host2device); })
      .def("sync_from_device",
           [](shim_xdna::bo& self) { self.sync(shim_xdna::direction::device2host); })
      .def(
          "sync_to_device",
          [](shim_xdna::bo& self, size_t size, size_t offset) {
            self.sync(shim_xdna::direction::host2device, size, offset);
          },
          "size"_a, "offset"_a)
      .def(
          "sync_from_device",
          [](shim_xdna::bo& self, size_t size, size_t offset) {
            self.sync(shim_xdna::direction::device2host, size, offset);
          },
          "size"_a, "offset"_a)
      .def(
          "sync_lines",
          [](shim_xdna::bo& self, Array<const int64_t> offsets) {
            self.sync_lines(offsets.data(), offsets.size());
          },
          "offsets"_a, "Host writes of 64-byte cache lines (their byte offsets) -> DDR.")
      .def_prop_ro("paddr", [](shim_xdna::bo& self) -> uint64_t { return self.get_paddr(); })
      .def(
          "paddr_in", [](shim_xdna::bo& self, const shim_xdna::hw_ctx& ctx) -> uint64_t { return self.paddr_in(ctx); },
          "ctx"_a,
          "The device address in a hardware context (on XRT an instruction buffer is made in each context's memory "
          "group, with a separate address in each).");

  // --- HwContext (wraps shim_xdna::hw_ctx directly) ---
  nb::class_<shim_xdna::hw_ctx>(m, "HwContext")
      .def("read_aie_reg", &shim_xdna::hw_ctx::read_aie_reg, "col"_a, "row"_a, "reg_addr"_a)
      .def(
          "status",
          [](const shim_xdna::hw_ctx& self) {
            auto e = self.status();
            IntDict d;
            d["start_col"] = e.start_col;
            d["num_col"] = e.num_col;
            d["command_submissions"] = e.command_submissions;
            d["command_completions"] = e.command_completions;
            d["state"] = e.state;
            d["txn_op_idx"] = e.txn_op_idx;
            d["ctx_pc"] = e.ctx_pc;
            d["fatal_error_type"] = e.fatal_error_type;
            d["fatal_error_exception_type"] = e.fatal_error_exception_type;
            d["fatal_error_exception_pc"] = e.fatal_error_exception_pc;
            d["fatal_error_app_module"] = e.fatal_error_app_module;
            return d;
          },
          "The driver's entry of this context, with the firmware's health report (txn_op_idx, "
          "ctx_pc, fatal error fields). A firmware query: only after a clean failure, never while "
          "a job may be hung.")
      .def(
          "coredump",
          [](const shim_xdna::hw_ctx& self) {
            auto* v = new std::vector<uint8_t>(self.coredump());
            nb::capsule owner(v, [](void* p) noexcept { delete static_cast<std::vector<uint8_t>*>(p); });
            return nb::ndarray<nb::numpy, uint32_t, nb::ndim<1>>(v->data(), {v->size() / 4}, owner);
          },
          "The firmware's dump of the context's tiles as words (1 MB per tile: its address space from 0; column by "
          "column, rows from 0; artlite.coredump): the one the driver kept at its hang detection (auto coredump "
          "on), else the array now. Never while a command runs (the dump stops it: its wait then ends in the hang "
          "detection), nor after a hang detection that kept none (the restarted context's next command hangs). "
          "xdna-driver's module.");

  // --- KernelEntry ---
  nb::class_<artlite::KernelEntry>(m, "KernelEntry")
      .def_prop_ro(
          "asm_instr_runlist",
          [](nb::pointer_and_handle<artlite::KernelEntry> self) {
            using Words = nb::ndarray<nb::numpy, const uint32_t, nb::ndim<1>>;
            nb::list_builder out(self.p->asm_instr_runlist.size());
            for (const auto& insts : self.p->asm_instr_runlist) out.put(Words(insts.data(), {insts.size()}, self.h));
            return nb::typed<nb::list, Words>(out.commit());
          },
          "The control programs' words: read-only views of the entry's.");

  // --- Executable ---
  nb::class_<artlite::Executable>(m, "Executable")
      .def_static("from_files", &artlite::Executable::from_files, "pdi_path"_a, "insts_path"_a)
      .def(
          "entry",
          [](const artlite::Executable& self) -> const artlite::KernelEntry& {
            return self.entry(0);
          },
          nb::rv_policy::reference_internal);

  // --- Device (wraps shim_xdna::device directly) ---
  nb::class_<shim_xdna::device>(m, "Device")
      .def(nb::init<uint32_t>(), "device_index"_a = 0)
      .def(
          "alloc_host_buffer",
          [](shim_xdna::device& self, size_t size) {
            if (size >= user_bo_bytes) {
              nb::gil_scoped_release release;
              return self.alloc_user_bo(size);
            }
            return self.alloc_bo(size, static_cast<uint32_t>(XCL_BO_FLAGS_HOST_ONLY));
          },
          "size"_a, nb::keep_alive<0, 1>(),
          "A zeroed host buffer the NPU reads and writes; from 2 MB on (set_user_bo_bytes) in this process's "
          "memory, as alloc_user_buffer (the driver's own BOs have 4 KB pages, and DMA rows that each sit on a separate "
          "page run at a fraction of the rate: on Strix Halo 12 instead of 57 GB/s for 128-byte rows).")
      .def(
          "alloc_host_buffers",
          [](nb::pointer_and_handle<shim_xdna::device> self, const std::vector<size_t>& sizes) {
            std::vector<std::unique_ptr<shim_xdna::bo>> bos;
            {
              nb::gil_scoped_release release;
              bos = self.p->alloc_bos(sizes, user_bo_bytes);
            }
            nb::list_builder out(bos.size());
            for (auto& b : bos) {
              nb::object o = nb::cast(std::move(b));
              nb::keep_alive_obj(o, self.h);  // (as alloc_host_buffer's keep_alive<0, 1>)
              out.put(std::move(o));
            }
            return nb::typed<nb::list, shim_xdna::bo>(out.commit());
          },
          "sizes"_a,
          "Zeroed host buffers of the sizes, each as alloc_host_buffer's, allocated together. On the XRT backend they "
          "are ranges of one XRT buffer of exactly their size (a command lists at most 5 XRT buffers, and a buffer "
          "allocated alone lies in a shared 1 GB region that is pinned whole): what knows its buffers beforehand "
          "allocates them here.")
      .def(
          "alloc_user_buffer",
          [](shim_xdna::device& self, size_t size) {
            nb::gil_scoped_release release;
            return self.alloc_user_bo(size);
          },
          "size"_a, nb::keep_alive<0, 1>(),
          "A zeroed host buffer in this process's memory (2 MB pages faulted in by several threads, pinned by the "
          "driver): for large buffers (16 GB: ~0.3 s, a driver's BO 1.7 s). Like alloc_host_buffer otherwise.")
      .def(
          "alloc_insts_buffer",
          [](shim_xdna::device& self, size_t size) {
            return self.alloc_bo(size, static_cast<uint32_t>(XRT_BO_FLAGS_CACHEABLE));
          },
          "size"_a, nb::keep_alive<0, 1>())
      // create_context from Executable (uses first entry)
      // Each context uses a host resident 64 MB buffer which is memory mapped into
      // the ERT instance created to service the workload. The ctrlcode used by the
      // workload is copied into this special memory.
      .def(
          "create_context",
          [](shim_xdna::device& self, const artlite::Executable& exe) {
            auto& e = exe.entry(0);
            return self.create_hw_context(e.pdi, e.name);
          },
          "exe"_a, nb::keep_alive<0, 1>())
      // create_context from raw PDI + kernel name
      .def(
          "create_context",
          [](shim_xdna::device& self, Array<const uint8_t> pdi, std::string_view kernel_name) {
            std::span<const uint8_t> sp(pdi.data(), pdi.shape(0));
            return self.create_hw_context(sp, kernel_name);
          },
          "pdi"_a, "kernel_name"_a, nb::keep_alive<0, 1>())
      .def(
          "clocks",
          [](const shim_xdna::device& self) {
            auto c = self.query_clocks();
            return std::make_pair(c.mp_npu_mhz, c.h_mhz);
          },
          "(MP-NPU clock, H clock) in MHz as the driver reports them.")
      .def("driver_version", &shim_xdna::device::driver_version,
           "The DRM driver's name and version: amdxdna_accel_driver 0.6 / 0.8 / 0.10 are Linux 7.0 / 7.1 / 7.2's "
           "own (\"\" on XRT).")
      .def(
          "get_info",
          [](const shim_xdna::device& self, uint32_t param, nb::bytes query) {
            std::vector<uint8_t> buf(static_cast<const uint8_t*>(query.data()),
                                     static_cast<const uint8_t*>(query.data()) + query.size());
            size_t n = self.get_info(param, buf);
            return nb::bytes(reinterpret_cast<const char*>(buf.data()), std::min(n, buf.size()));
          },
          "param"_a, "query"_a,
          "The driver's GET_INFO answer for param (DRM_AMDXDNA_QUERY_*) in a buffer of query's size that starts as "
          "query (the input of queries that take one: telemetry's type), cut to the size the driver reports "
          "(artlite-probe --diagnose: sensors, firmware telemetry). NotImplementedError on XRT.")
      .def("auto_coredump", &shim_xdna::device::auto_coredump,
           "Whether the driver keeps the dump of a context its hang detection stops (scripts/npu-coredump; False on "
           "a driver without it).")
      .def("power_mode", &shim_xdna::device::power_mode,
           "The NPU's power mode: 0 default, 1 low, 2 medium, 3 high, 4 turbo (-1 on XRT: xrt-smi reports it).")
      .def("heap_free", &shim_xdna::device::heap_free,
           "Bytes of the process's device heap (DEV BOs: alloc_insts_buffer) not in use yet, as the driver spends it "
           "(each BO rounded up to 32 KB, 128 KB per hardware context), of the heap BOs mapped so far.")
      .def_prop_ro("heap_fixed", &shim_xdna::device::heap_fixed,
                   "The driver refused to grow the device heap: one 64 MB heap per process (Linux before 7.2).")
      .def("grow_heap", &shim_xdna::device::grow_heap,
           "Add a 64 MB heap BO to the device heap; False where the driver cannot grow it (then heap_fixed) or at its "
           "maximum.")
      .def("busy_ns", &shim_xdna::device::busy_ns,
           "Device busy time of this Device's commands so far (fdinfo drm-engine, mailbox send to "
           "response). Reads a /proc file: keep it out of timed regions.")
      .def(
          "last_async_error",
          [](const shim_xdna::device& self) -> std::optional<IntDict> {
            auto e = self.last_async_error();
            if (!e) return std::nullopt;
            IntDict d;
            d["err_code"] = e->err_code;
            d["ts_us"] = e->ts_us;
            d["ex_err_code"] = e->ex_err_code;
            return d;
          },
          "The most recent asynchronous AIE error (device-wide), or None. A firmware query: only "
          "after a clean failure, never while a job may be hung.");
}

}  // namespace artlite::bindings
