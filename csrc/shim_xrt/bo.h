#ifndef SHIM_XRT_BO_H
#define SHIM_XRT_BO_H

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>

#include "shim_xdna/xrt_mem.h"

namespace xrt {
class bo;
class hw_context;
}

namespace shim_xdna {
struct device;
struct hw_ctx;

enum class direction {
  host2device,
  device2host,
};

struct properties {
  shim_xcl_bo_flags flags;
  uint64_t size;
  uint64_t paddr;
  uint64_t kmhdl;
};

// Tag of the user-memory constructor.
struct user_memory {};

// The process's host allocations of a large page or more so far. Windows with ARTLITE_LARGE_PAGES=1: on large pages
// (MEM_LARGE_PAGES, 2 MB) where the account holds "Lock pages in memory" (SeLockMemoryPrivilege, which no account
// holds by default) and Windows finds the free 2 MB frames, else 4 KB pages (bo.cpp).
struct large_pages_state {
  size_t page = 0;  // (the large page's size: 0 unless asked for on Windows)
  bool asked = false;  // (ARTLITE_LARGE_PAGES=1)
  bool privilege = false;  // (the process enabled SeLockMemoryPrivilege)
  uint64_t large_bytes = 0;  // (on large pages)
  uint64_t small_bytes = 0;  // (of allocations of a large page or more, on 4 KB pages)
  uint64_t refused = 0;  // (large-page allocations Windows refused: no free 2 MB frames)
};
large_pages_state large_pages();

// Host memory pinned as one XRT buffer of the device (xrt::ext::bo, of no memory group), made at its first use in a
// context (XRT creates a buffer only on a device object with a context): the commands of every context list it, at one
// address. (A buffer of the group kernel.group_id gives belongs to that context's xclbin slot: every context would pin
// the memory again, on Windows another allocation of its size in the NPU's share of memory.) A data buffer is a range
// of a region: the buffers allocated together have one of exactly their size (device::alloc_bos), a buffer allocated
// alone lies in a shared region or, when large, in a dedicated one (device::take).
struct region {
  explicit region(size_t size);
  ~region();
  region(const region&) = delete;
  region& operator=(const region&) = delete;

  xrt::bo& xrt_for(const hw_ctx& ctx);
  // The XRT buffer if a context made it already, else nullptr.
  xrt::bo* made();

  void* host;
  size_t size;
  size_t used = 0;  // (shared regions: the bytes handed out)
  std::mutex lock;  // (xrt: dispatches of several threads)
  std::unique_ptr<xrt::hw_context> hold;  // (the context the XRT buffer was made in: it must outlive it)
  std::unique_ptr<xrt::bo> xrt;
};

// A buffer the NPU reads and writes. A data buffer is a range of a region (above); an instruction buffer is a
// device-side XRT buffer that `sync` fills from its host copy, because XRT refuses to build one from user memory. It is
// made at the allocation where the process has a context (else at its first use), so that a buffer XRT has no room
// for fails there, after heap_reclaim freed what it could (device.h), with ENOSPC: Python's HeapFullError, which the
// overlays answer as on the amdxdna shim (``overlay.OverlayDevice.transaction``).
struct bo {
  enum class kind { data, instructions };

  bo(device& dev, size_t size, kind k);
  bo(device& dev, size_t size, user_memory);
  // A data buffer at `offset` of `r` (device::alloc_bos).
  bo(device& dev, size_t size, std::shared_ptr<region> r, size_t offset);
  ~bo();
  bo(const bo&) = delete;
  bo& operator=(const bo&) = delete;

  void* map() const { return m_host; }
  size_t size() const { return m_size; }
  // A data buffer: both directions write back and invalidate the range's cache lines (the NPU's DMA does not snoop
  // them; the process's own CLFLUSH, no driver call). An instruction buffer: host2device copies the range to its XRT
  // buffer, device2host back.
  void sync(direction dir, size_t size, size_t offset);
  void sync(direction dir);
  // host2device of 64-byte lines (their byte offsets): a data buffer's line by line, an instruction buffer's span (a
  // transaction's patched BD words: its DDR patches, ``ddr_patched``, stay as they were).
  void sync_lines(const int64_t* offsets, size_t count);
  properties get_properties() const;
  // The address the NPU's DMA uses for the first byte (XRT's, not the host's). It exists once the buffer has an XRT
  // handle, which needs a hardware context in the process: throws without one.
  uint64_t get_paddr();
  // The address in `ctx` (a data buffer's is the same in every context; an instruction buffer is made again in the
  // memory group of each context it runs in).
  uint64_t paddr_in(const hw_ctx& ctx);
  std::string_view type_to_name() const;

  // The XRT buffer for kernel argument `arg` of `ctx`'s kernel: exactly this buffer (a data buffer in a shared region:
  // a sub-buffer of it), created on first use.
  xrt::bo& xrt_for(const hw_ctx& ctx, unsigned arg);
  // An instruction buffer's bytes from `offset` on, for kernel argument `arg` of `ctx`'s kernel: a sub-buffer of
  // xrt_for's (a later part of a transaction in parts), kept until the XRT buffer is made again.
  xrt::bo& xrt_part(const hw_ctx& ctx, unsigned arg, size_t offset);
  // The XRT buffer of a data buffer's whole region (what a command lists so that the NPU reaches the buffer).
  xrt::bo& region_for(const hw_ctx& ctx);
  bool is_data() const { return m_kind == kind::data; }
  // Whether the transaction in this instruction buffer (its header's length) has a DDR patch: an address the firmware
  // takes from the command's k-th buffer. Walked once per upload.
  bool ddr_patched();

 private:
  void flush();  // (instruction buffers: the host copy's newer bytes to the XRT buffer)
  // (instruction buffers, m_lock held) Its XRT buffer in memory group `group`, made in `ctx`; where XRT cannot make it,
  // heap_reclaim while it frees something if `reclaim` (not inside a dispatch: what it frees may be in use there),
  // then ENOSPC.
  void place(const hw_ctx& ctx, uint32_t group, bool reclaim);

  device& m_device;
  void* m_host = nullptr;
  size_t m_size = 0;
  kind m_kind;
  std::shared_ptr<region> m_region;  // (data buffers)
  size_t m_offset = 0;  // (in the region)
  std::mutex m_lock;  // (the XRT buffers below)
  uint32_t m_group = ~0u;
  std::unique_ptr<xrt::hw_context> m_hold;  // (instruction buffers: as region::hold)
  std::unique_ptr<xrt::bo> m_xrt;  // (instruction buffers: theirs)
  std::unique_ptr<xrt::bo> m_sub;  // (data buffers in a shared region: their sub-buffer)
  std::map<size_t, std::unique_ptr<xrt::bo>> m_parts;  // (instruction buffers: xrt_part's sub-buffers by offset)
  size_t m_dirty_lo = ~size_t(0), m_dirty_hi = 0;  // (instruction buffers: the bytes where the host copy is newer)
  std::optional<bool> m_patched;  // (instruction buffers: ddr_patched since the last upload)
};

}  // namespace shim_xdna

#endif
