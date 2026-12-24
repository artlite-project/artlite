#ifndef SHIM_XRT_DEVICE_H
#define SHIM_XRT_DEVICE_H

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "shim_xrt/bo.h"
#include "shim_xrt/hwctx.h"

namespace xrt {
class device;
}

namespace shim_xdna {

// f() frees an instruction buffer the process can have again and returns whether it did, where XRT cannot make one
// (bo.cpp: on Linux XRT places them in the driver's device heap, which a driver before 7.2 cannot grow past 64 MB).
// One for the process, as the amdxdna shim's.
inline std::function<bool()> heap_reclaim;
inline void set_heap_reclaim(std::function<bool()> f) { heap_reclaim = std::move(f); }

// NPU clocks in MHz (XRT does not report them: 0).
struct clocks {
  uint32_t mp_npu_mhz;
  uint32_t h_mhz;
};

struct device {
  explicit device(uint32_t device_index = 0);
  ~device();
  device(const device&) = delete;
  device& operator=(const device&) = delete;

  // flags: XCL_BO_FLAGS_CACHEABLE makes an instruction buffer, any other a data buffer.
  std::unique_ptr<bo> alloc_bo(size_t size, uint32_t flags);
  // A data buffer (every one is this process's memory here), small_pages: on 4 KB pages (take).
  std::unique_ptr<bo> alloc_user_bo(size_t size, bool small_pages);
  // Data buffers of `sizes` allocated together: ranges (of whole 4 KB pages) of one region of exactly their size, so
  // one XRT buffer that a command lists once, whatever their number and sizes. (user_from, small_pages: the amdxdna
  // shim's.)
  std::vector<std::unique_ptr<bo>> alloc_bos(std::span<const size_t> sizes, size_t user_from,
                                             std::span<const size_t> small_pages);

  // A context configured by a PDI (opened from an xclbin of it: pdi_xclbin).
  std::unique_ptr<hw_ctx> create_hw_context(std::span<const uint8_t> pdi);

  clocks query_clocks() const;
  int power_mode() const { return -1; }  // (xrt-smi reports it)
  bool auto_coredump() const { return false; }
  std::string driver_version() const { return {}; }
  size_t get_info(uint32_t, std::span<uint8_t>) const {
    throw std::system_error(EOPNOTSUPP, std::generic_category(), "GET_INFO is not available through XRT");
  }
  uint64_t busy_ns() const;
  // No device heap of the process's own: XRT places instruction buffers (where it cannot: heap_reclaim, then ENOSPC).
  size_t heap_free() const { return SIZE_MAX; }
  bool heap_fixed() const { return false; }
  bool grow_heap() const { return true; }

  xrt::device& xrt_device() const { return *m_dev; }

  // The process's live hardware contexts, of any device object (hw_ctx adds and removes itself): a buffer is made in
  // one, of `preferred` if it has one.
  static void add_context(const hw_ctx* ctx);
  static void remove_context(const hw_ctx* ctx);
  static const hw_ctx* any_context(const device* preferred = nullptr);
  // The context made last, of `preferred` if it has one (an instruction buffer's at its allocation: the context of
  // the owner building its programs, bo.cpp).
  static const hw_ctx* newest_context(const device* preferred);

  // `bytes` (whole 4 KB pages) for a data buffer allocated alone: in the process's current shared region (`offset`), a
  // new one when it is full, or from kSharedMax on a dedicated region (small_pages: on 4 KB pages). (A command lists at
  // most xrt_abi::kMaxBuffers XRT buffers (abi.h): a program's many buffers reach the NPU through a few regions. A
  // shared region is pinned whole, used or not: what knows its buffers' sizes beforehand allocates them together,
  // alloc_bos.)
  static std::shared_ptr<region> take(size_t bytes, size_t& offset, bool small_pages);

  // The process's regions that have an XRT buffer, the largest first (kernel_xrt.cpp: a command lists as many as it has
  // room for besides the regions of its own buffers).
  static std::vector<std::shared_ptr<region>> regions();
  // Counts the regions freed (a region's destructor calls region_gone): a kernel drops the runs it keeps for reuse
  // when it changed, as they hold the XRT buffers of the last command they ran.
  static void region_gone();
  static uint64_t regions_gone();

 private:
  static constexpr size_t kSharedMax = 256ull << 20;
  static constexpr size_t kSharedBytes = 1ull << 30;

  std::shared_ptr<xrt::device> m_dev;  // (the device objects of one index share it)
};

}  // namespace shim_xdna

#endif
