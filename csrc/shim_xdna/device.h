// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026, Advanced Micro Devices, Inc. All rights reserved.
// Modified for Artlite: see LICENSE in this directory.

#ifndef PCIE_DEVICE_LINUX_XDNA_H
#define PCIE_DEVICE_LINUX_XDNA_H

#include <stddef.h>
#include <sys/types.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "amdxdna_accel.h"
#include "bo.h"
#include "hwctx.h"
#include "xrt_mem.h"

namespace shim_xdna {
struct bo;

// An open DRM file of the device. The driver resolves a command's BO handles in the file it is
// submitted to, so a process opens one per device (open()): every device of an index shares it.
struct pdev {
  int m_dev_fd = -1;
  // The device heap (DEV BOs are ranges of it): heap BOs of 64 MB mapped one after the other into
  // a reservation of the driver's maximum, as the driver wants the heap contiguous in the NPU's and
  // the CPU's addresses. It grows when a DEV BO does not fit, unless the driver refuses a second
  // heap BO (Linux before 7.2: one 64 MB heap per process; m_heap_fixed).
  void* m_heap_range = nullptr;  // the reservation, m_heap_range_size bytes
  size_t m_heap_range_size = 0;
  char* m_heap_cpu = nullptr;  // the heap's CPU address (64 MB aligned in the reservation)
  uint64_t m_heap_xdna_addr = AMDXDNA_INVALID_ADDR;  // and its device address
  mutable std::vector<std::unique_ptr<bo>> m_heap_bos;  // (m_heap_lock)
  // The heap the process uses as the driver spends it: each DEV BO rounded up to 32 KB, 128 KB per
  // hardware context (its 4 command buffers); and whether the driver refused a heap BO.
  mutable size_t m_heap_used = 0;  // (m_heap_lock)
  // The DEV BOs' ranges in it (device address -> bytes, as m_heap_used counts them): the holes
  // between them, but for the contexts' command buffers, are the driver's (m_heap_lock).
  mutable std::map<uint64_t, size_t> m_dev_bos;
  mutable bool m_heap_fixed = false;  // (m_heap_lock)
  mutable std::mutex m_heap_lock;

  explicit pdev(uint32_t device_index = 0);
  ~pdev();
  pdev(const pdev&) = delete;
  pdev& operator=(const pdev&) = delete;

  // The process's pdev of a device: opened by its first user, closed with its last.
  static std::shared_ptr<pdev> open(uint32_t device_index);

  // Throws std::system_error with the ioctl's errno.
  void ioctl(unsigned long cmd, void* arg) const;
  // ", as ulimit -l is N KB ..." when the locked-memory limit is finite, else "": the driver pins a
  // user BO's pages within it (the driver's own BOs are not charged to it).
  static std::string memlock_hint();
  // For destructors: returns 0 or the errno.
  int try_ioctl(unsigned long cmd, void* arg) const noexcept;
  void* mmap(void* addr, size_t len, int prot, int flags, off_t offset) const;
  // CREATE_BO of a DEV BO (allocate) and its GET_BO_INFO; a full heap throws ENOSPC.
  amdxdna_drm_get_bo_info create_dev_bo(amdxdna_drm_create_bo& cbo) const;
  // CREATE_HWCTX: the driver takes the context's command buffers from the heap, so as a DEV BO's
  // create_dev_bo; a full heap throws ENOSPC.
  void create_hwctx(amdxdna_drm_create_hwctx& arg) const;
  // The heap's accounting: the DEV BO at device address xdna_addr released; a hardware context destroyed.
  void dev_bo_released(uint64_t xdna_addr) const;
  void context_released() const;
  // Bytes of the heap BOs the process does not use yet (m_heap_used).
  size_t heap_free() const;
  // The driver refused a heap BO: the heap cannot grow.
  bool heap_fixed() const;
  // Adds a heap BO; false where the driver cannot grow the heap (then heap_fixed) or at its maximum.
  bool grow_heap() const;
  // Called, without the heap's lock, when a DEV BO (or a context's command buffers) does not fit a heap that cannot
  // grow: frees a DEV BO the process can spare (true: the function is called again while it does not fit; false:
  // nothing left to free). One for the process (set_heap_reclaim).
  inline static std::function<bool()> heap_reclaim;
  // The CPU address of a DEV BO at device address xdna_addr.
  void* dev_bo_address(uint64_t xdna_addr) const;

 private:
  void add_heap_bo() const;
  // add_heap_bo (m_heap_lock held); false where the driver refuses one (m_heap_fixed set), had refused one, or at the
  // maximum.
  bool try_add_heap_bo() const;
  // heap_reclaim, the lock that guard holds released meanwhile; false: nothing freed.
  bool reclaim(std::unique_lock<std::mutex>& guard) const;
  // Whether a range of `run` bytes of the heap holds no DEV BO (m_dev_bos).
  bool hole_for(size_t run) const;
  // Room for `bytes` more by the count (m_heap_used), `run` of them in one range (hole_for; guard holds m_heap_lock):
  // heap BOs added while the heap can grow, else what heap_reclaim frees; false: no room to be had.
  bool fit(size_t bytes, size_t run, std::unique_lock<std::mutex>& guard) const;
  // After the driver refused what fits by the count (err: EAGAIN or ENOSPC): a heap BO added, or what heap_reclaim
  // freed; false: no room to be had.
  bool make_room(int err, std::unique_lock<std::mutex>& guard) const;
  // The ioctl `cmd` of `arg`, which takes `bytes` of the heap in ranges of `run` (what: its name for the error;
  // guard holds m_heap_lock), asked of the driver only once they fit (fit). Every driver logs a DEV BO it cannot
  // place as an error ("Failed to alloc dev bo memory, ret -28"; a context's command buffers: "Init hwctx failed",
  // even where they only need a heap BO more) and AMD's own runtime treats it as one, so a full heap is the process's
  // to see: the driver places a DEV BO at the start of the smallest hole that holds it, and refuses one only where a
  // context's command buffers lie in the hole m_dev_bos shows, or a finished job still holds a closed BO (Linux's
  // driver frees its range at the job's cleanup); make_room then retries. Throws ENOSPC without room.
  void allocate(std::unique_lock<std::mutex>& guard, unsigned long cmd, void* arg, size_t bytes, size_t run,
                const char* what) const;
};

inline void set_heap_reclaim(std::function<bool()> f) { pdev::heap_reclaim = std::move(f); }

// NPU clocks in MHz (the driver's PMF reading, else the nominal value of the DPM level).
struct clocks {
  uint32_t mp_npu_mhz;
  uint32_t h_mhz;
};

struct device {
  std::shared_ptr<pdev> m_pdev;
  uint32_t n_rows;
  uint32_t n_cols;

  explicit device(uint32_t device_index = 0);
  ~device();

  const pdev& get_pdev() const;

  std::unique_ptr<bo> alloc_bo(size_t size, uint32_t flags);
  // A host-only BO in this process's memory (bo's user_memory constructor): for large buffers.
  std::unique_ptr<bo> alloc_user_bo(size_t size);
  // Data buffers of `sizes` allocated together (the XRT shim gives them one XRT buffer): here each buffer gets a
  // separate BO, a user BO from user_from bytes on.
  std::vector<std::unique_ptr<bo>> alloc_bos(std::span<const size_t> sizes, size_t user_from) {
    std::vector<std::unique_ptr<bo>> out;
    for (size_t n : sizes) out.push_back(n >= user_from ? alloc_user_bo(n) : alloc_bo(n, XCL_BO_FLAGS_HOST_ONLY));
    return out;
  }

  std::unique_ptr<hw_ctx> create_hw_context(std::span<const uint8_t> pdi,
                                            std::string_view cu_name);

  clocks query_clocks() const;
  // The NPU's power mode (enum amdxdna_power_mode_type).
  int power_mode() const;
  // Whether the driver keeps a coredump of a context its hang detection stops (DRM_AMDXDNA_GET_AUTO_COREDUMP; set by
  // root: scripts/npu-coredump); false from a driver without it.
  bool auto_coredump() const;
  // The DRM driver's name and version ("amdxdna_accel_driver 0.6.0": Linux 7.0's).
  std::string driver_version() const;
  // GET_INFO for `param` (DRM_AMDXDNA_QUERY_*: sensors, telemetry, ...) in `buf`, which may carry the query's input
  // (telemetry: its type); returns the driver's buffer_size.
  size_t get_info(uint32_t param, std::span<uint8_t> buf) const;
  // Device busy time of this DRM client (all the process's contexts on the device), from fdinfo:
  // mailbox send to response, summed over the commands; 0 from a driver without the fdinfo line
  // (Linux's own driver). Reads a /proc file: keep it out of timed regions.
  uint64_t busy_ns() const;
  // The process's device heap (pdev): bytes not in use yet, whether it cannot grow, add a heap BO.
  size_t heap_free() const { return m_pdev->heap_free(); }
  bool heap_fixed() const { return m_pdev->heap_fixed(); }
  bool grow_heap() const { return m_pdev->grow_heap(); }
  // The most recent asynchronous AIE error the firmware reported (device-wide), if any. Uses
  // the management mailbox: only after a clean failure, never while a job may be hung.
  std::optional<amdxdna_async_error> last_async_error() const;
};

}  // namespace shim_xdna

#endif
