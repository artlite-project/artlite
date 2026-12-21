#pragma once

// What a backend implements of artlite::Kernel (kernel.cpp, compiled for each backend): kernel_xdna.cpp on the amdxdna
// driver's command packets, kernel_xrt.cpp on XRT's runs.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <span>
#include <vector>

#include "artlite/kernel.h"
#include "artlite/turn.h"

namespace artlite {

using Buffers = std::span<const std::reference_wrapper<shim_xdna::bo>>;

struct KernelBackend {
  std::chrono::steady_clock::time_point t_submit;  // the last submit's (once the NPU's turn was this process's)

  KernelBackend() = default;
  KernelBackend(const KernelBackend&) = delete;
  KernelBackend& operator=(const KernelBackend&) = delete;
  /// Waits for the pending commands.
  virtual ~KernelBackend() = default;

  /// Submit a transaction / a full ELF's control program: instr_bytes of `code` (at instr_offset), a range inside it.
  /// The NPU's turn (turn.h) is held from the submit until the command is retired.
  virtual void submit_cu(shim_xdna::bo& code, Buffers data_bufs, size_t instr_bytes, size_t instr_offset) = 0;
  virtual void submit_elf(shim_xdna::bo& code, Buffers data_bufs, size_t instr_bytes) = 0;
  /// Wait until at most `keep` commands are pending (the last submitted ones), retiring the others; throws the first
  /// failure.
  virtual void wait_all(size_t keep) = 0;
  /// Whether every pending command but the last `keep` has finished.
  virtual bool done(size_t keep) const = 0;
  virtual void watch(std::vector<uint32_t> words) = 0;

  static std::unique_ptr<KernelBackend> open(shim_xdna::device& dev, shim_xdna::hw_ctx& ctx);

 protected:
  /// done() over a backend's pending commands, in submit order.
  template <typename Pending, typename Finished>
  static bool all_but(const Pending& pending, size_t keep, Finished finished) {
    return std::all_of(pending.begin(), pending.end() - static_cast<ptrdiff_t>(std::min(keep, pending.size())),
                       finished);
  }

  /// Gives back the turn's holds of the commands retired so far, also when a failure is thrown.
  struct Retired {
    size_t n = 0;
    ~Retired() { turn::leave(n); }
  };
};

}  // namespace artlite
