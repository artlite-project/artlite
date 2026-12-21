#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace shim_xdna {
struct bo;
struct device;
struct hw_ctx;
}  // namespace shim_xdna

namespace artlite {

struct KernelBackend;  // (kernel_backend.h)

/// Submits commands to a hardware context: on the amdxdna shim (kernel_xdna.cpp) the firmware's command packets in
/// pooled exec-buffer BOs, so a dispatch costs one submit ioctl plus the wait; on XRT (kernel_xrt.cpp) runs of the
/// context's kernel. Any number of asynchronous dispatches may be pending (the driver runs at most 4 per context; a
/// 5th submit blocks until one completes). Failures throw DispatchError with the command state (and the firmware's
/// report on a TIMEOUT). The caller keeps the buffers of a pending dispatch alive until it is waited for (the driver
/// does not); the destructor waits for pending dispatches.
class Kernel {
 public:
  Kernel(shim_xdna::device& dev, shim_xdna::hw_ctx& ctx);
  ~Kernel();

  Kernel(const Kernel&) = delete;
  Kernel& operator=(const Kernel&) = delete;
  Kernel(Kernel&&) noexcept;
  Kernel& operator=(Kernel&&) noexcept;

  // Run a transaction and wait for it: ctrl_code holds the NPU's instructions, data_bufs are the input and output
  // buffers bound as the kernel's arguments.
  // spin_after_us >= 0: the calling thread sleeps that long after the submit (or until the command finishes, if
  // earlier), then polls the command's state on CPU spin_cpu (the one that takes the NPU's completion interrupts) until
  // it finishes (at most kMaxSpinMs, then the blocking wait): that CPU is awake when the interrupt comes (spin.h).
  // spin_after_us < 0, or spin_cpu outside the thread's affinity: a plain dispatch.
  // instr_bytes: the transaction's length from the BO's start (0: the whole BO; a BO that holds transactions of
  // several lengths in turn).
  void dispatch(shim_xdna::bo& ctrl_code,
                std::span<const std::reference_wrapper<shim_xdna::bo>> data_bufs,
                int64_t spin_after_us, int spin_cpu, size_t instr_bytes);

  // Dispatch a full ELF's control program: one command with ERT_START_NPU_PREEMPT_ELF (on XRT: a transaction, its
  // DDR patches removed: txn.without_ddr_patches).
  // instr_bo: patched instruction buffer (ctrltext with addresses resolved)
  // data_bufs: the BOs the ELF uses (passed to drivers that pin them)
  // instr_bytes: the control code's length from the BO's start (0: the whole BO)
  void dispatch_elf(shim_xdna::bo& instr_bo,
                    std::span<const std::reference_wrapper<shim_xdna::bo>> data_bufs,
                    size_t instr_bytes);

  // Asynchronous dispatch_elf: submit the command and return immediately (its submit time is the one dispatch_wait's
  // spin counts from).
  void dispatch_elf_async(shim_xdna::bo& instr_bo,
                          std::span<const std::reference_wrapper<shim_xdna::bo>> data_bufs,
                          size_t instr_bytes);

  // Asynchronous dispatch of a transaction: submit the command and return immediately (its submit time is the one
  // dispatch_wait's spin counts from); instr_bytes as dispatch's.
  void dispatch_async(shim_xdna::bo& ctrl_code, std::span<const std::reference_wrapper<shim_xdna::bo>> data_bufs,
                      size_t instr_bytes, size_t instr_offset);

  // Wait until at most `keep` dispatches are pending (the last ones submitted: they run on after the wait, in order);
  // throws DispatchError if one that ended failed (the first failure). spin_after_us >= 0: first sleep until that long
  // after the last asynchronous dispatch's submit, then poll on CPU spin_cpu (as dispatch does).
  void dispatch_wait(int64_t spin_after_us, int spin_cpu, size_t keep);

  // Whether every pending dispatch has finished (no syscall: reads the command states).
  bool dispatch_poll() const;

  // Words of the design's own (column, row, address: 3 values each) that a wait reads with hang_probe()'s registers
  // (a core's data: which code page it runs); on XRT nothing.
  void watch(std::vector<uint32_t> words);

 private:
  std::unique_ptr<KernelBackend> backend_;
};

}  // namespace artlite
