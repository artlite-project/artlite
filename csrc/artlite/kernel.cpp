#include "artlite/kernel.h"

#include <format>
#include <utility>

#include "artlite/error.h"
#include "artlite/kernel_backend.h"
#include "artlite/shim.h"
#include "artlite/spin.h"

namespace artlite {

using shim_xdna::bo;

namespace {

HangProbe g_hang_probe;  // (set once at import, before any dispatch)

/// The length of the control code at `offset` of a BO: `bytes`, 0 the rest of the BO.
size_t code_bytes(bo& code, size_t bytes, size_t offset = 0) {
  if (offset % sizeof(uint32_t) || offset > code.size() || bytes > code.size() - offset)
    throw DispatchError(std::format("{} bytes of control code at {} in a BO of {}", bytes, offset, code.size()));
  return bytes ? bytes : code.size() - offset;
}

}  // namespace

Kernel::Kernel(shim_xdna::device& dev, shim_xdna::hw_ctx& ctx) : backend_(KernelBackend::open(dev, ctx)) {}

Kernel::~Kernel() = default;
Kernel::Kernel(Kernel&&) noexcept = default;
Kernel& Kernel::operator=(Kernel&&) noexcept = default;

void Kernel::dispatch(bo& ctrl_code, Buffers data_bufs, int64_t spin_after_us, int spin_cpu, size_t instr_bytes) {
  dispatch_async(ctrl_code, data_bufs, instr_bytes, 0);
  dispatch_wait(spin_after_us, spin_cpu, 0);
}

void Kernel::dispatch_elf(bo& instr_bo, Buffers data_bufs, size_t instr_bytes) {
  dispatch_elf_async(instr_bo, data_bufs, instr_bytes);
  backend_->wait_all(0);
}

void Kernel::dispatch_elf_async(bo& instr_bo, Buffers data_bufs, size_t instr_bytes) {
  backend_->submit_elf(instr_bo, data_bufs, code_bytes(instr_bo, instr_bytes));
}

void Kernel::dispatch_async(bo& ctrl_code, Buffers data_bufs, size_t instr_bytes, size_t instr_offset) {
  backend_->submit_cu(ctrl_code, data_bufs, code_bytes(ctrl_code, instr_bytes, instr_offset), instr_offset);
}

void Kernel::dispatch_wait(int64_t spin_after_us, int spin_cpu, size_t keep) {
  if (spin_after_us >= 0)
    spin_on_cpu(backend_->t_submit, spin_after_us, spin_cpu, [this, keep] { return backend_->done(keep); });
  backend_->wait_all(keep);
}

bool Kernel::dispatch_poll() const { return backend_->done(0); }

void Kernel::watch(std::vector<uint32_t> words) { backend_->watch(std::move(words)); }

void set_hang_probe(HangProbe probe) { g_hang_probe = std::move(probe); }

const HangProbe& hang_probe() { return g_hang_probe; }

}  // namespace artlite
