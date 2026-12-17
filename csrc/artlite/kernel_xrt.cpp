// Kernel on XRT: transactions (and full ELFs' control programs, which are transactions) run as XRT runs of the
// context's kernel (shim_xrt/xclbin.h).
#include <algorithm>
#include <chrono>
#include <deque>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include "artlite/error.h"
#include "artlite/kernel.h"
#include "artlite/shim.h"
#include "artlite/spin.h"
#include "artlite/turn.h"
#include "shim_xrt/abi.h"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"

namespace artlite {

using shim_xdna::bo;
using shim_xdna::device;
using shim_xdna::hw_ctx;

namespace {

using namespace shim_xdna::xrt_abi;  // (the kernel's arguments)

constexpr uint64_t kFirmwareOpcode = 3;

uint32_t state_of(const xrt::run& r) { return static_cast<uint32_t>(r.state()); }

}  // namespace

struct Kernel::Impl {
  hw_ctx& ctx;
  // (runs and their buffer count: a run is reused only for as many buffers, so that it holds no earlier one)
  std::vector<std::pair<xrt::run, size_t>> idle;
  std::deque<std::pair<xrt::run, size_t>> pending;  // submitted, in order
  std::chrono::steady_clock::time_point t_submit;
  uint64_t regions_gone = device::regions_gone();  // (when `idle`'s runs last ran: they hold those commands' buffers)

  Impl(hw_ctx& c, std::string_view name) : ctx(c) {
    if (!name.empty() && name != c.m_kernel_name)
      throw Error(std::format("the context has no kernel '{}' (its kernel: '{}')", name, c.m_kernel_name));
  }

  ~Impl() {
    for (auto& [r, n] : pending) {
      try {
        r.wait();
      } catch (...) {
      }
    }
    turn::leave(pending.size());
  }

  // The NPU reaches only the XRT buffers its command lists, at most kMaxBuffers, even where the transaction holds the
  // addresses. A transaction with DDR patches (aiecc's insts.bin: a patch takes the k-th argument's address) lists its
  // data buffers themselves, in order, up to kMaxBuffers; any other (`resolved`: every address in the control code,
  // or a host-built one without patches) lists their regions, each once, and then the process's other regions while
  // the command has room, the largest first: on Windows a buffer that only one of a model's contexts lists costs at
  // every turn of the contexts (its decode steps and its drafter's: Qwen3.8 27B with its DFlash2 drafter and a KV cache
  // of 4.6 GB, 131072 positions, on Krackan Point: steps of ~365 ms, 264 once each context listed the other's large
  // buffers; a drafter's context of 5 buffers listed only its own).
  // instr_bytes: the transaction's length (0: the whole BO).
  void submit_cu(bo& ctrl_code, std::span<const std::reference_wrapper<bo>> data_bufs, size_t instr_bytes = 0,
                 bool resolved = false, size_t instr_offset = 0) {
    if (instr_offset % sizeof(uint32_t) || instr_offset > ctrl_code.size() ||
        instr_bytes > ctrl_code.size() - instr_offset)
      throw DispatchError(std::format("{} bytes of control code at {} in a BO of {}", instr_bytes, instr_offset,
                                      ctrl_code.size()));
    const bool patched = !resolved && ctrl_code.ddr_patched();
    const bool regions = !patched || data_bufs.size() > kMaxBuffers;
    if (regions && patched)
      throw DispatchError(std::format("a transaction with DDR patches (aiecc's) takes at most {} buffers on XRT, not {}",
                                      kMaxBuffers, data_bufs.size()));
    try {
      std::vector<xrt::bo*> args;
      for (size_t i = 0; i < data_bufs.size(); i++) {
        bo& b = data_bufs[i].get();
        const unsigned arg = kArgFirstBuffer + static_cast<unsigned>(std::min(i, kMaxBuffers - 1));
        if (!regions) {
          args.push_back(&b.xrt_for(ctx, arg));
        } else if (b.is_data()) {
          xrt::bo* x = &b.region_for(ctx);
          if (std::find(args.begin(), args.end(), x) == args.end()) args.push_back(x);
        }
      }
      if (args.size() > kMaxBuffers)
        throw DispatchError(std::format("the transaction's buffers lie in {} XRT buffers: a command takes {}",
                                        args.size(), kMaxBuffers));
      std::vector<std::shared_ptr<shim_xdna::region>> others;  // (alive until the run holds their XRT buffers)
      if (regions && args.size() < kMaxBuffers) others = device::regions();
      for (const auto& r : others) {
        xrt::bo* x = r->made();
        if (args.size() < kMaxBuffers && x && std::find(args.begin(), args.end(), x) == args.end()) args.push_back(x);
      }
      if (const uint64_t gone = device::regions_gone(); gone != regions_gone) {
        idle.clear();  // (a freed region stays pinned while a run holds its XRT buffer)
        regions_gone = gone;
      }
      xrt::run run;
      const auto same = std::find_if(idle.begin(), idle.end(), [&](const auto& p) { return p.second == args.size(); });
      if (same == idle.end()) {
        run = xrt::run(*ctx.m_kernel);
      } else {
        run = std::move(same->first);
        idle.erase(same);
      }
      run.set_arg(kArgOpcode, kFirmwareOpcode);
      run.set_arg(kArgInstr, instr_offset ? ctrl_code.xrt_part(ctx, kArgInstr, instr_offset)
                                          : ctrl_code.xrt_for(ctx, kArgInstr));
      run.set_arg(kArgWords, static_cast<uint32_t>((instr_bytes ? instr_bytes : ctrl_code.size() - instr_offset) /
                                                   sizeof(uint32_t)));
      for (size_t i = 0; i < args.size(); i++) run.set_arg(kArgFirstBuffer + static_cast<unsigned>(i), *args[i]);
      turn::enter();  // (turn.h: held until the run is retired)
      t_submit = std::chrono::steady_clock::now();
      try {
        run.start();
      } catch (...) {
        turn::leave();
        throw;
      }
      pending.emplace_back(std::move(run), args.size());
    } catch (const DispatchError&) {
      throw;
    } catch (const std::exception& e) {
      throw DispatchError(std::format("submitting an NPU transaction failed: {}", e.what()));
    }
  }

  // A full ELF's control program: a transaction with every address resolved (BDs, PDI loads, scratchpad). Its
  // instruction buffers (PDIs, scratchpad) are the context's.
  void submit_elf(bo& instr, std::span<const std::reference_wrapper<bo>> bufs, size_t instr_bytes) {
    submit_cu(instr, bufs, instr_bytes, true);
  }

  // XRT's account of a failed run (on a timeout: the firmware's report), as its exception says it.
  static std::string account(xrt::run& r) {
    try {
      r.wait2();
    } catch (const std::exception& e) {
      return e.what();
    }
    return {};
  }

  DispatchError failure(xrt::run& r, uint32_t state) const {
    std::string msg = std::format("NPU transaction execution failed: {} (state {})",
                                  shim_xdna::ert_cmd_state_name(state), state);
    if (const std::string why = account(r); !why.empty()) msg += "; " + why;
    return DispatchError(msg, state, std::nullopt);
  }

  // Retire the first n runs (all: n = pending's size), finished after a completed wait; throws the first failure.
  void reap(size_t n) {
    std::optional<DispatchError> first;
    size_t retired = 0;
    struct Leave {
      size_t& n;
      ~Leave() { turn::leave(n); }
    } leave{retired};
    for (; n && !pending.empty(); n--, retired++) {
      xrt::run& r = pending.front().first;
      uint32_t state = state_of(r);
      if (state != shim_xdna::ERT_CMD_STATE_COMPLETED && !first) first = failure(r, state);
      idle.push_back(std::move(pending.front()));
      pending.pop_front();
    }
    if (first) throw *first;
  }

  // Wait until at most `keep` runs are pending (the last submitted ones), retiring the others: one deadline for all
  // the runs (timeout_ms 0: none). XRT's wait returns TIMEOUT for an expired wait and may return late (the Windows
  // timer's 15.6 ms), so each run's own state decides.
  void wait_all(uint32_t timeout_ms, size_t keep = 0) {
    if (pending.size() <= keep) return;
    const size_t count = pending.size() - keep;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (size_t i = 0; i < count; i++) {
      xrt::run& r = pending[i].first;
      uint32_t state = state_of(r);
      const auto left =
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
      try {
        if (!shim_xdna::ert_cmd_state_is_terminal(state) && (timeout_ms == 0 || left.count() > 0))
          r.wait(timeout_ms == 0 ? std::chrono::milliseconds(0) : left);  // (XRT: 0 ms blocks)
      } catch (const std::exception& e) {
        state = state_of(r);
        if (shim_xdna::ert_cmd_state_is_terminal(state)) continue;  // (reap reports it)
        throw DispatchError(std::format("waiting for an NPU transaction failed: {}", e.what()), state, std::nullopt);
      }
      state = state_of(r);
      if (!shim_xdna::ert_cmd_state_is_terminal(state))
        throw DispatchError(std::format("NPU command did not finish within {} ms (state {}); it keeps running and "
                                        "cannot be cancelled",
                                        timeout_ms, shim_xdna::ert_cmd_state_name(state)),
                            state, std::nullopt);
    }
    reap(count);
  }

  // Whether every pending run but the last `keep` has finished.
  bool done(size_t keep = 0) const {
    return std::all_of(pending.begin(), pending.end() - static_cast<ptrdiff_t>(std::min(keep, pending.size())),
                       [](const auto& p) { return shim_xdna::ert_cmd_state_is_terminal(state_of(p.first)); });
  }
};

Kernel::Kernel(device&, hw_ctx& ctx) : impl_(std::make_unique<Impl>(ctx, std::string_view{})) {}

Kernel::Kernel(device&, hw_ctx& ctx, std::string_view kernel_name) : impl_(std::make_unique<Impl>(ctx, kernel_name)) {}

Kernel::~Kernel() = default;
Kernel::Kernel(Kernel&&) noexcept = default;
Kernel& Kernel::operator=(Kernel&&) noexcept = default;

void Kernel::dispatch(bo& ctrl_code, std::initializer_list<std::reference_wrapper<bo>> data_bufs,
                      uint32_t timeout_ms) {
  dispatch(ctrl_code, std::span<const std::reference_wrapper<bo>>(data_bufs.begin(), data_bufs.size()), timeout_ms);
}

void Kernel::dispatch(bo& ctrl_code, std::span<const std::reference_wrapper<bo>> data_bufs, uint32_t timeout_ms) {
  impl_->submit_cu(ctrl_code, data_bufs);
  impl_->wait_all(timeout_ms);
}

void Kernel::dispatch(bo& ctrl_code, std::span<const std::reference_wrapper<bo>> data_bufs, uint32_t timeout_ms,
                      int64_t spin_after_us, int spin_cpu, size_t instr_bytes) {
  impl_->submit_cu(ctrl_code, data_bufs, instr_bytes);
  if (spin_after_us >= 0) spin_on_cpu(impl_->t_submit, spin_after_us, spin_cpu, [this] { return impl_->done(); });
  impl_->wait_all(timeout_ms);
}

void Kernel::dispatch_elf(bo& instr_bo, std::span<const std::reference_wrapper<bo>> data_bufs, uint32_t timeout_ms,
                          size_t instr_bytes) {
  impl_->submit_elf(instr_bo, data_bufs, instr_bytes);
  impl_->wait_all(timeout_ms);
}

void Kernel::dispatch_elf_async(bo& instr_bo, std::span<const std::reference_wrapper<bo>> data_bufs,
                                size_t instr_bytes) {
  impl_->submit_elf(instr_bo, data_bufs, instr_bytes);
}

void Kernel::dispatch_async(bo& ctrl_code, std::span<const std::reference_wrapper<bo>> data_bufs,
                            size_t instr_bytes, size_t instr_offset) {
  impl_->submit_cu(ctrl_code, data_bufs, instr_bytes, false, instr_offset);
}

void Kernel::dispatch_wait(uint32_t timeout_ms) { impl_->wait_all(timeout_ms); }

void Kernel::dispatch_wait(uint32_t timeout_ms, int64_t spin_after_us, int spin_cpu, size_t keep) {
  if (spin_after_us >= 0)
    spin_on_cpu(impl_->t_submit, spin_after_us, spin_cpu, [this, keep] { return impl_->done(keep); });
  impl_->wait_all(timeout_ms, keep);
}

bool Kernel::dispatch_poll() const { return impl_->done(); }

void Kernel::watch(std::vector<uint32_t>) {}

// (XRT reads no tiles: a hang's DispatchError carries no array state)
namespace {
HangProbe g_hang_probe;
}

void set_hang_probe(HangProbe probe) { g_hang_probe = std::move(probe); }

const HangProbe& hang_probe() { return g_hang_probe; }

}  // namespace artlite
