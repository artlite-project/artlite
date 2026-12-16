#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace artlite {

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct ExecutableError : Error {
  using Error::Error;
};

/// The firmware's report on a command that timed out (ERT_CMD_STATE_TIMEOUT).
struct CommandHealth {
  /// Index of the last control-code operation the firmware ran: for a host-built
  /// transaction, the operation index of artlite.txn.decode(words).
  uint32_t txn_op_idx;
  uint32_t ctx_pc;
  uint32_t fatal_error_type;
  uint32_t fatal_error_exception_type;
  uint32_t fatal_error_exception_pc;
  uint32_t fatal_error_app_module;
};

struct DispatchError : Error {
  using Error::Error;
  DispatchError(const std::string& what, uint32_t state, std::optional<CommandHealth> health)
      : Error(what), state(state), health(health) {}

  /// ert_cmd_state of the failed command (TIMEOUT 8 = in flight when the driver detected a
  /// stall, ABORT 6 = cancelled by a stall recovery, ERROR 5), or its pending state when a
  /// wait timed out; 0 when no command state applies.
  uint32_t state = 0;
  std::optional<CommandHealth> health;
  /// A hung command's array state (artlite.coredump decodes both): the driver's dump of the context's tiles at its
  /// hang detection (hw_ctx::coredump; its auto coredump on), else the registers the wait read once the command ran
  /// past hang_probe() (column, row, address, value: 4 words each); dump_note says which, or why there is none.
  std::shared_ptr<const std::vector<uint8_t>> dump;
  std::shared_ptr<const std::vector<uint32_t>> registers;
  std::string dump_note;
};

/// What a wait reads of a command still running after `ms` (0: nothing): per tile kind (shim, memory tile, core
/// tile) the register addresses to read in every tile of the context's columns (ARTLITE_HANG_DUMP; the list is
/// artlite.npu_regs.hang_registers). Register reads leave a running command alone; a coredump would stop it.
struct HangProbe {
  uint32_t ms = 0;
  std::vector<uint32_t> shim, memtile, core;
};
void set_hang_probe(HangProbe probe);
const HangProbe& hang_probe();

}  // namespace artlite
