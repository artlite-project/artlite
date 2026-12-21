#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace artlite {

struct KernelEntry {
  std::vector<uint8_t> pdi;
  // Each element is one runlist entry (instruction stream)
  std::vector<std::vector<uint32_t>> asm_instr_runlist;
};

class Executable {
 public:
  // Load from separate PDI and insts files
  static Executable from_files(std::string_view pdi_path, std::string_view insts_path);

  const KernelEntry& entry() const { return entry_; }

 private:
  Executable() = default;
  KernelEntry entry_;
};

}  // namespace artlite
