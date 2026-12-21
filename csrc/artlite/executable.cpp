#include "artlite/executable.h"

#include <format>
#include <fstream>
#include <utility>

#include "artlite/error.h"
#include "artlite/platform.h"

namespace artlite {

static std::vector<uint8_t> read_binary(std::string_view path) {
  std::ifstream f(platform::fs_path(path), std::ios::binary | std::ios::ate);
  if (!f) throw ExecutableError(std::format("Failed to open file: {}", path));
  auto sz = f.tellg();
  f.seekg(0);
  std::vector<uint8_t> data(static_cast<size_t>(sz));
  f.read(reinterpret_cast<char*>(data.data()), sz);
  return data;
}

Executable Executable::from_files(std::string_view pdi_path, std::string_view insts_path) {
  auto pdi_data = read_binary(pdi_path);
  auto insts_data = read_binary(insts_path);

  if (insts_data.size() % sizeof(uint32_t) != 0)
    throw ExecutableError("Instruction file size must be a multiple of 4");

  size_t n_insts = insts_data.size() / sizeof(uint32_t);
  auto* insts_u32 = reinterpret_cast<const uint32_t*>(insts_data.data());

  Executable exe;
  exe.entry_.pdi = std::move(pdi_data);
  exe.entry_.asm_instr_runlist.emplace_back(insts_u32, insts_u32 + n_insts);
  return exe;
}

}  // namespace artlite
