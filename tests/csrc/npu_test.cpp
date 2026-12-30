#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#include "artlite/kernel.h"
#include "shim_xdna/bo.h"
#include "shim_xdna/device.h"
#include "shim_xdna/hwctx.h"
#include "shim_xdna/xrt_mem.h"

static std::vector<uint8_t> read_file(const std::string& name) {
  std::ifstream f(std::string(TEST_DATA_DIR) + "/" + name, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), {}};
}

struct NpuFixture {
  std::vector<uint8_t> insts;
  shim_xdna::device dev{};
  std::unique_ptr<shim_xdna::hw_ctx> ctx;

  explicit NpuFixture(const std::string& design)
      : insts(read_file(design + "/insts.bin")),
        ctx(dev.create_hw_context(read_file(design + "/main.pdi"))) {}

  std::unique_ptr<shim_xdna::bo> make_instr_buf() {
    auto buf = dev.alloc_bo(insts.size(), static_cast<uint32_t>(XRT_BO_FLAGS_CACHEABLE));
    std::memcpy(buf->map(), insts.data(), insts.size());
    buf->sync(shim_xdna::direction::host2device);
    return buf;
  }
};

TEST(NPU, Addone) {
  constexpr size_t N = 1024;
  NpuFixture npu("addone");
  auto instr_buf = npu.make_instr_buf();

  auto in = npu.dev.alloc_bo(N * sizeof(int32_t), static_cast<uint32_t>(XCL_BO_FLAGS_HOST_ONLY));
  auto out = npu.dev.alloc_bo(N * sizeof(int32_t), static_cast<uint32_t>(XCL_BO_FLAGS_HOST_ONLY));

  auto in_span = std::span{static_cast<int32_t*>(in->map()), N};
  std::iota(in_span.begin(), in_span.end(), 0);
  in->sync(shim_xdna::direction::host2device);
  std::memset(out->map(), 0, out->get_properties().size);
  out->sync(shim_xdna::direction::host2device);

  artlite::Kernel kern(npu.dev, *npu.ctx);
  const std::reference_wrapper<shim_xdna::bo> bufs[] = {*in, *out};
  kern.dispatch(*instr_buf, bufs, /*spin_after_us=*/-1, /*spin_cpu=*/0, /*instr_bytes=*/0);
  out->sync(shim_xdna::direction::device2host);

  auto o = std::span{static_cast<int32_t*>(out->map()), N};
  for (size_t i = 0; i < N; ++i) ASSERT_EQ(o[i], static_cast<int32_t>(i) + 1) << "index " << i;
}
