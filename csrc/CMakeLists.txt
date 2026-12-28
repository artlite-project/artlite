# What every backend shares (dequantization, executables, a model file's scattered reads, GGUF strings, host memory
# operations, the parameter scratchpad, weight packing, the MoE prefill's host step, an expert pool's slots and waits,
# sampling, byte-level BPE, torch's normal noise, the DiT's activation panels, Qwen4's n-gram embeddings, a drafter's
# mixes of a prompt chunk's taps, the threads kept for short runs)
add_library(artlite_core OBJECT
  artlite/awq_rows.cpp
  artlite/bpe.cpp
  artlite/dequant.cpp
  artlite/engram.cpp
  artlite/executable.cpp
  artlite/file_reads.cpp
  artlite/gguf_json.cpp
  artlite/lora.cpp
  artlite/memory.cpp
  artlite/moe_host.cpp
  artlite/moe_pool.cpp
  artlite/pack_run.cpp
  artlite/panels.cpp
  artlite/paro_rounds.cpp
  artlite/sampling.cpp
  artlite/scratchpad.cpp
  artlite/slot_pack.cpp
  artlite/tap_mix.cpp
  artlite/tile_pack.cpp
  artlite/torch_randn.cpp
  artlite/workers.cpp
)
target_include_directories(artlite_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
if(MSVC)
  set_source_files_properties(artlite/tile_pack.cpp artlite/slot_pack.cpp artlite/pack_run.cpp artlite/moe_host.cpp
                              artlite/moe_pool.cpp artlite/sampling.cpp artlite/panels.cpp artlite/engram.cpp
                              artlite/lora.cpp
                              PROPERTIES COMPILE_OPTIONS /arch:AVX512)
  set_source_files_properties(artlite/tap_mix.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/fp:precise")
  # (the embedding rows' fp32 operations as gguf_model's QTensor.dequantize orders them: no fused multiply-adds)
  set_source_files_properties(artlite/dequant.cpp artlite/paro_rounds.cpp PROPERTIES COMPILE_OPTIONS /fp:precise)
  # (torch's noise: its AVX2 arithmetic, the FMAs spelled out, no others)
  set_source_files_properties(artlite/torch_randn.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/fp:precise")
else()
  # the weight packers' AVX-512 VBMI / GFNI code, the MoE routing's, an expert pool's, sampling's, the DiT's panels, the
  # n-gram rows' decode (Artlite runs on Zen 5 only)
  set_source_files_properties(artlite/tile_pack.cpp artlite/slot_pack.cpp artlite/pack_run.cpp artlite/moe_host.cpp
                              artlite/moe_pool.cpp artlite/sampling.cpp artlite/panels.cpp artlite/engram.cpp
                              artlite/lora.cpp
                              PROPERTIES COMPILE_OPTIONS -march=znver5)
  set_source_files_properties(artlite/dequant.cpp artlite/paro_rounds.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
  set_source_files_properties(artlite/torch_randn.cpp PROPERTIES COMPILE_OPTIONS "-march=znver5;-ffp-contract=off")
  # (the drafter's taps' mixes: numpy's arithmetic, no fused multiply-adds)
  set_source_files_properties(artlite/tap_mix.cpp PROPERTIES COMPILE_OPTIONS "-march=znver5;-ffp-contract=off")
endif()

# A backend: its shim, the Kernel on it (kernel.cpp over the backend's part, kernel_backend.h) and the code over its contexts (the profiler, the NPU's turn between processes)
set(ARTLITE_ON_SHIM artlite/kernel.cpp artlite/profiler.cpp artlite/turn.cpp $<TARGET_OBJECTS:artlite_core>)

if(NOT WIN32)  # the amdxdna driver's ioctls
  add_library(artlite_xdna STATIC
    shim_xdna/device.cpp
    shim_xdna/bo.cpp
    shim_xdna/hwctx.cpp
    artlite/kernel_xdna.cpp
    ${ARTLITE_ON_SHIM}
  )
  target_include_directories(artlite_xdna PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/shim_xdna)
  target_link_libraries(artlite_xdna PUBLIC PkgConfig::LIBDRM)
endif()

if(XRT_DIR)  # XRT's API (the Ryzen AI software's xrt_coreutil on Windows)
  add_library(artlite_xrt STATIC
    shim_xrt/device.cpp
    shim_xrt/bo.cpp
    shim_xrt/hwctx.cpp
    shim_xrt/xclbin.cpp
    artlite/kernel_xrt.cpp
    ${ARTLITE_ON_SHIM}
  )
  target_include_directories(artlite_xrt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${XRT_INCLUDE_DIR})
  target_compile_definitions(artlite_xrt PUBLIC ARTLITE_SHIM_XRT ARTLITE_XRT_DIR="${XRT_DIR}")
  if(WIN32)
    target_compile_definitions(artlite_xrt PUBLIC DISABLE_ABI_CHECK=1)
    target_link_libraries(artlite_xrt PUBLIC advapi32)  # (large pages: the process's SeLockMemoryPrivilege)
  endif()
  target_link_libraries(artlite_xrt PUBLIC ${XRT_COREUTIL_LIBRARY})
endif()
