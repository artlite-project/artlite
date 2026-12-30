# Python: the venv's (the top-level CMakeLists.txt), with Artlite and Peano.
set(TEST_DATA_DIR "${CMAKE_CURRENT_BINARY_DIR}")

# --- Test data: a design's main.pdi and insts.bin ---

set(ADDONE_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/data/addone.py")
set(ADDONE_DIR "${TEST_DATA_DIR}/addone")
file(MAKE_DIRECTORY ${ADDONE_DIR})
add_custom_command(
  OUTPUT ${ADDONE_DIR}/main.pdi ${ADDONE_DIR}/insts.bin
  COMMAND Python::Interpreter ${ADDONE_SCRIPT} ${ADDONE_DIR}
  DEPENDS ${ADDONE_SCRIPT}
  COMMENT "Design: addone"
)
add_custom_target(addone_design DEPENDS ${ADDONE_DIR}/main.pdi ${ADDONE_DIR}/insts.bin)

# --- C++ test binaries ---

add_executable(artlite_tests npu_test.cpp)
target_link_libraries(artlite_tests PRIVATE artlite_xdna GTest::gtest GTest::gtest_main)
target_compile_definitions(artlite_tests PRIVATE
  TEST_DATA_DIR="${TEST_DATA_DIR}"
)
add_dependencies(artlite_tests addone_design)
add_test(NAME npu_tests COMMAND artlite_tests)

# Host-only tests (no NPU): the packers' tables and geometry, the parameter scratchpad's parser, the host memory
# operations. Built on the host code the backends share (artlite_core).
add_executable(artlite_host_tests scratchpad_test.cpp memory_test.cpp pack_test.cpp)
target_link_libraries(artlite_host_tests PRIVATE artlite_core GTest::gtest GTest::gtest_main)
add_test(NAME host_tests COMMAND artlite_host_tests)

if(TARGET artlite_xrt)  # the XRT backend's argument ABI against its xclbin's metadata
  add_executable(artlite_xrt_host_tests xrt_abi_test.cpp)
  target_link_libraries(artlite_xrt_host_tests PRIVATE artlite_xrt GTest::gtest GTest::gtest_main)
  add_test(NAME xrt_host_tests COMMAND artlite_xrt_host_tests)
endif()
