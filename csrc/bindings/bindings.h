#pragma once

// The Python module's bindings, a function per domain (NB_MODULE in module.cpp calls them in this order).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstddef>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace artlite::bindings {

/// The bindings' array argument: C-contiguous, in host memory (const T: read only, read-only arrays accepted). An
/// argument the function writes into, one whose elements are bits rather than values (GGUF blocks, bf16 words) and a
/// file's mapping are noconvert ("out"_a.noconvert()): nanobind would otherwise pass a converted copy of an array of
/// another dtype or layout (the writes going to the copy, the bits converted as values, the whole file read).
template <class T, size_t N = 1>
using Array = nb::ndarray<T, nb::ndim<N>, nb::c_contig, nb::device::cpu>;

/// A numpy array that takes over v's elements (no copy).
template <class T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> owned(std::vector<T>&& v) {
  auto* p = new std::vector<T>(std::move(v));
  nb::capsule owner(p, [](void* q) noexcept { delete static_cast<std::vector<T>*>(q); });
  return {p->data(), {p->size()}, owner};
}

/// The NPU's turn between processes, Buffer, HwContext, Executable, Device (the shim's objects).
void bind_device(nb::module_& m);
/// Kernel: dispatches, asynchronous ones and their waits.
void bind_dispatch(nb::module_& m);
/// ParameterScratchpad.
void bind_scratchpad(nb::module_& m);
/// Profiler and dump_buffer.
void bind_profiler(nb::module_& m);
/// GGUF strings, row dequantization, Q8_0 quantization.
void bind_gguf(nb::module_& m);
/// Sampling: top_logits, pick, max_prob, logsumexp.
void bind_sampling(nb::module_& m);
/// The weight packers: pack_tiles, pack_slots.
void bind_pack(nb::module_& m);
/// The MoE prefill's host step: moe_route, moe_route_bias, moe_plan, moe_weights, the operators' control streams
/// (CtlBlocks, ctl_stream, moe_gather_streams, moe_marks, moe_expert_streams, moe_combine_streams); an expert pool's
/// decode: PoolMailbox.
void bind_moe(nb::module_& m);
/// Text: the pretokenizers (pretokenize_<split>), BpeEncoder.
void bind_text(nb::module_& m);
/// The exception types and their translators, the heap reclaim hook (after every function that raises them).
void bind_errors(nb::module_& m);

}  // namespace artlite::bindings
