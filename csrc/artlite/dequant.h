#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace artlite {

/// Whether ``dequant_rows`` reads a GGUF type (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_0, Q3_K, Q4_K, Q5_K,
/// Q6_K, IQ4_NL, IQ4_XS, MXFP4, NVFP4).
bool dequant_supported(std::string_view qtype);

/// n GGUF rows of ``qtype`` (row_bytes apart from raw) dequantized into out (n x cols fp32, its first cols columns: a
/// multiple of the type's block), with the fp32 operations of ``gguf_model.QTensor.dequantize`` in their order (no
/// fused multiply-adds): the same values.
void dequant_rows(std::string_view qtype, const uint8_t* raw, size_t n, size_t row_bytes, size_t cols, float* out);

/// n rows of cols bf16 values (their bits) quantized into Q8_0 blocks (out: n x cols / 32 x 34 bytes), as ggml's
/// quantize_row_q8_0_ref: per 32 values d = max |v| / 127 (stored as fp16), q = round(v / d).
void quantize_q8_0(const uint16_t* bf16, size_t n, size_t cols, uint8_t* out);

}  // namespace artlite
