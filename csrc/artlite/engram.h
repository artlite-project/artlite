#pragma once

// Qwen4's n-gram embeddings (Engram; llama.cpp's PLE) on the host: the table rows of a window of tokens' hashes and
// their gather from the mapped table, decoded to bf16 (what the model's projections read) or fp32.

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace artlite {

/// The hash of a model's n-gram heads (``model_config.EngramConfig``): n-grams of 2 .. ``ngram`` tokens, ``per`` heads
/// each (heads = (ngram - 1) per, n-gram n's heads from (n - 2) per), the multipliers (ngram), each head's row offset
/// and count, the token that cuts the window.
struct EngramHash {
  int ngram = 0, per = 0;
  int32_t eos = 0;
  std::vector<uint64_t> mult;
  std::vector<uint32_t> offset, size;

  int heads() const { return (ngram - 1) * per; }
};

/// The table rows (n x heads) of n positions: window holds the ngram - 1 tokens before the first position (oldest
/// first; a negative id where the sequence has none) then the n positions' tokens. A position's n-gram n hashes
/// t[p] m[0] ^ t[p - 1] m[1] ^ .. ^ t[p - n + 1] m[n - 1] (64-bit wrapping products), its row hash mod size[h] +
/// offset[h]; the predecessors from the first eos or missing one on read as eos (llama.cpp's
/// llm_graph_input_qwen4exp_ple::set_input).
void engram_rows(const EngramHash& h, const int32_t* window, size_t n, int32_t* rows);

/// Rows of a table (``table_rows`` rows of ``row_bytes``, GGUF type ``qtype``: a type of ``dequant_supported``)
/// decoded into out (n x cols, the rows' first cols values): ``bf16`` out as bf16 bits rounded to nearest even
/// (uint16_t), else fp32 (float). IQ4_NL rows (AVX-512) give d IQ4[q] exactly, the other types ``dequant_rows``'s values.
/// ``threads``: 0, one per 512 rows up to the hardware's threads (a row fault waits on the disk: a prompt's rows from a
/// cold file want many). Throws Error for a row outside the table.
void engram_gather(std::string_view qtype, const uint8_t* table, size_t table_rows, size_t row_bytes, size_t cols,
                   const int32_t* rows, size_t n, void* out, bool bf16, unsigned threads);

}  // namespace artlite
