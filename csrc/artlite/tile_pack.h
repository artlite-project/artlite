#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artlite/pack_run.h"

namespace artlite {

/// The tile formats of ``artlite.formats`` with a native packer (every slot's ``pack``; BFP16 of BF16, F16 and
/// F32 tensors).
enum class TileFormat {
  Q4_K, Q5_K, Q6_K, Q4_0, Q8_0, Q4_1, Q2_K, Q3_K, IQ3_XXS, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S, IQ4_NL,
  IQ4_XS, Q6_KH, Q4_1_64, P4_128, P5_128, NVFP4, Q8_0H, Q2_0, MXFP4, Q5_0, Q5_1, BFP16_BF16, BFP16_F16, BFP16_F32
};

/// "Q4_K", "Q5_K", "Q6_K", "Q4_0", "Q8_0", "Q4_1", "Q2_K", "Q3_K", "IQ3_XXS", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS",
/// "IQ2_S", "IQ3_S", "IQ4_NL", "IQ4_XS", "Q6_KH" (Q6_K's high plane, from Q6_K blocks), "Q4_1_64" (from Q4_1 blocks in
/// equal pairs), "P4_128", "P5_128" (from awq_rows' blocks), "NVFP4", "Q8_0H" (Q8_0's high plane, from Q8_0 blocks),
/// "Q2_0", "MXFP4", "Q5_0", "Q5_1", "BFP16/BF16", "BFP16/F16", "BFP16/F32" -> the format (throws on others).
TileFormat tile_format(std::string_view name);

/// Bytes of a GGUF row per 256 columns of a format (its blocks; BF16 / F16: 512, F32: 1024).
size_t block_bytes(TileFormat f);

/// Bytes a tile of R rows of nsb super-blocks uses of its format's S (``~size_t(0)``: an R the format has no tile for).
size_t used_bytes(TileFormat f, int R, int nsb);

/// Most super-blocks of a tile.
constexpr int kMaxNsb = 16;

/// A run of row tiles in every column block of a weight image's region (``decode.image.Block``): column c's
/// n rows (indices into the stacked tensors, -1: a zero row) as n / (R G) row tiles of S bytes over n_kc K chunks
/// of 256 nsb columns, row tile rt's tile of chunk kc at ``Region.tile(rt0 + rt, kc)`` of the column block
/// (column c's block at offset + c col_stride). A tensor row holds row_sb super-blocks (at most n_kc nsb): the
/// columns past them are zero super-blocks (a K padded to whole chunks). G > 1 (row groups: one chunk): a tile row is G
/// tensor rows, consecutive in ``rows``, one after the other along K, nsb / G super-blocks each (G 8: half
/// super-blocks), a row's bytes past its own zero. BFP16 of F32 tensors: row index
/// 2 i + p is plane p of stacked row i (0: bfp16(w), 1: bfp16(w - plane 0)).
///
/// tile0 >= 0 (a ``Region.half`` region's block, one K group: a row tile's chunks consecutive): the block's tiles from
/// tile tile0 of the column block on, col_tiles tiles a column block; row tile rt's chunks at tile0 + rt n_kc (pair 0),
/// or (pair 1) in pairs of 2 n_kc - 1 tiles: row tile 2 q's full chunks, the pair's tail tile, row tile 2 q + 1's full
/// chunks, the tail tile's tile rows those of 2 q's rows (its first nsb / 2 super-blocks) and 2 q + 1's (the others)
/// over the tensor rows' last nsb / 2 super-blocks (row_sb = (n_kc - 1) nsb + nsb / 2); an odd last row tile's
/// second half zero super-blocks.
///
/// qt > 0 (with tile0, pair 0: a region whose input ends a tail of qt super-blocks into its last chunk, ``decode.image.Region``'s
/// ``qt``): the row tiles in groups of g = nsb / qt (a block's last: what is left), a group's tiles its row tiles' full
/// chunks (n_kc - 1 each, row tile after row tile), then its tail tile, whose super-blocks j qt .. j qt + qt - 1 are the
/// group's row tile j's last qt super-blocks (row_sb = (n_kc - 1) nsb + qt; a group of fewer than g: zero super-blocks
/// past its row tiles').
///
/// k_bytes > 0 (a K slice: an MoE down's part of its K, ``models.inkling2.image``): a tensor row is row_stride bytes, the
/// block's row its k_bytes from byte k0 on (whole GGUF blocks), the rest of its row_sb super-blocks zero bytes.
///
/// bias != nullptr (linear layers with biases, ``decode.image.Block.bias``; plain row tiles or row groups of R <= 16 rows):
/// the stacked rows' biases; a row tile's go into the end of its last chunk's tile, past the format's bytes: row r of
/// group j (entry G r + j of ``rows``) at 64 (j + 1) - 4 r bytes before the end (a zero row's: 0).
///
/// digits != nullptr (rows that end short of their last chunk, or of their part of a tile row; MXFP4, Q5_0, Q8_0): a value
/// per stacked row, which weights in the row's padding columns add up to: a GEMM whose inputs are ones there adds it. The
/// padding's block i (32 columns) holds digit digit0 + i of the value: with r_0 the value, digit j is n_j 2^e_j, the nearest
/// to r_j of the finest e_j whose n_j the block's codes reach (at least 8 bits), and r_{j + 1} = r_j - n_j 2^e_j.
struct PackBlock {
  TileFormat fmt;
  int R;
  size_t S;
  int nsb;
  int n_kc;
  int kc_group;          // the region's K chunks per group
  int n_rt;              // the region's row tiles
  int rt0;               // the block's first row tile
  size_t offset;         // the region's first byte in the image
  size_t col_stride;     // bytes from a column block to the next (at least the block's)
  int row_sb;            // super-blocks of a tensor row
  std::vector<std::pair<const uint8_t*, int64_t>> tensors;  // stacked (GGUF blocks, rows) of row_sb blocks each
  const int64_t* rows;   // (cols, n)
  int cols;
  int64_t n;
  int G = 1;             // tensor rows per tile row
  int64_t tile0 = -1;    // (>= 0) the block's first tile in a column block: its tiles by index (see above)
  int pair = 0;          // (tile0) row tiles in pairs sharing their tail tile
  int64_t col_tiles = 0; // (tile0) tiles of a column block
  size_t row_stride = 0; // (k_bytes) bytes of a tensor row
  size_t k0 = 0;         // (k_bytes) the slice's first byte in a tensor row
  size_t k_bytes = 0;    // (> 0) the slice's bytes (at most row_sb super-blocks)
  int qt = 0;            // (tile0, > 0) the tail's super-blocks: row tiles in tail-last groups (see above)
  const float* bias = nullptr;  // (as many as the stacked rows) their biases, into the tiles' ends (see above)
  const float* digits = nullptr;  // (as many as the stacked rows) values as weights in the padding columns (see above)
  int digit0 = 0;        // (digits) the padding's first digit
};

struct PackOptions {
  unsigned threads = 0;  // 0: one per physical core
  /// Rows of a work item at most (0: 2048). A packing of a few experts (an expert pool's refills: one expert's halves,
  /// 512 gate / up rows and 2048 down rows each) takes more items of fewer rows, so that its threads share them evenly.
  int64_t item_rows = 0;
  /// The files the tensors lie in and the caller's mappings of them (pack::MappedFile): a tensor inside a mapping is read
  /// through views of the packer's own, read into the page cache a window ahead of the workers (a file not in the page
  /// cache streams from the disk while they pack) and unmapped tensor by tensor (pack::Views); a tensor outside every
  /// mapping is memory of the caller's, read as it is.
  std::vector<pack::MappedFile> files;
  /// IQ1_S tiles' grid masks (``formats.iq1.grid_masks``: 2048 entries A | B << 8): the blocks of IQ1_S need them.
  const uint16_t* iq1_masks = nullptr;
};

/// Write the tiles of every block into ``out`` (the PAD bytes and other gaps are left as they are), bit-identical
/// to the numpy packers of ``tests/formats/pack_ref.py``. Threads take items of about 2048 rows of a block's column
/// (``item_rows``); the tiles go out with direct stores into DRAM (``memory::stream_copy``: no flush needed for the
/// device after it).
void pack_tiles(uint8_t* out, size_t out_size, const std::vector<PackBlock>& blocks, const PackOptions& opt = {});

}  // namespace artlite
