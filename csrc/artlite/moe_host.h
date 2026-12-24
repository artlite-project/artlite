#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace artlite {

/// The routing of n tokens (``moe.plan.route``): per token t its k largest of E logits (the router GEMM's rows: expert
/// e at logits + t row + (e / per_col) pitch + e % per_col), largest first, ties to the lower id, into ids (n x k) and
/// weights (n x k): e^(l - l_max) over the k in double, normalized (numpy's summation order), rounded to fp32; with
/// ``sigmoid`` sigmoid(l) over their sum (at least 2^-14).
void moe_route(const float* logits, int64_t n, int64_t row, int per_col, int64_t pitch, int E, int k, bool sigmoid,
               int32_t* ids, float* weights);

/// The routing of n tokens by biased keys (``decode.route.top_k_bias``: Inkling's, MiniCPM5's): per token t its E
/// logits (E <= 512, a multiple of 16), expert e's at logits + t row + offsets[e], or (offsets null) as ``moe_route``'s
/// with per_col a multiple of 16; with ``lo``, plus lo's at the same offsets (Inkling's router against x hi and x lo).
/// The k <= 16 largest keys float(sigmoid(l)) + bias[e] (sigmoid in double), largest first, ties to the lower id, into
/// ids (n x k), and weights (n x k, W: double, or rounded once to float): sigmoid(l) / s times dscale[e], s their sum +
/// 1e-20, or with ``clamp`` their sum, at least 2^-14 (llama.cpp's). Throws on a NaN logit.
template <class W>
void moe_route_bias(const float* logits, const float* lo, int64_t n, int64_t row, int per_col, int64_t pitch,
                    const int32_t* offsets, int E, int k, const float* bias, const double* dscale, bool clamp,
                    int32_t* ids, W* weights);

/// The chunks of an MoE layer's routing (``moe.plan.Plan``): columns (even in number) of ``cap`` chunk slots each:
/// counts (cols) a column's chunks, the first shared[c] of them half of a pair (below); experts (cols x cap) their
/// experts, sizes (cols x cap; 0 past the counts) their pairs, rows (cols x cap x chunk) their tokens.
struct MoeChunks {
  int cols, cap, chunk;
  int32_t *experts, *counts, *shared, *sizes, *rows;
};

/// The chunks of n tokens' routing (ids n x k) into p: an expert's (token, slot) pairs in token order, in chunks of at
/// most ``chunk``, taken by twos: chunks 2 i and 2 i + 1 of an expert are slot j of an even column and of the next one
/// (``shared``: one stream of the expert's weights serves both). The columns take the pairs of all the experts in turn,
/// then the experts' chunks left over; rows past a chunk's pairs: its first token. pos (n x k): the row (c cap + j)
/// chunk + i of each pair. A column without a chunk takes one row of the first. Throws if a column needs more than cap.
void moe_plan(const int32_t* ids, int64_t n, int k, int E, const MoeChunks& p, int32_t* pos);

/// What an operator's control streams are made of (``moe.ctl.blocks``), the same for all of them.
class CtlBlocks {
 public:
  /// A word an address goes into: bases[base] + offset, its low 32 bits into word lo, its high ones ORed into word hi
  /// (hi < 0: lo alone).
  struct Slot {
    int32_t lo, hi, base;
    int64_t offset;
  };
  /// A block's packets.
  struct Body {
    std::vector<uint32_t> words;
    std::vector<Slot> slots;
  };
  static constexpr size_t kTail = 15;  // (a tail's words: ``moe.ctl.NEXT_WORDS``)
  /// A task block 0 can queue before the first body: its own padding packets again, any number of times, so that the
  /// stream starts later. at: the padding's first word; push: the word of the task's push (its control header; its data
  /// after it), which without a wait becomes ``idle`` (a write that changes nothing).
  struct Wait {
    int32_t at = -1, push = -1;  // (-1: none)
    std::pair<uint32_t, uint32_t> idle;
  };

  /// block0: the first block's words; fields: (word, field) where the first body's BD goes in it: 0 its length, 1 and 2
  /// its address, low and high, 3 its lock's bits, and 4 and 5 the address of the wait's padding; tails: two, the ones
  /// after an even and after an odd body.
  CtlBlocks(std::vector<uint32_t> block0, std::vector<std::pair<int32_t, int32_t>> fields, std::vector<Body> bodies,
            std::vector<uint32_t> tails, Wait wait);

  std::vector<uint32_t> block0;
  std::vector<std::pair<int32_t, int32_t>> fields;
  std::vector<Body> bodies;
  std::vector<uint32_t> tails;
  Wait wait;
};

/// A control stream written block by block: block 0, then blocks of bodies, each but the last with the tail that writes
/// the next one's BD (its length, its address, its lock's bits) and pushes it.
class CtlWriter {
 public:
  /// Into out (room for ``capacity`` words), which the device reads at address ``at``; ``waits``: how many times block
  /// 0's wait runs before the first block (``CtlBlocks::Wait``; at most 256).
  CtlWriter(const CtlBlocks& blocks, uint32_t* out, size_t capacity, uint64_t at, int waits = 0);
  /// The next block, its BD with an acquire (``ctl_acquire``; 0: none).
  void begin(uint32_t lock);
  /// ``body``'s packets into the block, its addresses from bases.
  void add(int32_t body, const uint64_t* bases);
  /// The block begun last is the stream's last one.
  void end();
  /// A block of one body.
  void put(int32_t body, const uint64_t* bases, uint32_t lock, bool last) {
    begin(lock);
    add(body, bases);
    if (last) end();
  }
  /// The words written.
  size_t words() const { return w_; }

 private:
  uint32_t* room(size_t n);
  void close(size_t tail);

  const CtlBlocks& b_;
  uint32_t* out_;
  size_t capacity_;
  uint64_t at_;
  size_t w_ = 0, n_ = 0;  // (words, blocks written)
  size_t start_ = 0;      // (the block's first word)
  uint32_t* bd_ = nullptr;  // (what starts the block: block 0 or the tail before it)
};

/// The bits of a shim BD's word 7 that acquire ``value`` of a lock.
constexpr uint32_t ctl_acquire(int lock, int64_t value) {
  return 1u << 12 | (uint32_t(-value) & 0x7F) << 5 | uint32_t(lock);
}

/// Where an operator's streams go: column c's into out + c words, which the device reads at ``at`` + 4 c words; used
/// (cols): the words written.
struct CtlOut {
  uint32_t* out;
  size_t words;
  uint64_t at;
  int64_t* used;
};

/// The gathered norm's streams (``moe.gather.GatherNormOperator.streams``): per chunk its groups of 8 valid rows, token
/// t's row at x + t pitch; a chunk's first block (body 1 + 4 (the column's first) + 2 (k % 2) + (its last)) also pushes
/// its drain of ``group`` words a group to slot c cap + k of ``slot`` bytes from xp, once lock locks[k % 2] gives 1.
void moe_gather_streams(const CtlBlocks& b, const MoeChunks& p, uint64_t x, int64_t pitch, uint64_t xp, int64_t slot,
                        int64_t group, std::pair<int, int> locks, const CtlOut& o);

/// An expert GEMM's streams (``moe.expert_gemm.ExpertGemmOperator.streams``). Chunk k's block consists of its weights'
/// tasks (body 0 its own, 1 a pair's, in an even column; an odd column's chunk of a pair has none), its drains (body 6 +
/// 4 (k % 2) + 2 (the column's last) + (its rows from m on active)) and its inputs' (body 2 + 2 set + (active); set k % 2,
/// but 0 for a chunk with weights' tasks unless ``ahead``: then the block before has them, if it has weights' tasks).
/// Weights of several ``parts``: part i's tasks in a block of their own after it (body 14 + 2 (i - 1) + (a pair's)), which
/// runs once the part before left the shim, in the same BDs. Bases: the expert's weights, the chunk's C and A, the marker.
struct ExpertStreams {
  uint64_t slab;              // the experts' weights: expert e's runs[e] bytes from here, or e stride
  int64_t stride;
  std::span<const int64_t> runs;
  uint64_t a, c;              // the chunk slots' inputs and outputs, a_slot and c_slot bytes each
  int64_t a_slot, c_slot;
  int m;                      // a MAC row's tokens: a chunk of more has its other rows active
  int objects;                // the C objects a chunk's drain of a channel releases its lock for
  size_t marker;              // words of ones at a column's end
  std::pair<int, int> locks;  // the drains' locks (chunk k: k % 2)
  bool ahead;                 // a chunk's inputs pushed with the weights of the one before it
  int waits;                  // columns 2 i and 2 i + 1 start i ``waits`` later (``CtlWriter``)
  int parts;                  // the parts of a chunk's weights
};
void moe_expert_streams(const CtlBlocks& b, const MoeChunks& p, const ExpertStreams& e, const CtlOut& o);

/// The combine's streams (``moe.gather.CombineOperator.streams``): column c's are of tokens c T / cols ..; per token,
/// per output Y (one, or Inkling's two) the rows of its k pairs, 8 a block: pair i's at y + (chunk slot) slot + (row in
/// it) row bytes for its place pos[t, i] (a token past n: pos[0, 0]).
struct CombineRows {
  uint64_t y;
  int64_t slot, row;
  int32_t first, later;  // the body of a column's first block, of the later ones
};
void moe_combine_streams(const CtlBlocks& b, const int32_t* pos, int64_t n, int64_t T, int k, int cols, int chunk,
                         std::span<const CombineRows> ys, const CtlOut& o);

/// The combine's weights (``moe.gather.wt_row``) of T tokens, into DRAM (no flush needed after it): token t's ``width``
/// floats at out + t pitch (whole cache lines) are its k routed experts' (w: n x k), at ``shared`` (0: none) the shared
/// expert's: sigmoid(gate[t row]), or 1 without ``gate``; zeros between, and for the tokens past n.
struct MoeWeights {
  const float* w;
  int64_t n;
  int k, shared;
  const float* gate;
  int64_t row;
};
void moe_weights(const MoeWeights& m, int64_t T, float* out, int64_t pitch, int width);

}  // namespace artlite
