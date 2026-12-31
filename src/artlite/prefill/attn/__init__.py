"""The attention of a prefill on the decode's KV record format (``decode.kv``): a T-token chunk at position p0 of one
layer, from the qkv GEMMs' output G (``prefill.gemm``: per column c [q of its qh heads | k | v] of KV head c, or its part
of a KV head on several columns: ``Shape.per``) to the O GEMM's A panels, with the chunk's K / V records in the decode's
cache, so the decode continues from them. A KV head's cache is groups of kp + 1 objects of the image's tile size (kp K
objects of records of 8 positions, kp = 2: hi + lo panels, 1: single; the V object), linear in the positions; a chunk
starts at a group (``Shape.pg`` positions: 128 at head_dim 64, 64 at 128). RoPE on the pairs (i, i + hd / 2) (the image's
Q / K rows in rotate-half order), scores in log2 units: q k log2(e) / sqrt(hd) (times ``Shape.logit_scale``).

Two attentions read what one prep writes: ``GroupAttnOperator`` (``groups``' docstring; the layers that read every
position of Llama, Qwen3, MiniCPM5, LFM3 and Flint: 8 cores on a KV head's streams, each 64 queries of a head at a time,
or 32 with hi + lo Q, so a long history is read at most half as often) where it takes the model's shape (``takes``), and
``AttnOperator`` (4 cores, 16 queries of each of their heads, or 8) for the readout models (hi + lo P) and its variants
(sliding windows, packed and non-causal chunks), and for the short chunks of a model whose heads leave most of the 8
cores without queries (Llama 3B, Qwen3 0.6B).

``PrepOperator``: per column c, cores (c, 2) and (c, 3) the Q heads (the first half of the column's heads, the rest),
(c, 4) K, (c, 5) V. Per 8 tokens a Q core turns each of its heads' rows into the attention's operands: q rotated (fp32)
times the score constant, as single bfp16 panels of 8 queries x 8 dims (ND panels: a Q unit; ``Shape.qp`` 2: hi then
lo panels, 2 ND); QS holds per token group and column the qh heads' units. Qwen3's q and k are RMS-normed per head and
times their weights per dim first (``norm``: the layer's weights the cores' first object; its weights reach ~100, so a
row's dims span ~1e5 within a block: Q hi + lo, KL 0.0005-0.0023 of Qwen3 0.6B less on the CPU model with the
attention's roundings). The K core writes K rotated (fp32) as the cache's K
records (kp per 8 dims: hi + lo, or single panels), the V core V (bf16) as V records (per 8 dims a panel of blocks over
the 8 positions); each fills a group's K objects (V object) in L1 and the memtile joins them into the group's objects
(one transfer per group: a column's shim has two output channels). cos / sin from a table of every position
(``cs_table``); the chunk's rows and cache groups by scratchpad parameters (``PrepOperator.params``).

``AttnOperator``: per column c 4 cores, passes of 32 QB queries; core r takes the QB query blocks of 8 from block QB r
of the pass for each of the column's heads (QB qh row blocks), streams the KV head's cache groups from position 0 up to
the pass's and writes their outputs as the O GEMM's A panels. Two streams per column, each through its memtile and
broadcast to the column's 4 cores (a core's two input channels): A the K records (a single-K cache: its K objects,
each unit's two records interleaved per d-block; hi + lo: each group's [K | K] objects, the memtile skipping the first
one's padding), B the pass's Q units ahead of the V objects, both in objects of two units read per d half (a core keeps
its own Q units). A unit is 144 ND bytes: a hi + lo K record (two single ones), two V records, two row blocks' Q units
(hi + lo Q: one row block's). Per chunk of CR records (QB, CR: the most that L1 holds, ``Shape.blocks``):

- the scores on the MMUL, the accumulators starting at the rows' bias: per pair of row blocks one loop of two panel
  streams (Q | K0, K1: four chains, MMUL-bound; hi + lo K: a loop for K hi, then one for K lo; hi + lo Q: each Q panel
  pair's products into the same accumulators, Q lo against K hi only). A single-K chunk is one call on both its K units
  (the pairs' and units' loop pipelined as an outer loop: an iteration's setup under the previous one's MMULs and
  stores); each tile's epilogue writes the softmax's terms v = max(bf16(A), 129), f = bf16(A - v) (bf16, ``vf``: the
  exp's range reduction where the vector slot is idle) and a flag for the softmax when some v reaches 208;
- the softmax (``soft``, from the chunk's first ``pv``) with a running maximum per row, raised (o, l rescaled) only when
  the chunk's maximum exceeds it by 2^16 (``prefill.attn256``'s: m is only the reference of 2^(s - m)); masks only
  on a diagonal chunk; P = 2^(s - m) times 2^64 (o / l cancels it) as 2^(v - 128) 2^f (km.exp2's steps), clamped at
  2^-63 of that (masked lanes v 129, f -1/2), as single bfp16 panels (half the P V MMULs of hi + lo), or hi + lo
  (``Shape.pp`` 2: the output's error then equals its own bfp16 rounding, vs. 1.13-1.39x of it with single P, whose keys
  below 2^-8 of the largest of their 8 round to 0; used by the readout and decision models);
- o += P V per pair of row blocks (each V panel popped once for both: two MMUL chains; both panel streams on load slot B,
  o's accumulator loads on A: MMUL-bound), and the row sums l += P J on the MMUL (J a ones panel: no accumulator in the
  exp loop). Where L1 holds them o is in two copies a region apart, P V reading one and writing the other (in place,
  its loads and stores meet in one region's banks: ~60 cycles a call); ``l1_layout`` puts every hot loop's streams in
  distinct regions;

chunks past every one of the core's queries are skipped (their objects consumed). At the pass's end o / l per head as
the O GEMM's A panels. QB = 2 (64-query passes: half the cache re-reads) where L1 holds it (not 4 heads of 128 dims a
column), else 1. Its passes are bound by the cache's bytes with a KV head per column (at p0 = 8K 5% above their time
without the compute); with two columns a KV head (``Shape.per`` 2) by its cores: 9.6 ms for 2048 tokens of 128 dims a head
at p0 = 8K over the whole history with hi + lo P (~450 cycles per record and core: scores 124, softmax 110, P V 180, the
rest calls and locks), 8.2 with single P, 6.2 without the compute.

The package: ``shape`` (``Shape``, the scratchpad parameters, the cos / sin tables), ``prep`` (``PrepOperator``),
``attention`` (``AttnOperator``) with its variants as one validated ``mode.AttnMode``, ``groups``
(``GroupAttnOperator``), ``ink_groups`` (``InkGroupAttnOperator``: Inkling's, with its relative bias), ``layout``
(``AttnOperator``'s L1) and ``ring`` (the ring variant's memory tiles).
"""

from . import mode
from .attention import AttnOperator
from .groups import GroupAttnOperator
from .ink_groups import InkGroupAttnOperator
from .mode import AttnMode, Kind
from .prep import PrepOperator
from .ring import ring_groups
from .shape import P_CS, Shape, cs_rows, cs_table

__all__ = ["P_CS", "AttnMode", "AttnOperator", "GroupAttnOperator", "InkGroupAttnOperator", "Kind", "PrepOperator", "Shape",
           "cs_rows", "cs_table", "mode", "ring_groups"]
