# Readout models: non-causal and packed chunks

The prefill of embedding, rerank and decision models (SKILL.md "The shape of a prefill").

- **Readouts and non-causal prompts**: `NpuModel.outputs` gathers a prompt's rows per chunk (with no decode-step tail
  and no LM head; the heads run on the host: `models.readouts`, `models.server.decisions`). A non-causal model (vllm-d3:
  `QwenConfig.causal`) runs a whole prompt in one chunk from position 0: all of the flash attention's passes stream the
  prompt's groups, the padding keys of its last group are masked (`PrefillAttnOperator(causal=False)`), and there are
  no decode steps. Its reset does not zero the GDN states (d3-lite: 18.9 MB, ~1 ms of a short readout). Instead, a chunk
  of up to SUB tokens runs the packed GDN operators as one segment from token 0 (the scan zeroes the state itself,
  exactly; its final state belongs to no sequence, which is why causal models cannot do this), and a larger chunk zeroes
  GSTATE first (the packed scan costs more there). LFM3's d1 (`LfmConfig.causal`): the full layers' passes stream the
  prompt's groups (`AttnOperator(causal=False)`, using the causal design's history part from group 0), and each row
  sees its own range of keys (lo, hi per row in a SEG object per pass; S, the keys every row sees, is a parameter).
  This puts a state and its questions in one sequence (`outputs(sets=)`); the SWA and conv layers stay causal.
- **Packed chunks** (a readout model's prefill, `pack`; `NpuModel.readouts`): several inputs (segments) are placed back
  to back in one chunk, so they share its ConfigureOps and weight passes. Only operators that mix tokens need packed
  variants; every other operator works row by row:
  - The attention: each row sees its segment's keys (plus a history that every row sees: a shared prefix). The Llama
    path's attention (`prefill.attn.AttnOperator(window=)`) is DMA-bound (with compute compiled out it still takes
    88-92% of its time), so skipping the compute of masked chunks saves nothing. Instead, each pass streams a fixed
    window of cache groups that ends at the pass's own group (with no runtime parameters, a sequence reads at most 32),
    which caps a segment at `PACK_SPAN`. After a history of up to `RING_HOLD` groups, chunks from 1024 tokens up use
    its ring variant (`ring=`, `("ring", T)` programs): each column's memory tile holds the history and the last W + 1
    groups, each read from DDR once, and the cores become the bound. A prompt of one cache group that the inputs
    continue, and that is not cached yet, rides in the first packed chunk as its first segment, with the keys before
    `P_HK` seen by every row (`run_packed(lead=)`, `NpuModel.readouts(lead=)`: used for a rerank query). qwen35's
    attention (`PrefillAttnOperator(pack=)`) streams as unpacked and builds its masks with vector compares against
    per-lane lo / hi (a scalar loop that builds them doubles a packed layer's time). Both take the rows' first / last
    keys on a stream (SEG, one object per pass, holding values in the order the memtile walk leaves them) and mask the
    rest.
  - qwen35's GDN prep / scan (`pack=`): the mask PM per token is 1 + the token's distance from its segment's first
    token, and d = -2 marks that first token (natural decays round to -1.0). The scan's reset is exact: the cut E terms
    are held at -1, and the values they multiply are zeroed by select (`al::mulff`'s bf16 hi + lo products leave 2^-17
    of x in x + (-1) x, so a long segment's state leaked 9% into the next one). The convs of a segment's first 3 tokens
    use only that segment's taps.
  - Tree chunks (a recurrent model's inputs after a cached prefix: qwen35's `tree_sizes`, `run_packed` at p0 > 0):
    each segment continues the prefix's states, starting from a 16-token scan chunk. The scan cores hold the prefix's
    state quarter next to the running one (their L1 comes from one-deep core FIFOs with the chunk's state update after
    their release, the v conv scratch in the union, and one SiLU table copy: `km.act(copies=1)`). A chunk whose first
    token starts a segment (a gate slot of the record holds the mask) starts from the prefix's state, with the conv
    windows taken from the prefix's rows; GdnOut writes the prefix's conv state back, so the chunk leaves the states as
    they were (no checkpoint, no restore). On Kev-4B, every row is bit-identical to the question run alone after the
    checkpoint; 8 x 64 tokens after 256 take 387 vs. 1006 ms.
  - Positions per token: the cos / sin rows are written past the table's text rows (rows that otherwise only padding
    tokens read).
  - Test a packed chunk against each segment run alone in a chunk of the same size, because GEMM K parts and norm splits
    differ between sizes. K records come out bit-identical. V's blocks span a record's 8 positions, so a segment that
    starts inside one rounds every V differently. Segments aligned to 32-token key chunks are bit-identical up to their
    last V record (with the window attention; the ring takes the key chunks in its slots' order).
  - `ChunkPrefill.pack` plans a request (first-fit-decreasing into each size, with each chunk's inputs moved into
    smaller chunks, or run alone, where that is not faster).
  - Qwen3-Reranker-0.6B's 4096-token packed chunk after a 64-token prompt takes 332 ms with the ring attention vs.
    346 ms with the window.
