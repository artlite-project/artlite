# Qwen4 on the NPU

Qwen4-35B-A3B (llama.cpp architecture `qwen4exp`) keeps Qwen3.6-35B-A3B's layers and experts (Gated DeltaNet layers
with a full-attention layer every fourth, an FFN of 256 experts of which 8 run per token and a shared expert:
[Qwen3.6 35B-A3B](qwen35.md#mixture-of-experts-qwen36-35b-a3b)) and adds three things:

- hyper-connections: the residual is 4 streams of 2048 channels, and a mixer before each block (attention, GDN or
  FFN) and before the LM head computes the block's input from the streams and how strongly the block's output is
  written back into each;
- n-gram embeddings (Engram) at layer 1: the 2- and 3-grams ending at each token hash to 16 rows of a 160-million-row
  table, which a key and a value projection and a short causal convolution add to that layer's streams;
- sparse attention (QSA): past 2051 positions each query attends to the 512 blocks of 4 positions that an indexer
  selects, and to its own latest block.

Running it: [artlite-cli](../cli.md), [artlite-server](../server.md); `--think` lets the model think (default: an empty
thought); default sampling: the file's (`general.sampling.*`).

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/charts/qwen4-35b-a3b-dark.svg">
  <img alt="Qwen4 35B-A3B: decode and prefill speed in tokens/s after a 1k- and a 32k-token prompt, a bar per file and drafter, FastFlowLM's under the comparable file" src="../images/charts/qwen4-35b-a3b.svg">
</picture>

How it is measured: [Benchmark methodology](../methodology.md).

## Model files

unsloth's files are split in two (`model_config.qwen4_gguf(quant)`):

```
$ARTLITE_MODELS_DIR/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf  (-m names this one)
$ARTLITE_MODELS_DIR/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf  (the n-gram table, 11.5 GB)
$ARTLITE_MODELS_DIR/unsloth/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf  (its vision encoder; model_config.qwen4_mmproj())
$ARTLITE_MODELS_DIR/unsloth/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf  (its DFlash2 drafter, optional, the default where it is here)
```

unsloth's UD-IQ2_XS runs too (its first file 13.0 GB, the routed experts IQ2_XS, IQ2_S and IQ3_XXS; its second file is
UD-IQ4_XS's n-gram table byte for byte, so a link to that serves). After 1024 tokens of the essays the decode's KL from
llama.cpp's serial run is 0.048 (llama.cpp's batched run: 0.067); generation runs 20.4 tokens/s after 1K tokens (a step
48.9 ms), 27.2 with its MTP block. It drafts with its MTP block, as does any file of experts under 4 bits per weight:
the DFlash2 drafter's design of 8 slots takes tiles of 16 rows at most, and theirs have more (IQ2_XS and IQ2_S 24,
IQ3_XXS 23; `--spec-type draft-dflash` is refused).

ISTA-DASLab's GSQ-RCO builds run too (`model_config.qwen4_gsq_gguf(quant)`): the IQ builds IQ2_S, Q2_K_XL, IQ3_XXS and
IQ3_S (IQ1_S .. IQ3_S experts) and the K builds Q3_K_XXS, Q3_K, Q3_K_XL and Q4_K_S (Q2_0 .. Q5_K experts), with BF16
mixers at the LM head. Their repository holds the n-gram table once, in `ngram/` (BF16 or Q8_0): as for llama.cpp,
link it next to the build under the build's second file name:

```
$ARTLITE_MODELS_DIR/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf  (-m names this one)
$ARTLITE_MODELS_DIR/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf  (a link to ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf)
```

They draft with their MTP block (the repository has no DFlash2 drafter). After 1024 tokens of the essays the decode's KL
from llama.cpp's serial run is 0.022 for IQ3_S (llama.cpp's batched run: 0.027) and 0.026 for Q3_K (0.021); a
decode step takes 48.8 ms (IQ3_S) and 52.1 ms (Q3_K).

Other builds run as well (`-m` with the file's path): those of llama.cpp's `llama-quantize`, with an importance matrix
or without, in one file or split, whose tensors mix the K, IQ, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, BF16 and F32 types, with or
without an MTP block, also where a layer's experts have their gate and up projections in two different types (as in most
of bartowski's builds, Q4_K_M among them). Their n-gram table may be of any of those types or of Q2_0. A file is refused
as it loads, with the tensor named, when a weight is of a type without a kernel.

The models directory: [Installation](../install.md#models-directory).

## How the NPU path works

The layers it shares with Qwen3.6-35B-A3B run as that model's ([qwen35](qwen35.md#how-the-npu-path-works)): one
design runs up to 4 tokens per dispatch through every layer and the screened LM head, the experts routed on the
cores. On the NPU the residual's streams live in DDR as fp32 state. Each mixer runs three phases: a down projection
over the 8 columns, an up projection with the mix into the block's input, and after the block the combine that writes
its output back into the streams (`decode/hc.py`). The n-gram table is never loaded: each token's 16 rows are read from
the file and decoded on the host (`artlite/engram.py`). The projections and the convolution run in the decode
step. So does QSA: each attention layer pools its blocks' keys into records in DDR, and past 2051 positions the
helper cores score every block against the step's index queries and keep each query's top 512; each attention core
then streams only the cache groups of its range that hold a block one of the step's tokens selected, and masks the
blocks a query did not select (`decode/qsa.py`, `decode/qsa_gather.py`).

A prompt's chunks (up to 4096 tokens) run the same layers, layer by layer over sub-chunks of 256 tokens
(`models/qwen35/prefill_hc.py`, `artlite/prefill/hc/`): the streams in bf16, each mixer as a down GEMM summed over the
columns, an up GEMM over the whole chunk and the mix, the Engram's projections and convolution, and QSA's pooled keys,
so that the decode steps after the prompt continue from the caches, states and records the chunks leave. Past 2051
positions a chunk also selects: per attention layer it scores every query against every block before the chunk's end,
keeps each query's top 512 as bits, and the flash attention skips the cache groups that none of a core's queries
selected and masks the rest (`artlite/prefill/qsa.py`). A chunk's tokens stay within one window of 4096 positions (its
masks' unit), so a prompt after a cached prefix may take a short chunk up to the next window.

It runs one sequence (`artlite-server -np N` serves one request at a time). `-c` goes up to the model's 1048576
positions: each position takes 14.4 KB of buffers (11.6 KB of KV cache, 2 KB of QSA's chunk scores; 15 GB at 1M)
beside the RAM below. With the DFlash2 drafter, a 295023-token prompt (`-c 300000`) takes 578 s (511 tokens/s) and a
step after it 64.1 ms, in 30.7 GB of RAM; a 1046023-token prompt (`-c 1048576`) takes 5457 s (192 tokens/s) and a step
155.5 ms, in 41.8 GB.

## Drafting

Qwen4 drafts with its DFlash2 drafter where unsloth's file is in the models directory
(`MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf`, 0.24 GB), after images too, else (or with `--spec-type draft-mtp`, or for a
file of experts under 4 bits per weight: [model files](#model-files)) with its MTP block; how the drafts are checked and kept: [qwen35](qwen35.md#multi-token-prediction-qwen38-27b-qwen36-27b-qwen35-9b-qwen36-35b-a3b-occamy-10).

The MTP block (layer 40 of unsloth's file, Q5_K: 0.59 GB; `qwen35/draft.py`): its eh projection of each of the four
residual streams, its hyper-connection mixers around an attention layer with its own QSA indexer and around an MoE
layer, and the head's mixer before the model's head plane. Its row at a position takes that position's token and the
model's streams before the head's mixer at the position before; a prompt chunk writes its records too
(`qwen35/prefill_hc.py`). A draft takes 3.5 ms at 1K, 4.2 ms at 32K. Qwen4's steps of several tokens give the numbers
of steps of one (its mixers sum their columns in a fixed order, QSA's gather reads whole cache groups of each core's
range), so its greedy text is the same with drafts or without.

The DFlash2 drafter's block is causal, of 8 positions (the round's token and 7 drafts), with 2 KV heads of 8 query
heads; its cache takes the attention mixers' outputs (the attention blocks' inputs) at layers 20, 24, 28, 32 and 36 of
the last 2048 positions, from each step and prompt chunk, and its head is the first rows of the model's screened
head's plane, as Qwen3.8's ([qwen35](qwen35.md#multi-token-prediction-qwen38-27b-qwen36-27b-qwen35-9b-qwen36-35b-a3b-occamy-10)),
or of the head itself where its type has no plane (Q4_0).
The model then runs its design of 8 slots, whose attention and QSA run each step in sub-steps of up to 4 tokens (so no
sibling branches, which need a branch slot computed as a step of one): a step of 1 .. 8 tokens takes 48.3 / 56.8 / 61.7
/ 67.3 / 76.0 / 80.4 / 85.4 / 89.0 ms at up to 1K (the design of 4's step of one: 46.7). The block takes 6.2 ms, and 6.8
at 32K: its design and the model's take turns in one hardware context (`artlite/swap.py`), at ~0.3 ms a round. A round
verifies as many of the 7 drafts as pay at those times.

Which drafter is faster depends on the text. On 21 answers of 128 tokens (chats, code, SQL, JSON, a translation,
summaries, both drafters on the same tokens) DFlash2 decodes 41.1 tokens/s in the geometric mean, the MTP block 36.6:

| text | DFlash2 | MTP block | tokens a round, DFlash2 / MTP |
|---|---|---|---|
| a math question | 71.8 tokens/s | 46.9 | 6.3 / 3.6 |
| planets as JSON | 68.2 | 47.5 | 6.0 / 3.7 |
| a word problem | 58.7 | 42.1 | 5.1 / 3.2 |
| a Python class with tests | 55.1 | 42.7 | 4.7 / 3.3 |
| summaries of five essays (geometric mean) | 33.6 | 32.4 | 2.5 / 2.3 |
| a letter | 33.9 | 36.4 | 2.4 / 2.5 |
| an essay's continuation | 27.1 | 31.8 | 1.8 / 2.0 |
| a story | 25.8 | 27.7 | 1.8 / 1.8 |

On free prose both keep about as many tokens a round, and the 8-slot design's step of one token and the block cost the
difference. After 32K tokens they are level on the chart's summary (28.6 against 28.3).

A load builds the step programs of 1 .. 8 tokens that its positions ask for (154, against 129 of the model and its MTP
block) in 3 s; `artlite-server` builds them after it is ready, while no request runs: with `--moe-slots 128` and the
model's files in the file cache it answers 8 - 9 s after its start. A prompt cache's checkpoints hold its records (a
checkpoint of the model and the drafter: 118 MB). The greedy text is that of the 8-slot design's steps of one, which can
take another token than the design of 4 at a near tie (its x as single bfp16 rows, the design of 4's as bfp16 hi + lo).

Either drafter also takes draft tokens from the prompt where the text repeats it, as every qwen35 model does
([artlite-cli](../cli.md#text)).

## Images

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/charts/qwen4-image-dark.svg">
  <img alt="Seconds from an image question to the first token on Qwen4 35B-A3B, for a photo at 720p, 1080p, 2K and 4K: Artlite and FastFlowLM" src="../images/charts/qwen4-image.svg">
</picture>

With its mmproj (`--mmproj`, unsloth's `mmproj-BF16.gguf`) Qwen4 takes images through the Qwen3-VL vision encoder
([qwen35](qwen35.md#images-qwen35--36--38-qwen4)); an image's tokens enter the n-gram hash as its image token, as in
llama.cpp. [Videos](qwen35.md#videos-qwen35--36--38-qwen4) go the same way. artlite-server's
[router mode](../server.md#several-models-router-mode) pairs the mmproj by itself.
After an image DFlash2 is ahead of the MTP block on structured answers (an invoice as a Markdown table: 54 against 43
tokens/s) and behind it on descriptions (26 against 32), as after text.
An image of more than 4096 tokens is resized under that bound first: through artlite-server a question
about a 4K frame gets its first token after 6.73 s (resized to 2720 x 1536), and after 19.0 s at its own size (8160
tokens: `--image-max-tokens 8160` or more); smaller photos: [below](#speed-and-accuracy-strix-halo).

## Less memory

`--moe-slots N` keeps N experts per layer (of 256) in the weights on the NPU, in slots that the layers share, and packs
the others from the model file when a token routes to them ([artlite-cli](../cli.md#text)); without it, the slots fit
the free memory where it does not hold all the experts. Every routed expert runs, so the text is the one with all
experts in memory. FastFlowLM serves smaller machines with a separate package of the model (`qwen4-lowmem:35b-a3b`, a
38.4 GB download whose routed experts are another quantization, GSQ-RCO IQ3_XXS, run on the CPU; by its figures on
Strix Halo, decode 15.1 tokens/s at 1K and 14.2 at 32K, prefill 389-414 tokens/s, no drafter). Artlite runs the GGUF
files above, with either drafter: in a cgroup of 16 GiB (below) it decodes as fast without a drafter and prefills 8K to
64K prompts 2.6-3.4x as fast.

UD-IQ4_XS at 128 of 256 slots: 11.5 GB of weights instead of 20.1; loaded, the process holds 14.5 GB instead of 22.8 for
a 1K prompt and 15.9 instead of 25.4 for a 32K one (a prompt adds the file pages it reads: reclaimable); decode 20.7
tokens/s at 1K instead of 21.3 and 19.9 at 32K instead of 20.2. Prompts take about as long as with all experts in memory
(1K: 0.80 s; 8K: 5.0 s instead of 4.8; 32K: 22.4 s instead of 22.1); the first prompt after loading also fills the slots
(1K: 1.0 s). With a drafter: 29.5 tokens/s at 1K with the MTP block instead of 30.9, 26.4 with the DFlash2 drafter
instead of 27.2 (either: 15.3 to 15.6 GB instead of 23.8 to 24.5). Over the 21 answers of [drafting](#drafting) the
slots cost 8% with either: 37.9 tokens/s with DFlash2, 33.8 with MTP.

In a cgroup of 16 GiB with the model file not cached (the slots fitted, essay prompts, 256 greedy tokens):

| drafter | slots at 1K / 32K / 64K | decode tokens/s at 1K / 32K / 64K |
|---|---|---|
| DFlash2 (`auto`) | 129 / 119 / 110 | 16.3 / 14.5 / 11.2 |
| its MTP block (`--spec-type draft-mtp`) | 132 / 124 / 117 | 17.0 / 14.9 / 14.4 |
| none (`--spec-type none`) | 140 / 133 / 126 | 15.4 / 14.4 / 14.3 |

On chat prompts DFlash2 decodes 22-28 tokens/s there, MTP 18-21. On long prose MTP is the faster one: the misses are
disk reads, so the memory DFlash2 holds (1.1 GB at 64K, 16 slots) and its design's slower steps of one token cost more
than its drafts give. A prompt of 8K tokens takes 6.0 s, 32K 26.7 s and 64K 61.0 s without a drafter (1.06-1.1x as long
as with all experts in memory; with a drafter 27.2-27.5 s and 62.3-62.4 s), 1K 2.1 s (4.3-4.6 s as the first prompt,
which also fills the slots). The process holds 15.6-16.1 GB loaded. Where the file cache can keep the experts that no
slot holds (a machine of 32 GB running the pool of a 16 GB one: 28 GB available), a decode step's misses and a prompt
of fewer than 320 tokens go through it and the decode gains as a session goes on (32K: 15.6 tokens/s over a 584-token
reply; 64K: 14.95).

## Speed and accuracy (Strix Halo)

Against FastFlowLM 1.0.16 on the same NPU, with its own package of the model (`qwen4:35b-a3b`, with its DFlash2 drafter
`qwen4-dflash2:35b-a3b`; [methodology](../methodology.md)):

| | Artlite, UD-IQ4_XS | FastFlowLM, q4nx |
|---|---|---|
| first token after 1K / 8K / 32K / 64K tokens | 0.80 / 4.83 / 22.1 / 52.6 s | 1.47 / 10.6 / 46.0 / 96.4 s |
| generation after 1K / 32K tokens, no drafter | 21.3 / 20.2 tokens/s | 14.6 / 13.6 |
| with the DFlash2 drafter | 27.2 / 28.6 | 24.0 / 22.8 |
| with the MTP block | 30.9 / 28.3 | (no MTP head) |
| first token with a 720p / 1080p / 2K / 4K photo at its own size | 1.34 / 2.80 / 5.58 / 19.0 s | 2.90 / 6.24 / 13.0 / 41.9 s |

A drafter's gain depends on the text: each runtime generated its own requests' replies on the same essays (Artlite's a
summary, FastFlowLM's a recalled code and a summary). By default FastFlowLM resizes an image to a height of 720 first
(2.9 s for each of the four photos), Artlite only past 4096 tokens ([images](#images)).

Accuracy is measured against llama.cpp's serial run (one token per graph), on the same text:

- after 1024 tokens of the essays, the decode's KL is 0.041, where llama.cpp's own batched run differs from the
  serial one by 0.033 (the NPU's prompt in steps of one token and in steps of four give the same numbers);
- teacher-forced through llama.cpp's replies to 5 chat prompts, the KL is 0.031 (llama.cpp's batched-prompt path:
  0.022), and the NPU's next token is llama.cpp's at 97.5% of the positions whose two best candidates are not a near tie
  (that path: 98.3%);
- teacher-forced through llama.cpp's reply to a 2597-token prompt (QSA selects from position 2051 on), the KL from
  llama.cpp's serial run on its Vulkan backend (the iGPU) is 0.038, where llama.cpp's two CPU paths differ by 0.041;
  from its CPU serial run it is 0.069, where the Vulkan run is 0.073 from it (the CPU rounds the activations to 8
  bits, the Vulkan backend and the NPU do not).

The model is chaotic: llama.cpp's own two paths give different greedy texts within the first 11 tokens of every reply,
so the NPU's greedy text matches llama.cpp's only up to the first near tie.

Design: the module docstrings of `src/artlite/decode/hc.py`, `decode/qsa.py`, `prefill/hc/`, `artlite/engram.py` and
`src/models/qwen35/`.
