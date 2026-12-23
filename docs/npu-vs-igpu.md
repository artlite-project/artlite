# Where the NPU fits

In a Ryzen AI processor the CPU, the iGPU and the NPU share one memory bus and one power budget. Which work should
run on the NPU rather than the iGPU is what this page measures.
The measurements are on a Ryzen AI Max+ 395 (Strix Halo: 256-bit LPDDR5X-8000, 256 GB/s; Radeon 8060S iGPU), NPU
power mode `default`. The figure's energy is the SoC's, above idle.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/charts/npu-vs-igpu-dark.svg">
  <img alt="For thirteen workloads how many times faster the NPU or the iGPU is, and how many times less energy the NPU takes: the iGPU leads on text generation, speech to text and the shortest decision, the NPU on prompts, batches, embeddings, reranking and pictures, with 1.4 to 13 times less energy on all of them" src="images/charts/npu-vs-igpu.svg">
</picture>

## Memory bandwidth

On Strix Halo all of the NPU's DRAM traffic goes through one 32-byte-per-cycle port to the SoC's Infinity Fabric,
clocked by the AI Engine array: ~57 GB/s at 1.81 GHz, for reads and for writes alike. One shim DMA channel streams
13.8 GB/s, one shim column 27 GB/s, and four channels fill the port: no kernel, data layout or DMA setting gets past
it. Its rate follows the array clock, so the NPU's power modes scale it (`balanced`: ~38 GB/s, `powersaver`: ~23
GB/s). The port is Strix Halo's, not the array's. A Krackan Point laptop's NPU (Ryzen AI 7 350, 128-bit LPDDR5X-7500,
~120 GB/s) reads 97.8 GB/s and writes 87.2: 81% of its bus and 1.7x Strix Halo's NPU. It is the same 8-column array at
the same 1.81 GHz, with the same rates per DMA channel and per shim. Its decode reads 64-70 GB/s so far (Qwen3.8 27B:
4.2 tokens/s), ~70% of that, where Strix Halo's decode reaches 95-97% of its port. Two causes are likely: each
column streams its weights through one of its shim's two channels, and for K-quant weights the cores' work per tile
comes next. `artlite-probe` measures a machine's clock and rates ([both machines' numbers](probe.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/charts/bandwidth-dark.svg">
  <img alt="DRAM read rates in GB/s against the bus's peak. Strix Halo, 256: NPU 56.5, CPU 120.1, iGPU 243.6, NPU and iGPU together 40.9 + 198.4. Krackan Point, 120: NPU 97.8. Strix Point, 90: NPU 53.2" src="images/charts/bandwidth.svg">
</picture>

The NPU reads on all 16 shim channels, the iGPU in a Vulkan compute shader, the CPU on its 16 cores (each CCD's link
carries 64 GB/s). A Strix Point laptop's NPU (Ryzen AI 9 HX PRO 370, two DDR5-5600 SO-DIMMs, Windows 11) reads 59% of
its bus. Any mix of the NPU with the iGPU stops at 236-240 GB/s, about what the iGPU reads alone, and the iGPU wins
the arbitration (the CPU keeps a quarter of its solo rate beside it).

## Decode and prefill

Qwen3.5 9B, Qwen3.6 27B and Qwen3.6 35B-A3B, all Q4_K_M; Artlite's decode at one token per step, against llama.cpp's
Vulkan backend (`llama-bench -ngl 99`) on the same files:

| | NPU (Artlite) | iGPU (llama.cpp Vulkan) |
|---|---|---|
| 9B decode | 11.6 tokens/s | 37.7 tokens/s |
| 27B decode | 3.53 tokens/s | 12.6 tokens/s |
| read rate in decode | 52.5-53.3 GB/s | 190-199 GB/s |
| 9B prefill, 2048 tokens | 1466 tokens/s | 972 tokens/s |
| 35B-A3B prefill, 8192 tokens | 1848 tokens/s | 993 tokens/s |

Energy per token, from one session in which the 9B decoded at 10.5 tokens/s on the NPU and 38.0 on the iGPU, the
35B-A3B at 23.8 and 69.7. The SoC's is its socket power above idle, plugged in. The whole laptop's is the battery's
discharge rate with the display on, its ~12 W of idle power included:

| | SoC above idle, NPU / iGPU | whole laptop, NPU / iGPU |
|---|---|---|
| 9B decode | 0.96 / 1.31 J | 3.74 / 2.43 J |
| 35B-A3B decode | 0.56 / 0.64 J | 1.64 / 1.19 J |
| 9B prefill, 2048 tokens | 16 / 46 mJ | |
| 35B-A3B prefill, 8192 tokens | 11 / 42 mJ | 27 / 83 mJ |

- **Decode** reads every weight once per token, so each device decodes at its own read limit: the read rates differ
  3.6-3.7x, the tokens/s 3.2-3.6x (of a Q6_K LM head Artlite's NPU reads two fifths, and the host the few rows that
  can hold the largest logits: [Qwen3.5](models/qwen35.md#how-the-npu-path-works)). Artlite's decode is close to the
  NPU's limit already: what remains is more tokens
  per weight pass (a step of 4 tokens costs ~3-8% more than a step of one, Qwen3.8 27B's step of 8 tokens 4-7%: the draft
  tokens Artlite's generation takes from a drafter or from the context; Qwen3.8 27B with its DFlash2 drafter: 8.6 tokens/s
  after a 1K-token essay prompt and 23.5 on code instead of 3.5) and fewer bytes per token (MoE, lower-bit weights).
- **Prefill** is compute-bound: the NPU is 1.5x (9B) and 1.9x (35B-A3B) faster than llama.cpp. On battery the iGPU
  prefills 6-17% slower, and the NPU keeps its speed. Engines tuned for this iGPU go further:
  [a gufo fork](https://github.com/mikealanni/gufo) publishes GPU-only rates at 8192-token prompts of 1.4x Artlite's
  on Qwen3.8 27B (629 vs 436 tokens/s) and 1.5x on Qwen3.6 35B-A3B (2862 vs 1888; UD-Q4_K_XL files).
- **Energy.** The NPU draws 10-24 W above idle, the iGPU 42-50 W. Prefill takes 2.9-3.8x less energy on the NPU.
  Decode takes 1.1-1.4x less while only the SoC above idle counts, but it lasts 2.9-3.6x longer on the NPU, and the
  rest of the laptop draws power for all of that time: for the whole laptop the iGPU's decode takes 1.4-1.5x less.
- **Agents** are decode-bound once a prompt cache keeps their conversations: in recorded sessions of Claude Code,
  Codex and opencode on Qwen3.6 35B-A3B, the turns read 5.5 new prompt tokens per generated token, and 70% of the
  generated tokens were thoughts. From both devices' measured rates (llama.cpp's Vulkan backend on the iGPU), the iGPU
  would finish those sessions ~1.7x sooner on Strix Halo (the NPU prefills the sessions' prompts 2.3x faster and
  decodes 2.3x slower); at a Krackan Point's rates (Gemma 4 E4B's, an estimate) the two finish about together, the
  NPU ~1.3x sooner without the thoughts. On Strix Halo the NPU's case for agents is the free iGPU. The energy is
  about even: a generated token with its 5.5 prompt tokens takes the whole laptop 1.79 J on the NPU and 1.65 J on
  the iGPU (an estimate from the table above).
- **Both decoding at once** reach ~204 GB/s in total, 7% above the iGPU alone: they compete for the bus.
- **Smaller platforms.** Strix Point and Krackan Point have a 128-bit bus (~90 GB/s with DDR5-5600, ~120 with
  LPDDR5X-7500). On a Krackan Point laptop
  (Ryzen AI 7 350, LPDDR5X-7500, Radeon 860M) llama.cpp's Vulkan decode leads Artlite's by 1.44x (Llama 3.2 1B
  Q4_K_M: 113.5 vs 78.7 tokens/s), 1.25x (Gemma 4 E4B Q4_0: 29.3 vs 23.4) and 1.36x (Qwen3.8 27B Q4_K_M: 5.77 vs
  4.24), plugged in and on battery alike: that laptop's iGPU holds its clocks on battery. On Qwen3.6 35B-A3B Q4_K_M
  it leads by 1.34x (34.1 vs 25.4 tokens/s), by 1.12x with the NPU's MTP drafter (30.4). Prefill goes the other way,
  1.6-5x faster on the NPU.

Prefill on that Krackan Point laptop, prompts of 1024 / 4096 tokens, in tokens/s:

| | NPU (Artlite) | iGPU (llama.cpp Vulkan) | NPU / iGPU |
|---|---|---|---|
| Llama 3.2 1B Q4_K_M | 4177 / 4616 | 2034 / 1860 | 2.1x / 2.5x |
| Gemma 4 E4B Q4_0 | 2629 / 2999 | 613 / 587 | 4.3x / 5.1x |
| Qwen3.8 27B Q4_K_M | 298 / 320 | 91 / 89 | 3.3x / 3.6x |
| Qwen3.6 35B-A3B Q4_K_M | 695 / 1235 | 442 / 430 | 1.6x / 2.9x |

The NPU ran unpaced there. With its prefill GEMMs paced, the 1B reads a 1024-token prompt at ~7900-8100 tokens/s on
such a laptop ([PROCHOT](probe.md#prochot)).

## A small hybrid model's prompts: LFM3-1.7B

LFM3-1.7B (QAD-Q4_0: 13 short-convolution layers, 11 attention layers, 1.07 GB of weights) is the case where the NPU is
the faster device for every prompt length: its prefill is compute-bound GEMMs with a small KV cache (6 full-attention
layers). A chat request of an essay prompt and one generated token through each server (`artlite-server` on the NPU,
`llama-server -ngl 99 -fa on` on the iGPU), the same file, each request's text new and uncached, energy above a 10 W
idle (socket power from the SMU):

| prompt tokens | NPU | iGPU | energy a request above idle, NPU / iGPU |
|---|---|---|---|
| 1027 | 204 ms | 231 ms | 3.9 / 12.2 J |
| 8192 | 1.14 s | 1.94 s | 27 / 89 J |
| 32771 | 5.04 s | 10.0 s | 127 / 407 J |

The NPU draws 19-25 W over idle against the iGPU's 41-53 W, and uses ~3.2x less energy per prompt. Generation goes the
other way: 50.0 / 41.5 tokens/s on the NPU after 1K / 32K tokens against the iGPU's 168.8 / 122.5 (`llama-bench`).
Prompt-heavy work on this model (agents' long system prompts and re-read files, long documents) is where the NPU fits.

## A dense model with a drafter: Spark-X2.6

Spark-X2.6 4B and 1.7B (official Q4_K_M) through each server (`artlite-server` on the NPU, `llama-server -ngl 99 -fa on`
on the iGPU, the same files), a chat request of an essay prompt and one generated token, each request new and
uncached, energy above idle (socket power from the SMU; one idle level per model for both devices, the iGPU run's):

| prompt tokens | 4B: NPU / iGPU | energy above idle | 1.7B: NPU / iGPU | energy above idle |
|---|---|---|---|---|
| 1111 | 0.65 / 1.12 s | 8.7 / 27 J | 0.30 / 0.47 s | 4.3 / 12 J |
| 8541 | 4.19 / 10.5 s | 78 / 218 J | 1.76 / 4.0 s | 31 / 92 J |
| 33789 | 20.8 / 52.1 s | 437 / 1168 J | 7.9 / 21.1 s | 135 / 495 J |

The 4B's nine full-attention layers of 16 heads x 256 slow the iGPU's long prompts most (691 tokens/s at 32K in
`llama-bench`, the NPU's prefill 1648). Generation goes the other way without a drafter (4B: 17.3 tokens/s on the NPU
after 1K tokens, 66.8 on the iGPU in `llama-bench`; 1.7B 39.5 and 138), and the model's DSpark drafter closes part of
the gap on the NPU only: its 7-token block and an 8-token verify cost the NPU's step ~35% more than a step of one,
while on the iGPU they cost about as much as three tokens (XHToken's llama.cpp fork with DSpark on Vulkan: 53.1 ->
55.3 tokens/s on six chat prompts, 78.1 on code). On the NPU the 4B with DSpark runs code at 61.6 tokens/s and math at
56.5, prose at 25-30 ([Spark-X](models/spark.md)).

## Prefill-only work: decisions, embeddings, rerank

A decision, an embedding or a rerank score is one forward pass over a prompt and no generated text, so the work is
prefill. Through each server ([artlite-server's](server.md#embeddings-and-rerank) on the NPU, llama-server's Vulkan
build with `-ngl 99` on the iGPU), on the same files, one device at a time, warm, HTTP included, each request's text
new; energy per request above an 18 W idle (socket power from the SMU, idle varying by a few W with the desktop's
other programs):

| file | request | prompt tokens | NPU | iGPU | energy a request, NPU / iGPU (the shortest, the longest prompt) |
|---|---|---|---|---|---|
| vllm-sr d3-lite (0.8B, Q8_0) | a question | 103 / 256 / 1024 | 31 / 37 / 109 ms | 24 / 37 / 168 ms | 0.26 / 1.0 J, 1.4 / 6.2 J |
| | 8 questions about one state | 2315 | 271 ms | 338 ms | 0.56 / 1.4 J a question |
| vllm-sr d3-nano (2B, Q8_0) | a question | 103 / 256 / 1024 | 50 / 57 / 186 ms | 42 / 74 / 315 ms | 0.8 / 1.7 J, 3.2 / 11 J |
| Kev-4B (Q4_K_M) | a question | 32 / 184 / 952 | 83 / 116 / 425 ms | 46 / 145 / 744 ms | 0.4 / 2.0 J, 6.0 / 25 J |
| | 8 questions about one state | 1732 | 265 ms | 1379 ms | 0.48 / 5.8 J a question |
| Decision-2.0-Kai (0.6B, Q8_0) | a question | 79 / 268 / 1036 | 31 / 56 / 159 ms | 17 / 34 / 129 ms | 0.22 / 0.66 J, 2.0 / 4.6 J |
| LiquidAI d1-2B (Q4_0) | a question | 64 / 256 / 1024 | 33 / 49 / 149 ms | 22 / 69 / 298 ms | 0.36 / 0.73 J, 3.3 / 10 J |
| | 8 questions about one state | 482 (one sequence; the iGPU: 1833, each alone) | 84 ms | 490 ms | 0.23 / 1.8 J a question |
| Qwen3-Embedding-0.6B (Q8_0) | a query / a passage | 30 / 433 | 27 / 55 ms | 12 / 51 ms | 0.16 / 0.50 J, 0.72 / 1.9 J |
| | 8 passages a request | 3434 | 11.1K tokens/s | 8.0K tokens/s | 0.72 / 1.9 J a passage |
| Qwen3-Embedding-4B (Q4_K_M) | a query / a passage | 30 / 433 | 74 / 202 ms | 50 / 326 ms | 0.9 / 2.0 J, 4.4 / 11 J |
| | 8 passages a request | 3434 | 2.2K tokens/s | 1.1K tokens/s | 4.0 / 13 J a passage |
| Qwen3-Reranker-0.6B (Q8_0) | 20 pairs of ~510 tokens | 10194 | 26.1 pairs/s | 17.1 pairs/s | 0.60 / 2.5 J a pair |

- **Energy**: the NPU answers with 2-5x less energy above idle (8-12x for several questions about one state), drawing
  5-18 W over idle against the iGPU's 32-45 W, and leaves the GPU free.
- **Latency**: the iGPU answers a single short request sooner (up to ~100 tokens: its fixed cost per request is
  lower); from ~256 tokens on the two are even, and longer prompts, batches and several questions about one state
  (packed into shared prefill chunks on the NPU) go faster on the NPU, up to 6x.
- A decision model with full attention over the whole prompt (vllm-d3, d1) runs a prompt in one chunk of the next size:
  one just past a size pays the next one (d3-lite, 260 tokens: 60 ms, 37 at 256). d1 reads a state's questions in one
  sequence (its runner's way), the state once: 4.4x faster than each question alone on the NPU.

Decisions about pictures (each side with the model's mmproj, its vision encoder on the same device; every request's
picture new; energy a question above a 16.5 W idle, both in one session):

| file | request | NPU | iGPU | energy a question, NPU / iGPU (the smallest, the largest picture) |
|---|---|---|---|---|
| LiquidAI d1-2B (Q4_0) | a question about a 512 x 512 / 1024 x 768 / 1280 x 1280 picture | 86 / 274 / 591 ms | 118 / 385 / 964 ms | 1.5 / 4.2 J, 8.0 / 26 J |
| | 8 questions about a 512 x 512 picture | 126 ms (one sequence) | 1184 ms | 0.29 / 3.8 J |
| vllm-sr d3-lite (Q8_0) | a question about a 512 x 512 / 1024 x 768 / 1280 x 1280 picture | 68 / 216 / 487 ms | 101 / 367 / 990 ms | 0.92 / 2.7 J, 6.1 / 23 J |
| | 8 questions about a 512 x 512 picture | 342 ms | 854 ms | 0.64 / 2.7 J |
| vllm-sr d3-nano (Q8_0) | a question about a 512 x 512 / 1024 x 768 / 1280 x 1280 picture | 104 / 428 / 1071 ms | 241 / 820 / 2242 ms | 2.0 / 6.2 J, 15 / 51 J |
| | 8 questions about a 512 x 512 picture | 561 ms | 2273 ms | 1.3 / 7.1 J |

With a picture the NPU answers 1.4-2.3x sooner than the iGPU at 2.8-3.8x less energy above idle; several questions
about one picture 2.5-9x sooner at 4-13x less.

## Speech: LFM3-Audio

A transcription is mostly decode (the language model writing the text), so the iGPU is ~2x faster (30 s of speech:
1.0 s against 2.2 s) while the NPU takes two thirds of its energy (21 J against 32 J above idle) and a third of the
CPU's. Live transcription is the NPU's case: each 0.96 s of audio keeps it busy ~170 ms (17% of the time) with 4% of
a CPU core, the iGPU and the CPU left free ([LFM3-Audio](models/lfm3.md#lfm3-audio-2b-speech)).
