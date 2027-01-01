# gpt-oss-20b

OpenAI's open-weight reasoning model: 24 layers, a mixture of 32 experts of which each token runs 4 (21B parameters,
3.6B active), trained with its experts in MXFP4, 4 bits a weight. The published files keep those experts as they are, so
a file's name says only how its attention and embeddings are quantized. Running it: [artlite-cli](../cli.md),
[artlite-server](../server.md).

```
artlite-cli -m unsloth/gpt-oss-20b-GGUF/gpt-oss-20b-Q4_K_M.gguf -p "Why is the sky blue?" --reasoning-effort low
artlite-server -m unsloth/gpt-oss-20b-GGUF/gpt-oss-20b-Q4_K_M.gguf -c 65536
```

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/charts/gpt-oss-20b-dark.svg">
  <img alt="gpt-oss-20b: decode and prefill speed in tokens/s after a 1k- and a 32k-token prompt" src="../images/charts/gpt-oss-20b.svg">
</picture>

How it is measured: [Benchmark methodology](../methodology.md).

## Model files

```
$ARTLITE_MODELS_DIR/unsloth/gpt-oss-20b-GGUF/   unsloth/gpt-oss-20b-GGUF
    gpt-oss-20b-Q4_K_M.gguf                     (11.6 GB)
```

unsloth's Q4_0, Q4_1, Q4_K_S, Q5_K_S, Q5_K_M, Q6_K, Q8_0, UD-Q4_K_XL, UD-Q6_K_XL and UD-Q8_K_XL and ggml-org's MXFP4
load too: a file's queries, keys and values must be Q4_0, Q4_1, Q5_0, Q5_1 or Q8_0, its experts MXFP4. Refused as they
load, with a message that names the type: unsloth's Q2_K, Q2_K_L, Q3_K_S, Q3_K_M and F16 (other types there). They offer
little: the experts, most of every file, are the same MXFP4 values in all of them, so the smaller files save at most 0.2
GB over Q4_K_M. Avoid unsloth's Q4_1: it loads, but the file is damaged, and its answers run into loops in llama.cpp too.
The models directory: [Installation](../install.md#models-directory).

## Thinking and tools

The model always writes a thought first. `--reasoning-effort` (`low`, `medium`, `high`; the template's default is
`medium`) sets how much, in [artlite-cli](../cli.md) and as a request's `reasoning_effort` in
[artlite-server](../server.md) (Responses' `reasoning.effort`, Anthropic's `output_config.effort`): `none` and `minimal`
are its `low`, levels above `high` its `high`. A thought's length in tokens is not fixed by a level; a request's
`reasoning_budget_tokens` or `--reasoning-budget` cuts it.

A turn is a list of messages in OpenAI's harmony format, each with a channel: `analysis` (the thought), `commentary`
(tool calls, and text before them) and `final` (the answer). artlite-server reads them as llama-server does: the thought
comes back as `reasoning_content`, the answer as `content`, a call (`to=functions.NAME`, its arguments as JSON) in
`tool_calls`. A grammar holds the whole turn: with tools, a call names one of the request's functions and its arguments
follow that function's schema; a response format (a JSON schema, a grammar) binds the final message, after the thought.
The prompt keeps the earlier thoughts of a running tool loop alone, as the model was trained: a finished turn's are
dropped.

The template takes one system or developer message, at the start: leading ones are joined, later ones become user
messages. It writes one call per message: several calls of an answer become a message each, followed by its result.

## How the NPU path works

Paths below are under `src/models/gpt_oss/` and `src/artlite/` (what the models share). The model is one design,
compiled once: the decode overlay of 4 token slots (`artlite.decode`) with the attention cores of Llama, Qwen3, Flint
and MiniCPM5 (`decode/attn.py`) and the MoE layers of Flint, MiniCPM5 and Qwen3.6 35B-A3B (`artlite.moe`).

- A dispatch runs up to 4 token slots through every layer and the LM head, streaming the weights once for all of them
  (`overlay.py`, `GptOssOverlay`): the projections on each column's main and helper cores, the attention on dedicated
  cores, a column per KV head with its 8 query heads. Each layer's router runs on the helper cores, which pick the 4
  experts with the largest logits and push their weights themselves, so the host never sees the routing.
- Half of the layers attend to the last 128 positions, the others to all. Every query head has a sink: a learned score
  in its softmax that has no value, so a head can attend to nothing. The projections and the experts have a bias per
  output, which lies in the free bytes of the weight tiles.
- The experts' MXFP4 weights stay in their format to the cores. A weight is a small integer times a power of two: the
  prefill's kernels put the integer in a block-float value's mantissa and the power in its exponent, without rounding.
- The hidden size (2880) does not divide into the tiles' 1024 columns, so it is padded to 3072. The padding columns of
  the weights hold the biases a second time, for the prefill, whose inputs are ones there.
- The LM head (Q8_0 or Q6_K; 0.62 GB as Q8_0, a quarter of what a step would stream) is screened
  (`artlite/decode/screen.py`): the NPU reads the upper part of each row, about half of a Q8_0 head, and the host
  computes the logits that can be among the largest exactly from the file's rows (how:
  [Qwen3.5](qwen35.md#how-the-npu-path-works)). `ARTLITE_LM_SCREEN=0` reads the whole head on the NPU.
- The prompt runs on a prefill (`prefill.py`, `GptOssPrefill`): chunks of up to 8192 tokens as matrix products on the
  same weights, the attention a cache group of 128 positions at a time, and per layer the router, the host's routing of
  the chunk's tokens and the experts' work lists, writing the caches the decode continues from.

Memory: the weights the NPU streams are re-laid-out into device buffers at load, in memory, at their quantization's
size: 12.3 GB; nothing is written to disk. A decode step of one token streams 0.80 GB of dense weights and the 4 experts
of each layer, 2.2 GB in all. The KV caches take 41.5 KB per position (K as hi + lo blocks); past 16384 positions of
capacity the sliding-window layers' caches are rings of 16384 positions (0.35 GB) and the full layers' take 20.7 KB per
position: 1.0 GB at 32K, 1.7 GB at 64K, 3.1 GB at 128K. RAM in all: 13.7 GB at a 4K context, 17.2 GB at 128K; up to 5 GB
more while it loads. With the rings a conversation goes back only to a checkpoint (artlite-server takes them: 11.5 MB
each).

## Several requests at a time

`artlite-server -np N` (up to 4): the NPU holds N sequences' KV caches, and a decode step's slots are tokens of the
requests that generate (`models/lanes.py`). The dense weights stream once for all of them, and a layer runs the union of
their experts: a step of 2 / 3 / 4 requests takes 1.38x / 1.58x / 1.78x a step of one, so 2 and 4 requests get 1.3x and
1.8x one request's tokens per second in all: [artlite-server](../server.md#several-requests-at-a-time). There is no
drafter model; a step's free slots take draft tokens from the context, where the text repeats a part of it (code
rewritten with one change: 44.6 tokens per second instead of 23.9).

## Speed and accuracy (Strix Halo)

| | 1K | 8K | 32K | 64K |
|---|---|---|---|---|
| time to the first token (`artlite-bench`, random tokens) | 0.59 s | 4.31 s | 25.3 s | 76.2 s |
| generation (greedy, 256 tokens, essay summary) | 24.3 tokens/s | | 17.6 tokens/s | |

Accuracy against llama.cpp's decode of the same file on the CPU, over the first 128 tokens of 12 essays:

| | |
|---|---|
| teacher-forced decode steps | KL 0.015 |
| through the prefill | KL 0.029 |
| llama.cpp's own prompt graph | KL 0.011 |

The decode is about as close to llama.cpp as llama.cpp's two paths are to each other. The prefill rounds more, in many
places of about the same size: weights and inputs as blocks of 8-bit mantissas, partial sums in bf16. Of 40 short
questions (arithmetic, dates, counting), answered greedily, llama.cpp gets 36 right and the NPU 35: the same four wrong
in both, and one more on the NPU, where two next tokens were almost equally likely.

llama.cpp rounds the activations to 8 bits itself. Against a float32 run of the same file (128 tokens of 6 essays), KL:

| | NPU decode | NPU prefill | llama.cpp decode | llama.cpp prompt |
|---|---|---|---|---|
| Q4_K_M | 0.005 | 0.019 | 0.014 | 0.012 |
| Q5_K_M | 0.016 | 0.023 | 0.027 | 0.026 |
| Q4_0 | 0.006 | 0.011 | 0.010 | 0.011 |

At temperature 0 a thought can repeat itself until the token limit, in llama.cpp too: the model is made for temperature
1, its default here.

Design: the module docstrings of `src/models/gpt_oss/`, `src/artlite/decode/{attn,route}.py`, `src/artlite/moe/` and
`src/artlite/prefill/flash_moe.py`.
