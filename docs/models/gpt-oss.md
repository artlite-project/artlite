# gpt-oss-20b

OpenAI's open-weight reasoning model: 24 layers, a mixture of 32 experts of which each token runs 4 (21B parameters,
3.6B active), trained with its experts in MXFP4, 4 bits a weight. The published files keep those experts as they are, so a
file's name says only how its attention and embeddings are quantized.

```
artlite-cli -m unsloth/gpt-oss-20b-GGUF/gpt-oss-20b-Q4_K_M.gguf -p "Why is the sky blue?" --reasoning-effort low
```

## Model files

```
$ARTLITE_MODELS_DIR/unsloth/gpt-oss-20b-GGUF/   unsloth/gpt-oss-20b-GGUF
    gpt-oss-20b-Q4_K_M.gguf                     (11.6 GB)
```

unsloth's Q6_K, Q8_0, UD-Q4_K_XL, UD-Q6_K_XL and UD-Q8_K_XL and ggml-org's MXFP4 load too: a file's queries, keys and
values must be Q5_0 or Q8_0. Refused as they load, with a message that names the type: unsloth's Q2_K, Q2_K_L, Q3_K_S,
Q3_K_M, Q4_0, Q4_1, Q4_K_S, Q5_K_S, Q5_K_M and F16 (other types there). They offer little: the experts, most of every
file, are the same MXFP4 values in all of them, so the smaller files save at most 0.2 GB over Q4_K_M. The models
directory: [Installation](../install.md#models-directory).

## Thinking and tools

The model always writes a thought first. `--reasoning-effort` (`low`, `medium`, `high`; the template's default is
`medium`) sets how much, in [artlite-cli](../cli.md) and as a request's `reasoning_effort` in
[artlite-server](../server.md) (Responses' `reasoning.effort`, Anthropic's `output_config.effort`): `none` and `minimal`
are its `low`, levels above `high` its `high`. A thought's length in tokens is not fixed by a level; a request's
`reasoning_budget_tokens` or `--reasoning-budget` cuts it.

A turn is a list of messages in OpenAI's harmony format, each with a channel: `analysis` (the thought), `commentary` (tool
calls, and text before them) and `final` (the answer). artlite-server reads them as llama-server does: the thought comes
back as `reasoning_content`, the answer as `content`, a call (`to=functions.NAME`, its arguments as JSON) in `tool_calls`.
A grammar holds the whole turn: with tools, a call names one of the request's functions and its arguments follow that
function's schema; a response format (a JSON schema, a grammar) binds the final message, after the thought. The prompt
keeps the earlier thoughts of a running tool loop alone, as the model was trained: a finished turn's are dropped.

The template takes one system or developer message, at the start: leading ones are joined, later ones become user
messages. It writes one call per message: several calls of an answer become a message each, followed by its result.

## How the NPU path works

Paths below are under `src/models/gpt_oss/` and `src/artlite/` (what the models share). The model is one design, compiled
once: the decode overlay of 4 token slots (`artlite.decode`) with the attention cores of Llama, Qwen3, Flint and MiniCPM5
(`decode/attn.py`) and the MoE layers of Flint, MiniCPM5 and Qwen3.6 35B-A3B (`artlite.moe`).

- A dispatch runs up to 4 token slots through every layer and the LM head, streaming the weights once for all of them
  (`overlay.py`, `GptOssOverlay`): the projections on each column's main and helper cores, the attention on dedicated
  cores, a column per KV head with its 8 query heads. Each layer's router runs on the helper cores, which pick the 4
  experts with the largest logits and push their weights themselves, so the host never sees the routing.
- Half of the layers attend to the last 128 positions, the others to all. Every query head has a sink: a learned score in
  its softmax that has no value, so a head can attend to nothing. The projections and the experts have a bias per output,
  which lies in the free bytes of the weight tiles.
- The experts' MXFP4 weights stay in their format to the cores. A weight is a small integer times a power of two: the
  prefill's kernels put the integer in a block-float value's mantissa and the power in its exponent, without rounding.
- The hidden size (2880) does not divide into the tiles' 1024 columns, so it is padded to 3072. The padding columns of the
  weights hold the biases a second time, for the prefill, whose inputs are ones there.
- The prompt runs on a prefill (`prefill.py`, `GptOssPrefill`): chunks of up to 8192 tokens as matrix products on the
  same weights, the attention a cache group of 128 positions at a time, and per layer the router, the host's routing of
  the chunk's tokens and the experts' work lists, writing the caches the decode continues from.
