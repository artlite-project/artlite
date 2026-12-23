# MiniCPM5 on the NPU

OpenBMB's MiniCPM5 from a GGUF file: models for tools and agents, with an optional thought, on one vocabulary.

- MiniCPM5-15B-A2.5B (GGUF `minicpm5_moe`): 15B parameters in 28 layers of which ~2.5B run per token, a mixture of 160
  experts with 16 per token beside a shared expert, full attention with an output gate, a context of 512K tokens.
- MiniCPM5-2B and MiniCPM5-1B (GGUF `llama`): dense models of 42 and 24 layers, contexts of 128K tokens.

Running them: [artlite-cli](../cli.md), [artlite-server](../server.md); default sampling: the file's (temperature 1,
top-p 0.95), for the 1B, whose file has none, its model card's (temperature 0.7, with a thought 0.9, top-p 0.95).

```bash
artlite-cli -m openbmb/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf -p "Why is the sky blue?"
artlite-server -m openbmb/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf -c 65536
```

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/charts/minicpm5-15b-a2.5b-dark.svg">
  <img alt="MiniCPM5 15B-A2.5B: decode and prefill speed in tokens/s after a 1k- and a 32k-token prompt, Artlite's and FastFlowLM's" src="../images/charts/minicpm5-15b-a2.5b.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/charts/minicpm5-2b-dark.svg">
  <img alt="MiniCPM5 2B: decode and prefill speed in tokens/s after a 1k- and a 32k-token prompt" src="../images/charts/minicpm5-2b.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/charts/minicpm5-1b-dark.svg">
  <img alt="MiniCPM5 1B: decode and prefill speed in tokens/s after a 1k- and a 32k-token prompt" src="../images/charts/minicpm5-1b.svg">
</picture>

How it is measured: [Benchmark methodology](../methodology.md).

## Model files

```
$ARTLITE_MODELS_DIR/openbmb/MiniCPM5-15B-A2.5B-GGUF/   openbmb/MiniCPM5-15B-A2.5B-GGUF
    MiniCPM5-15B-A2.5B-Q4_K_M.gguf                     (the official files: 9.1 GB,
$ARTLITE_MODELS_DIR/openbmb/MiniCPM5-2B-GGUF/          openbmb/MiniCPM5-2B-GGUF
    MiniCPM5-2B-Q4_K_M.gguf                            1.6 GB,
$ARTLITE_MODELS_DIR/openbmb/MiniCPM5-1B-GGUF/          openbmb/MiniCPM5-1B-GGUF
    MiniCPM5-1B-Q4_K_M.gguf                            0.7 GB)
```

Files of the 1B and 2B load in any format Llama's do ([Llama 3](llama3.md)), other uploaders' too: a `llama` file with
MiniCPM5's vocabulary runs as a MiniCPM5.

In the 15B, the gate and up projections of the experts run as one stream of weights, and so do the shared expert's, so a
file has to give both of a pair the same format in every layer; the formats may differ from layer to layer, and the other
tensors may have others (the down projections any but Q4_1). Most published files load. Checked: openbmb's Q4_K_M and
Q8_0, AtomicChat's AD-Q4_K_M, bartowski's Q4_K_S, Q5_K_S and IQ4_XS, mudler's APEX-I-Compact and APEX-I-Quality,
maternion's Q5_K_M-6.24bpw. Refused for now, with a message that names the layer: files whose quantizer mixed the gate
and up formats (most of bartowski's, Q4_K_M, Q5_K_M and Q6_K among them, and most of maternion's) and files with Q4_1
down projections (mradermacher's i1-Q4_0 and i1-Q4_1). OpenBMB's `-LCO` files (experts packed for a fork of llama.cpp)
and its DSpark drafter are not supported. The models directory: [Installation](../install.md#models-directory).

## Thinking and tools

`artlite-cli` gives the model an empty thought unless `--think`; `artlite-server` lets it think when a request asks
(`chat_template_kwargs.enable_thinking`, an effort) or always (`-rea on`). The thought comes back as
`reasoning_content`, and earlier turns keep theirs in the prompt, as the model was trained (`--no-reasoning-preserve`
drops them; the 1B's template keeps the thoughts after the last question alone). Tool calls are XML
(`<function name="F"><param name="K">V</param></function>`), parsed into OpenAI's `tool_calls`; an argument of an
earlier call that is not a string goes back to the model as JSON, as the Hugging Face repository's template writes it
(the file's own writes Python's `True` and `{'a': 1}`). A generation ends at `</s>` or `<|im_end|>`.

## How the NPU path works

Paths below are under `src/models/minicpm5/` and `src/artlite/` (what the models share). The 15B is one design,
compiled once: the decode overlay of 4 token slots (`artlite.decode`) with the attention cores of Gemma, Llama, Qwen3,
LFM3 and Flint (`decode/attn.py`) in MiniCPM5's configuration and the MoE layers of Flint and Qwen3.6 35B-A3B
(`artlite.moe`).

- A dispatch runs up to 4 token slots through every layer and the LM head, streaming the weights once for all of them
  (`overlay.py`, `MiniCPM5Overlay`): the projections on each column's main and helper cores; the attention on dedicated
  cores, four columns per KV head with its 16 query heads, the last of the four multiplying every output value by the
  sigmoid of its gate; each MoE layer's router on the helper cores, which take the 16 experts with the largest sigmoid
  plus bias and push their columns' experts' weights themselves, so the host never sees the routing. A step of 3 or 4
  tokens can need more experts than one chain of reads holds (32): it runs them in two.
- The prompt runs on a prefill (`prefill.py`, `MiniCPM5Prefill`): chunks of up to 4096 tokens as matrix products on the
  same weights, the attention a cache group of 64 positions at a time, and per MoE layer the router, the host's routing
  of the chunk's tokens and the experts' work lists, writing the caches the decode continues from.

The 1B and 2B run on Llama's overlay and prefill ([Llama 3](llama3.md#on-the-npu)) with the 15B's attention: two KV
heads of 8 query heads each, four columns per KV head, in the decode and in the prefill (`dense.py`; the tokenizer,
template and calls of all three: `chat.py`).

Memory: the weights the NPU streams are re-laid-out into device buffers at load, in memory, at their quantization's
size: 9.0 GB for the 15B, 1.3 GB for the 2B, 0.5 GB for the 1B; nothing is written to disk. A decode step of one token
of the 15B streams 0.62 GB of dense weights and the 16 experts of each MoE layer (0.84 GB). Its KV cache takes 16.1 KB
per position (K as one bfp16 block per 8 dims, `--kv-k hilo`: 24.2 KB): 0.5 GB at 32K, 2.1 GB at 128K; 11.3 GB of RAM
in all at a 32K context. The 2B's takes 24.2 KB per position, the 1B's 13.8 KB.

## Drafting and several requests

A step's free slots take draft tokens from the context, where the text repeats a part of it (an edit's old text, a file
rewritten); there is no drafter model. On sessions of coding agents that makes the 15B's generation 1.12x as fast, on
prose it changes nothing. Each slot of its step routes to its own 16 experts, so a step of 2 / 3 / 4 tokens takes
1.33x / 1.72x / 2.0x a step of one, and a draft runs only where its probability pays for that. A step of 4 tokens of the
2B and the 1B takes 1.02x and 1.05x a step of one.

Several requests at a time (`artlite-server -np N`, up to 4): the NPU holds N sequences' KV caches, and a decode step's
slots are tokens of the requests that generate (`models/lanes.py`). 2 and 4 requests get 1.3x and 1.6x one request's
tokens per second in all with the 15B, 1.8x and 2.9x with the 2B, 1.5x and 2.5x with the 1B:
[artlite-server](../server.md#several-requests-at-a-time).

## Speed and accuracy (Strix Halo)

| | 1K | 8K | 32K | 64K | 128K |
|---|---|---|---|---|---|
| 15B: time to the first token (`artlite-bench`, random tokens) | 0.48 s | 3.17 s | 18.4 s | 51.6 s | 163 s |
| 15B: generation (greedy, an essay's summary) | 36.9 tokens/s | 33.9 tokens/s | 27.0 tokens/s | 21.1 tokens/s | |
| 15B on FastFlowLM 1.0.16: time to the first token (an essay) | 1.28 s | 7.73 s | 58.5 s | 191 s | |
| 15B on FastFlowLM 1.0.16: generation | 24.5 tokens/s | 19.6 tokens/s | 11.7 tokens/s | 7.6 tokens/s | |
| 2B: time to the first token | 0.21 s | 1.83 s | 11.5 s | 34.2 s | |
| 2B: generation | 41.3 tokens/s | | 25.8 tokens/s | | |
| 1B: time to the first token | 0.094 s | 0.83 s | 5.65 s | 17.6 s | |
| 1B: generation | 99.6 tokens/s | | 55.8 tokens/s | | |

Against llama.cpp's Vulkan backend on the iGPU (the same 15B file): a prompt runs 1.4x as fast at 1K tokens, 2.3x at 8K
and 2.5x at 32K, with 3.9x less energy above idle; generation runs at 35% / 39% of its speed (106 / 70 tokens/s there
after 1K / 32K tokens), with ~1.5x less.

Accuracy of the 15B against llama.cpp's CPU runs of the same file:

| | |
|---|---|
| teacher-forced decode, six essays | KL 0.0156 (llama.cpp's own prompt graph against its decode: 0.0145) |
| 32 essays of 512 tokens through the prefill | KL 0.0214 |
| the file's first three layers against exact fp32 arithmetic, 96 tokens of an essay | KL 0.0008 (llama.cpp's CPU run, whose matrix products round the activations to 8 bits: 0.0125) |

An MoE model's routing turns tiny rounding differences into another expert set for some tokens, so its KL against any
other implementation stays near llama.cpp's own.

The dense models against exact fp32 arithmetic on the same file, 128 tokens after 4800 tokens of an essay: KL 0.0030 for
the 1B and 0.0027 for the 2B (llama.cpp's CPU runs over 256 tokens of an essay: 0.0056 and 0.0044).

Design: the module docstrings of `src/models/minicpm5/`, `src/artlite/decode/{attn,route}.py`, `src/artlite/moe/` and
`src/artlite/prefill/flash_moe.py`.
