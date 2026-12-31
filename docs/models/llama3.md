# Llama 3 on the NPU

Llama-3.2-1B-Instruct, Llama-3.2-3B-Instruct and Llama-3.1-8B-Instruct (the shapes and the llama3 RoPE scaling come from
the GGUF file's metadata), GGUF files of Q4_K_M / Q4_K_S, Q5_K_M, Q6_K, Q4_0, Q4_1, Q5_0, Q5_1, Q3_K_M / Q3_K_L, Q2_K
and BF16 weights (BF16 tensors as bfp16 tiles). Running them: [artlite-cli](../cli.md).

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/charts/llama-3.2-1b-instruct-dark.svg">
  <img alt="Llama 3.2 1B: decode and prefill speed in tokens/s after a 1k- and a 32k-token prompt, a bar per file, FastFlowLM's and OpenFlowLM's under the comparable file" src="../images/charts/llama-3.2-1b-instruct.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/charts/llama-3.2-3b-instruct-dark.svg">
  <img alt="Llama 3.2 3B: decode and prefill speed in tokens/s after a 1k- and a 32k-token prompt, a bar per file, FastFlowLM's and OpenFlowLM's under the comparable file" src="../images/charts/llama-3.2-3b-instruct.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/charts/llama-3.1-8b-instruct-dark.svg">
  <img alt="Llama 3.1 8B: decode and prefill speed in tokens/s after a 1k- and a 32k-token prompt, a bar per file, FastFlowLM's and OpenFlowLM's under the comparable file" src="../images/charts/llama-3.1-8b-instruct.svg">
</picture>

FastFlowLM's bar beside Llama 3.1 8B is DeepSeek R1 Distill Llama 8B, a model of the same shapes. How the speeds are
measured: [Benchmark methodology](../methodology.md).

## Model files

```
$ARTLITE_MODELS_DIR/lmstudio-community/
  Llama-3.2-1B-Instruct-GGUF/     unsloth/Llama-3.2-1B-Instruct-GGUF
    Llama-3.2-1B-Instruct-Q4_K_M.gguf, ...
  Llama-3.2-1B-Instruct/          unsloth/Llama-3.2-1B-Instruct (= meta-llama, ungated; optional)
    tokenizer.json                (tests/llama/test_tokenizer.py compares the GGUF vocabulary's ids with it)
  Llama-3.2-3B-Instruct-GGUF/     unsloth/Llama-3.2-3B-Instruct-GGUF
    Llama-3.2-3B-Instruct-Q4_K_M.gguf, ...
  Meta-Llama-3.1-8B-Instruct-GGUF/  lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF
    Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
```

The models directory: [Installation](../install.md#models-directory). Other uploaders' quantizations work the same
way (`bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/...-Q4_K_S.gguf`,
`MaziyarPanahi/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct.Q5_K_M.gguf`).

```bash
uvx --from huggingface_hub hf download unsloth/Llama-3.2-1B-Instruct-GGUF Llama-3.2-1B-Instruct-Q4_K_M.gguf \
    --local-dir ~/.artlite/models/lmstudio-community/Llama-3.2-1B-Instruct-GGUF
```

The tokenizer (gigatoken) is the GGUF file's own vocabulary, and the chat template is the GGUF file's.

## On the NPU

- Decode runs on the shared decode overlay (`models.llama.overlay`), up to 4 tokens per dispatch (a generation's:
  the next one and draft tokens from the prompt, `models/drafts.py`). The
  weights are re-laid-out at load into a device buffer at their quantization's size; nothing is written to disk.
- A Q6_K LM head (these files' `token_embd` / `output`: 9 - 27% of what a token streams) is screened
  (`artlite/decode/screen.py`): the NPU reads its scales and the top 2 bits of its codes, the host computes the logits
  that can be among the largest exactly from the file's rows (how: [Qwen3.5](qwen35.md#how-the-npu-path-works)).
  `ARTLITE_LM_SCREEN=0` reads the whole head on the NPU.
- Prompts run through the prefill (`models.llama.prefill`): chunks of up to 4096 tokens (8B: 2048), layer-major
  programs assembled from one library ELF (GEMMs on the decode's weight image, the bf16 residual stream, a flash
  attention writing the decode's KV caches); short prompts in chunks of 64 / 128 tokens (1B: 128). Tokens where a chunk cannot
  start (inside a cache group: after a reply), and a prompt's last 4 or fewer, run as decode steps of up to 4 tokens.
- The KV cache (`-c`, up to the model's 131072 positions) holds K and V in bfp16ebs8: 18 KB per position for 1B,
  64.5 / 73.7 KB for 3B / 8B (2.4 / 8.5 / 9.7 GB at 128K). `--kv-k hilo` stores K as bfp16 hi + lo blocks: 1.5x the
  cache and its read time at long contexts, with no measured quality gain for Llama.
- Several requests at a time (`artlite-server -np N`): the NPU holds N sequences' KV caches, and a decode step's 4
  slots are tokens of the requests that generate, each with a separate cache (`models/lanes.py`): 4 requests at 2.9x
  (1B) and 3.0x (8B) one request's tokens per second ([artlite-server](../server.md#several-requests-at-a-time)).

Time to first token at 1K / 8K / 32K prompt tokens: 1B Q4_0 0.093 / 0.83 / 5.35 s, 3B Q4_K_M 0.261 / 2.29 / 13.3 s,
8B Q4_K_M 0.589 / 5.05 / 26.5 s; a 48-token prompt: 1B Q4_0 27 ms, 3B 57 ms, 8B 117 ms. Decode per token after a
prompt of 1K / 32K tokens (Q4_K_M): 1B 13.0 / 23.8 ms, 3B 35.1 / 70.9 ms, 8B 79.8 / 121.6 ms (hi + lo K at 32K: 29.1 /
89.7 / 142.5 ms); after 1K 1B Q4_0 12.3, Q4_1 13.3, Q3_K_L 12.1, BF16 25.3 ms, 3B Q2_K 24.3, Q3_K_M 33.0 ms. Quality vs the CPU model
on the same weights (three chat prompts and three essay windows through the prefill, their continuations
teacher-forced): KL 0.0016 / 0.0011 / 0.0011 for 1B / 3B / 8B.

NPU code: `src/models/llama/` (the model objects `Llama` and `NpuLlama`: `llama.py`).
