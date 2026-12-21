# artlite-bench

Measures prompt processing and generation speeds of GGUF models on the NPU as llama.cpp's `llama-bench` does, with its
test names, result fields and output formats.

```console
$ artlite-bench -m bartowski/Llama-3.2-3B-Instruct-GGUF/Llama-3.2-3B-Instruct-Q4_0.gguf -p 512 -n 128 -r 3
artlite-bench: Llama-3.2-3B-Instruct-Q4_0.gguf (Llama 3): loaded in 14.4 s: 1.74 GB of weights, 273 MB of KV cache (4096 positions, K single); 3.0 GB of RAM, 3.3 at most
| model                          |       size |     params | backend    |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --------------: | -------------------: |
| llama 3B Q4_0                  |   1.78 GiB |     3.21 B | NPU        |           pp512 |       3490.08 ± 4.72 |
| llama 3B Q4_0                  |   1.78 GiB |     3.21 B | NPU        |           tg128 |         28.53 ± 0.04 |
```

## Tests

Per model and depth (`-d`), in llama-bench's order:

| test | |
|---|---|
| `pp<n>` | a prompt of n tokens (`-p`), as `artlite-cli` runs it: prefill chunks, then the last token's logits (an embedding, rerank or decision model's: its last row, as the server reads it out) |
| `tg<n>` | n generated tokens (`-n`), each one decode step (not an embedding, rerank or decision model's: `-n 0`) |
| `pp<n>+tg<m>` | both, timed together (`-pg`) |
| `... @ d<n>` | after a prompt of n tokens, which is not timed and runs again before every repetition |

Each test runs once untimed (the warmup: a prompt from position 0, one generated token), then `-r` times from an empty
KV cache; t/s = (prompt + generated tokens) / time, averaged over the repetitions. The tokens are random, starting
with the model's BOS if it has one.

Unlike llama-bench, which creates a context per test, each model is loaded once, with one KV cache sized for its
largest test (`n_ctx` in the results). `backends` is `NPU` and `gpu_info` is the NPU's name.

## Options

| option | |
|---|---|
| `-m FILES`, `--model` | GGUF files or Hugging Face checkpoint directories, comma-separated or repeated; a relative path is looked up in the models directory |
| `-p N`, `--n-prompt` | prompt tokens (default 512) |
| `-n N`, `--n-gen` | generated tokens (default 128) |
| `-pg PP,TG` | a prompt, then generated tokens, timed together (repeatable) |
| `-d N`, `--n-depth` | tokens in the KV cache before each test (default 0) |
| `-r N`, `--repetitions` | times to repeat each test (default 5) |
| `--delay S` | seconds of pause before each test (default 0) |
| `-o FMT`, `--output` | output format on stdout: `md` (default), `csv`, `json`, `jsonl` |
| `-oe FMT`, `--output-err` | output format on stderr: `none` (default), `md`, `csv`, `json`, `jsonl` |
| `--progress` | print test progress indicators |
| `--no-warmup` | skip the warmup run before each test |
| `--spec-type TYPE`, `-md FILE` | the model's drafter, as [artlite-cli](cli.md)'s (a qwen35 model's prompt chunks also write its drafter's caches) |
| `--moe-slots N` | an MoE model's experts per layer in the weights on the NPU, as [artlite-cli](cli.md#text)'s (default: all of them where the free memory holds them, else the most it holds) |
| `--moe-prefetch K` | with `--moe-slots`: K extra slots per layer for the experts predicted for the next MoE layer, as [artlite-cli](cli.md#text)'s |
| `--moe-willneed` | with `--moe-prefetch`: MADV_WILLNEED the predicted experts' rows before packing |
| `--moe-prewarm FILE` | with `--moe-slots`: a JSON `{layer: [expert ids]}` (hot experts first) |
| `--moe-route-trace FILE` | with `--moe-slots`: append the decode routing to FILE as JSONL |
| `--moe-io-threads N` | with `--moe-slots`: worker pack threads (default 0: half the CPUs, at most 12) |

`-p`, `-n` and `-d` take llama-bench's value lists: comma-separated values or ranges `first-last`, `first-last+step`,
`first-last*mult` (`-p 512-8192*2`). `-n 0` or `-p 0` leaves those tests out.

The README's charts are measured with it: [Benchmark methodology](methodology.md).
