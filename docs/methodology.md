# Benchmark methodology

The charts compare Artlite with FastFlowLM and OpenFlowLM (FastFlowLM's fork on open NPU kernels) on one machine,
wherever they run the same model with comparable 4-bit weights, and an image prompt's time to first token also with
llama.cpp on the iGPU:

| chart | what |
|---|---|
| [README](../README.md#performance) | decode and prefill after a 1k-token prompt, one file per model, next to FastFlowLM's |
| a [model's page](models/README.md) | decode and prefill after a 1k- and a 32k-token prompt, every measured file, each with its drafters |
| image prompts | seconds to the first token: [MiniCPM-V 4.7 1B](models/qwen35.md#images-minicpm-v-47), four images with its 16x and 4x vision encoders; [Qwen4 35B-A3B](models/qwen4.md#images), one photo at 720p, 1080p, 2K and 4K |

Each Artlite bar is one GGUF file or checkpoint directory ([below](#measured-files)). FastFlowLM's and OpenFlowLM's
bars stand under the Artlite file with comparable weights: their q4nx files hold a Q4_1 or Q4_K GGUF's numerics in a
different tile layout. The second part of a bar is what a drafter adds; FastFlowLM's Qwen3.8 27B, measured only with its
drafter, has that part alone. On a model's page "Artlite 1.6x faster" compares a bar with the Artlite bar above it: the
comparable file, with the same drafter or none. The README's chart compares the speeds without a drafter where both
were measured so, else each runtime's fastest.

## Test system

| | |
|---|---|
| machine | ASUS ROG Flow Z13 (2025, GZ302EA), BIOS 314 |
| processor | AMD Ryzen AI Max+ 395: 16 Zen 5 cores, Radeon 8060S iGPU, XDNA 2 NPU |
| memory | 128 GB LPDDR5X-8000, 256-bit (256 GB/s) |
| OS | Gentoo Linux, kernel 7.2.9 (7.2.14 from 2026-11-10, 7.3.5 from 2026-11-22, 7.3.9 for the runs from 2026-12-21) |
| NPU driver and firmware | `amdxdna` from AMD's xdna-driver (2.21.70-790-g49fe4e13; 2.21.70-873-gca385d85 from 2026-11-22, 2.21.70-973-gd382dec9 for the runs from 2026-12-21), NPU firmware 1.1.2.65 (xdna-driver's build, `npu.dev.sbin`; linux-firmware's `npu_7.sbin` 1.1.2.65 measures the same) |
| power | ACPI platform profile `performance` in both of its handlers (amd-pmf and asus-wmi: `/sys/class/platform-profile/*/profile`; `/sys/firmware/acpi/platform_profile` reads `custom` when they differ); NPU power mode: the driver's default for Artlite (it sets none), `turbo` for FastFlowLM and OpenFlowLM |

One NPU job at a time, with no other heavy CPU load.

## Artlite

| number | how |
|---|---|
| TTFT | `artlite-bench -p 1024,8192,32768,65536 -n 0 -r 3` (MiniCPM-V 4.7 1B and MiniCPM5 15B also 131072): `avg_ns` of each `pp<n>` (the prompt's chunks and the last token's logits) |
| prefill | the same run: `avg_ts` of `pp1024`, `pp32768` |
| decode | `artlite-cli -n 256 --greedy --no-lookup` on a prompt of 1023 / 32767 tokens: its generation speed (no draft tokens from the context: the other runtimes run none by default) |
| decode with a drafter | the same at the best tokens per step for each length (1 to 8) |
| image TTFT | `artlite-server --mmproj FILE`, streaming `/v1/chat/completions` requests of an image and "Describe this image in detail.", thinking off, greedy: the client's time to the first token, median of 3 after a warmup (Qwen4: `--image-max-tokens 16384`, every image at its own size) |

`artlite-bench`'s prompts are random tokens. The decode prompts are Paul Graham's essays
(`tests/datasets/paul_graham_essays` in file-name order, fetched by `tests/datasets/fetch_datasets.py`) followed by a
request to summarize them, cut to the length with the model's chat template. Decode is greedy, so the text, and with it
the drafts' acceptance, is the same on every run; it does not come from `artlite-bench`'s `tg` tests, whose random
tokens a drafter never guesses. A drafter's row is that of this one text, a summary: a build whose rounding differs
writes another one, with other drafts kept (Qwen4's [21 answers](models/qwen4.md#drafting) show how much texts differ).
The model file is read into the page cache first, and the designs are compiled before the timed runs.

The image prompts' images: `docs/images/sd15-astronaut.jpg` (512 x 512), OpenBMB/MiniCPM-V's `assets/airplane.jpeg`
(1920 x 1440) and `assets/hk_OCR.jpg` (1300 x 858), and llama.cpp's `tools/mtmd/test-1.jpeg` (640 x 488). Each is cut
as the official processor cuts it, into an overview and up to 9 slices, in every runtime. No request is served from a
cache: each one sends the image's pixels with a random 4 x 4 block in its corner (re-encoded as JPEG quality 95) and a
random word before the question. The same client measures every runtime's server. Qwen4's images are
`assets/airplane.jpeg`'s middle 1920 x 1080 and its bicubic resizes to 1280 x 720, 2560 x 1440 and 3840 x 2160 (JPEG
quality 95), which every runtime takes at their own size (Qwen4's encoder: a token per 32 x 32 pixels).

The step-by-step procedure, with its prompt and draft-count scripts, is the
[artlite-bench skill](../.claude/skills/artlite-bench/SKILL.md).

### Measured files

| model | quant | file | sha256 | recorded |
|---|---|---|---|---|
| Qwen3 0.6B | Q4_1 | [unsloth/Qwen3-0.6B-GGUF](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/blob/main/Qwen3-0.6B-Q4_1.gguf) `Qwen3-0.6B-Q4_1.gguf` | `ddaf05402c66` | 2026-11-05 |
| Llama 3.2 1B Instruct | Q4_0 | [unsloth/Llama-3.2-1B-Instruct-GGUF](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/blob/main/Llama-3.2-1B-Instruct-Q4_0.gguf) `Llama-3.2-1B-Instruct-Q4_0.gguf` | `66bfbb2d48bd` | 2026-10-15 |
| | Q4_1 | [unsloth/Llama-3.2-1B-Instruct-GGUF](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/blob/main/Llama-3.2-1B-Instruct-Q4_1.gguf) `Llama-3.2-1B-Instruct-Q4_1.gguf` | `a8bfc798aceb` | 2026-10-15 |
| | Q4_K_M | [unsloth/Llama-3.2-1B-Instruct-GGUF](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/blob/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf) `Llama-3.2-1B-Instruct-Q4_K_M.gguf` | `3f5a22426976` | 2026-10-15 |
| | Q3_K_L | [lmstudio-community/Llama-3.2-1B-Instruct-GGUF](https://huggingface.co/lmstudio-community/Llama-3.2-1B-Instruct-GGUF/blob/main/Llama-3.2-1B-Instruct-Q3_K_L.gguf) `Llama-3.2-1B-Instruct-Q3_K_L.gguf` | `b5019ccdf126` | 2026-10-15 |
| | BF16 | [unsloth/Llama-3.2-1B-Instruct-GGUF](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/blob/main/Llama-3.2-1B-Instruct-BF16.gguf) `Llama-3.2-1B-Instruct-BF16.gguf` | `f5d05e90d179` | 2026-10-15 |
| | Q6_K | [bartowski/Llama-3.2-1B-Instruct-GGUF](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/blob/main/Llama-3.2-1B-Instruct-Q6_K.gguf) `Llama-3.2-1B-Instruct-Q6_K.gguf` | `0f4c510daf16` | 2026-10-15 |
| | Q5_K_M | [MaziyarPanahi/Llama-3.2-1B-Instruct-GGUF](https://huggingface.co/MaziyarPanahi/Llama-3.2-1B-Instruct-GGUF/blob/main/Llama-3.2-1B-Instruct.Q5_K_M.gguf) `Llama-3.2-1B-Instruct.Q5_K_M.gguf` | `a8c8692a3f2d` | 2026-10-15 |
| Llama 3.2 3B Instruct | Q4_K_M | [unsloth/Llama-3.2-3B-Instruct-GGUF](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-GGUF/blob/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf) `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | `6c99cc00ae91` | 2026-10-21 |
| | BF16 | [unsloth/Llama-3.2-3B-Instruct-GGUF](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-GGUF/blob/main/Llama-3.2-3B-Instruct-BF16.gguf) `Llama-3.2-3B-Instruct-BF16.gguf` | `9b8dce13b6cb` | 2026-10-15 |
| | Q4_0 | [bartowski/Llama-3.2-3B-Instruct-GGUF](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/blob/main/Llama-3.2-3B-Instruct-Q4_0.gguf) `Llama-3.2-3B-Instruct-Q4_0.gguf` | `4d491003bf6b` | 2026-10-15 |
| | Q5_K_M | [bartowski/Llama-3.2-3B-Instruct-GGUF](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/blob/main/Llama-3.2-3B-Instruct-Q5_K_M.gguf) `Llama-3.2-3B-Instruct-Q5_K_M.gguf` | `0b94ccd04d90` | 2026-10-15 |
| | Q2_K | [MaziyarPanahi/Llama-3.2-3B-Instruct-GGUF](https://huggingface.co/MaziyarPanahi/Llama-3.2-3B-Instruct-GGUF/blob/main/Llama-3.2-3B-Instruct.Q2_K.gguf) `Llama-3.2-3B-Instruct.Q2_K.gguf` | `436c90a401ec` | 2026-10-15 |
| | Q3_K_M | [MaziyarPanahi/Llama-3.2-3B-Instruct-GGUF](https://huggingface.co/MaziyarPanahi/Llama-3.2-3B-Instruct-GGUF/blob/main/Llama-3.2-3B-Instruct.Q3_K_M.gguf) `Llama-3.2-3B-Instruct.Q3_K_M.gguf` | `1399c90c682c` | 2026-10-15 |
| Llama 3.1 8B Instruct | Q4_K_M | [lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF](https://huggingface.co/lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF/blob/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf) `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` | `f2be3e1a239c` | 2026-10-15 |
| | Q4_K_S | [bartowski/Meta-Llama-3.1-8B-Instruct-GGUF](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/blob/main/Meta-Llama-3.1-8B-Instruct-Q4_K_S.gguf) `Meta-Llama-3.1-8B-Instruct-Q4_K_S.gguf` | `7b04439ae150` | 2026-10-15 |
| Gemma 4 E4B it | Q4_0 | [ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/blob/main/gemma-4-E4B-it-Q4_0.gguf) `gemma-4-E4B-it-Q4_0.gguf`, its drafter `mtp-gemma-4-E4B-it-Q4_0.gguf` | `a555b900214b`, `d19a11e4fd50` | 2026-10-15 |
| | PARO int4 | [z-lab/gemma-4-E4B-it-PARO](https://huggingface.co/z-lab/gemma-4-E4B-it-PARO) (a checkpoint directory) | commit `9dc686c0da46` | 2026-11-22 |
| Qwen3.5 9B | Q4_K_M | [unsloth/Qwen3.5-9B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF/blob/main/Qwen3.5-9B-Q4_K_M.gguf) `Qwen3.5-9B-Q4_K_M.gguf` (with its MTP layer, the drafter) | `e8dd94817e95` | 2026-11-29 |
| Qwen3.6 27B | Q4_K_M | [lmstudio-community/Qwen3.6-27B-GGUF](https://huggingface.co/lmstudio-community/Qwen3.6-27B-GGUF/blob/main/Qwen3.6-27B-Q4_K_M.gguf) `Qwen3.6-27B-Q4_K_M.gguf`, its drafter [ggml-org/Qwen3.6-27B-GGUF](https://huggingface.co/ggml-org/Qwen3.6-27B-GGUF/blob/main/mtp-Qwen3.6-27B-Q4_0.gguf) `mtp-Qwen3.6-27B-Q4_0.gguf` | `33625d8dc3a5`, `42ff91fcb8bf` | 2026-11-29 |
| Qwen3.8 27B | Q4_K_M | [lmstudio-community/Qwen3.8-27B-GGUF](https://huggingface.co/lmstudio-community/Qwen3.8-27B-GGUF/blob/main/Qwen3.8-27B-Q4_K_M.gguf) `Qwen3.8-27B-Q4_K_M.gguf`, its drafter [z-lab/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF/blob/main/Qwen3.8-27B-DFlash2-Q4_K_M.gguf) `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` | `e00082f779fa`, `1a25c56858e1` | 2026-10-21; decode, DFlash2 and its MTP layer 2026-11-29 |
| | PARO int5 | [Launch80/Qwen3.8-27B-PARO-int5](https://huggingface.co/Launch80/Qwen3.8-27B-PARO-int5) (a checkpoint directory), its drafter the DFlash2 file above | commit `668cb0d71371`, `1a25c56858e1` | 2026-11-22 |
| Qwen3.6 35B-A3B | Q4_K_M | [lmstudio-community/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/lmstudio-community/Qwen3.6-35B-A3B-GGUF/blob/main/Qwen3.6-35B-A3B-Q4_K_M.gguf) `Qwen3.6-35B-A3B-Q4_K_M.gguf`, its drafter [ggml-org/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/blob/7878dc9a905c7c9379e5e8d6a1aa9affdd6839c5/mtp-Qwen3.6-35B-A3B-Q4_0.gguf) `mtp-Qwen3.6-35B-A3B-Q4_0.gguf` | `4ac6a06bce55`, `606fca331adc` | 2026-10-24; MTP at 1K 2026-10-29 |
| | PARO int4 | [z-lab/Qwen3.6-35B-A3B-PARO](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-PARO) (a checkpoint directory), its drafter the MTP file above | commit `0c62664e71c1`, `606fca331adc` | 2026-11-22 |
| Occamy 1.0 (35B-A3B) | APEX-I-MiniPlus | [IsValorum/Occamy-1.0-APEX-I-MiniPlus-V2.1-Abliterated-GGUF](https://huggingface.co/IsValorum/Occamy-1.0-APEX-I-MiniPlus-V2.1-Abliterated-GGUF/blob/main/Occamy-1.0.APEX-I-MiniPlus-V2.1-Abliterated.gguf) `Occamy-1.0.APEX-I-MiniPlus-V2.1-Abliterated.gguf` (as re-uploaded on 2026-10-23), its drafter [`occamy-1.0-mtp-Q4_K_M.gguf`](https://huggingface.co/IsValorum/Occamy-1.0-APEX-I-MiniPlus-V2.1-Abliterated-GGUF/blob/main/occamy-1.0-mtp-Q4_K_M.gguf) | `ba40cdc039c6`, `f8b0e6174daa` | 2026-10-25 |
| MiniCPM-V 4.7 1B | Q4_K_M | [openbmb/MiniCPM-V-4.7-1B-gguf](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-gguf/blob/75785938dd7ed3efaf2dde273407ce8805b43498/MiniCPM-V-4_7-1B-Q4_K_M.gguf) `MiniCPM-V-4_7-1B-Q4_K_M.gguf` (the language model), its vision encoders [`mmproj-model-f16.gguf`](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-gguf/blob/main/mmproj-model-f16.gguf) (16x) and [`mmproj-model-f16-4x.gguf`](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-gguf/blob/main/mmproj-model-f16-4x.gguf) (4x) | `588c6c94c82f`, `fb9cc047a3cd`, `1e0ab439877e` | 2026-10-21; TTFT 2026-11-22 |
| LFM3 1.7B | QAD-Q4_0 | [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/main/LFM3-1.7B-QAD-Q4_0.gguf) `LFM3-1.7B-QAD-Q4_0.gguf` | `43a7d09a0e9c` | 2026-11-10 |
| | Q4_K_M | [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/main/LFM3-1.7B-Q4_K_M.gguf) `LFM3-1.7B-Q4_K_M.gguf` | `3793e1e6e226` | 2026-11-10 |
| Spark-X2.6 4B | Q4_K_M | [XHToken/Spark-X2.6-4B-GGUF](https://huggingface.co/XHToken/Spark-X2.6-4B-GGUF/blob/main/Spark-X2.6-4B-Q4_K_M.gguf) `Spark-X2.6-4B-Q4_K_M.gguf`, its drafter [XHToken/Spark-X2.6-4B-DSpark-GGUF](https://huggingface.co/XHToken/Spark-X2.6-4B-DSpark-GGUF/blob/460d6c349e25b2b7a4190705f38701e4e65e07f9/Spark-X2.6-4B-DSpark.gguf) `Spark-X2.6-4B-DSpark.gguf` | `91cb2811aebb`, `2ee073c18870` | 2026-11-17 |
| | bartowski Q4_K_M | [bartowski/Spark-X2.6-4B-GGUF](https://huggingface.co/bartowski/Spark-X2.6-4B-GGUF/blob/main/Spark-X2.6-4B-Q4_K_M.gguf) `Spark-X2.6-4B-Q4_K_M.gguf`, the same drafter | `30b77e2ede85`, `2ee073c18870` | 2026-11-17 |
| Spark-X2.6 1.7B | Q4_K_M | [XHToken/Spark-X2.6-1.7B-GGUF](https://huggingface.co/XHToken/Spark-X2.6-1.7B-GGUF/blob/main/Spark-X2.6-1.7B-Q4_K_M.gguf) `Spark-X2.6-1.7B-Q4_K_M.gguf`, its drafter [XHToken/Spark-X2.6-1.7B-DSpark-GGUF](https://huggingface.co/XHToken/Spark-X2.6-1.7B-DSpark-GGUF/blob/eac3a30e9aa06d224f3103c5bb31440420d68f57/Spark-X2.6-1.7B-DSpark.gguf) `Spark-X2.6-1.7B-DSpark.gguf` | `7abd9859c109`, `e1dcc9e7b83d` | 2026-11-17 |
| Flint | int4 | [RecursiveSI/flint-int4-gguf](https://huggingface.co/RecursiveSI/flint-int4-gguf/blob/main/flint-int4-q4_1.gguf) `flint-int4-q4_1.gguf`, its drafter [incoai/Flint-DFlash2-GGUF](https://huggingface.co/incoai/Flint-DFlash2-GGUF/blob/main/Flint-DFlash2-Q4_K_M.gguf) `Flint-DFlash2-Q4_K_M.gguf` | `43c07baccdba`, `c14e92d3f666` | 2026-11-18 |
| MiniCPM5 15B-A2.5B | Q4_K_M | [openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/blob/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf) `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` | `658e7b698a9a` | 2026-12-23 |
| MiniCPM5 2B | Q4_K_M | [openbmb/MiniCPM5-2B-GGUF](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/blob/main/MiniCPM5-2B-Q4_K_M.gguf) `MiniCPM5-2B-Q4_K_M.gguf` | `ec2d58016400` | 2026-12-23 |
| MiniCPM5 1B | Q4_K_M | [openbmb/MiniCPM5-1B-GGUF](https://huggingface.co/openbmb/MiniCPM5-1B-GGUF/blob/main/MiniCPM5-1B-Q4_K_M.gguf) `MiniCPM5-1B-Q4_K_M.gguf` | `81b64d05a23b` | 2026-12-23 |
| Inkling 2 Mini | UD-Q4_K_XL | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file) `Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file` (saved as `Inkling-2-Mini-UD-Q4_K_XL.gguf`), its drafter [`dspark-Inkling-2-Mini-Q8_0.gguf`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/dspark-Inkling-2-Mini-Q8_0.gguf) | `e64276656f07`, `3da00cf7c31b` | 2026-12-25 |
| gpt-oss-20b | Q4_K_M | [unsloth/gpt-oss-20b-GGUF](https://huggingface.co/unsloth/gpt-oss-20b-GGUF/blob/main/gpt-oss-20b-Q4_K_M.gguf) `gpt-oss-20b-Q4_K_M.gguf` | `c27536640e41` | 2027-01-01 |
| Qwen4 35B-A3B | UD-IQ4_XS | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` and `-00002-of-00002.gguf`, its vision encoder [`mmproj-BF16.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-BF16.gguf), its DFlash2 drafter [`MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf) (its MTP layer is in the first file) | `9ac1d6d20765`, `419b93856e79`, `db3ccef72749`, `6105d5449d57` | 2026-12-31 |

sha256: the first 12 hex digits of the file's, the same as Hugging Face's LFS object id (a checkpoint directory: its
repository's commit). A link to a commit instead of `main`: the repository's current file is another upload. Recorded:
the date of the runs, with the toolchain pinned then:

| recorded | mlir-aie | llvm-aie (Peano) |
|---|---|---|
| 2026-10-15 | 1.4.5.dev30+g766aca4 | 22.0.0.2026101201+83ba9ea9 |
| 2026-10-21 | 1.4.5.dev56+g1a647f1 | 22.0.0.2026102001+4f5df13d |
| 2026-10-22 | 1.4.5.dev56+g1a647f1 | 22.0.0.2026102001+4f5df13d |
| 2026-10-24 | 1.4.5.dev56+g1a647f1 | 22.0.0.2026102001+4f5df13d |
| 2026-10-25 | 1.4.5.dev56+g1a647f1 | 22.0.0.2026102001+4f5df13d |
| 2026-10-29 | 1.4.5.dev56+g1a647f1 | 22.0.0.2026102001+4f5df13d |
| 2026-11-05 | 1.4.6.dev3+g6a97402 | 22.0.0.2026102001+4f5df13d |
| 2026-11-10 | 1.4.6.dev15+ge5a3fa1 | 22.0.0.2026110801+22c4674a |
| 2026-11-16 | 1.4.6.dev15+ge5a3fa1 | 22.0.0.2026111101+81af12b7 |
| 2026-11-18 | 1.4.6.dev15+ge5a3fa1 | 22.0.0.2026111101+81af12b7 |
| 2026-11-17 | 1.4.6.dev15+ge5a3fa1 | 22.0.0.2026111101+81af12b7 |
| 2026-11-22 | 1.4.6.dev63+g0f76700 | 22.0.0.2026112001+ec5614f1 |
| 2026-11-25 | 1.4.6.dev63+g0f76700 | 22.0.0.2026112001+ec5614f1 |
| 2026-11-29 | 1.4.6.dev63+g0f76700 | 22.0.0.2026112001+ec5614f1 |
| 2026-12-21 | 1.5.1.dev71+gfdd9578 | 22.0.0.2026121001+ec00ccf6 |
| 2026-12-23 | 1.5.1.dev71+gfdd9578 | 22.0.0.2026121001+ec00ccf6 |
| 2026-12-25 | 1.5.1.dev82+g242d498 | 23.0.0.2026122301+a4c2bbf4 |
| 2026-12-31 | (none: Artlite's array builder) | 23.0.0.2026122301+a4c2bbf4 |
| 2027-01-01 | (none: Artlite's array builder) | 23.0.0.2026122301+a4c2bbf4 |

The decode speeds of the files whose LM head is screened (Qwen3 0.6B, the Llama files but the BF16 ones and 3B Q3_K_M,
Qwen3.6 35B-A3B, MiniCPM-V 4.7 1B) are runs of 2026-11-16; those of Qwen3.6 35B-A3B, Occamy 1.0 and MiniCPM-V 4.7 1B, and
the drafters' of Qwen3.6 35B-A3B, Occamy 1.0 and Gemma 4 E4B, runs of 2026-11-17 (the same toolchain). Qwen3.8 27B's decode
(its head screened since: with its MTP layer or without a drafter, and with its DFlash2 drafter, whose head is the
plane's rows) and its drafters', runs of 2026-11-29. The prompt speeds (TTFT, prefill) of Qwen3 0.6B, the Llama files,
LFM3 1.7B and Flint are runs of 2026-12-23. Qwen4 35B-A3B's image prompts are runs of 2026-12-21.

## FastFlowLM and OpenFlowLM

FastFlowLM 1.0.13 (v1.0.13, its portable build) and OpenFlowLM 0.1.0-9b1409d
(Atomic-Germ/OpenFlowLM-Next at 9b1409d, every model on its open kernels), each as `serve` with its default prefill
chunks of 4096 tokens and each model at its native context (FastFlowLM's Qwen3.8 27B at its engine's 16377). 9b1409d
answers wrongly on its Llama, Qwen3.5, Qwen3.6 and Qwen3.8 models (a regression of its GGUF-direct merge), so those
rows run the newest build that answers correctly: 9b1409d's engine with the kernel sets of the commit before the
merge, 96b915d4, for Llama, and 96b915d4 itself for the Qwen models (each row's `version` in `data/openflowlm.json`).
Qwen4 35B-A3B's and MiniCPM5's rows are FastFlowLM 1.0.16 (its portable build, the newest release), at 131072 positions
(its catalog's context), Qwen4's images at their own size (`-r 0`; by default it resizes an image to a height of 720).

- TTFT: a streaming `/v1/chat/completions` request with the same essay prompt of n tokens, greedy, 128 tokens: the
  client's time to the first token, median of up to 3;
- prefill: n / TTFT;
- decode: (tokens - 1) / the time from the first to the last streamed token;
- image TTFT: Artlite's image prompts and client, 16 tokens. Its MiniCPM-V has the 16x vision
  encoder only (bf16).

| runtime | model | its model | weights | under Artlite's |
|---|---|---|---|---|
| FastFlowLM | Qwen3 0.6B | `qwen3:0.6b` | imatrix Q4_1 GGUF (Unsloth style) | Q4_1 |
| | Llama 3.2 1B Instruct | `llama3.2:1b` | Unsloth's imatrix Q4_1 GGUF, the Q4_1 file measured above | Q4_1 |
| | Llama 3.2 3B Instruct | `llama3.2:3b` | imatrix Q4_1 GGUF (Unsloth style) | Q4_K_M |
| | DeepSeek R1 Distill Llama 8B (Llama 3.1 8B's shapes) | `deepseek-r1:8b` | imatrix Q4_1 GGUF, untied | Llama 3.1 8B Q4_K_M |
| | Gemma 4 E4B it | `gemma4-it:e4b` | imatrix Q4_1 GGUF; int8 embeddings, bf16 per-layer projections | Q4_0 |
| | Qwen3.8 27B | `qwen3.8-mtp:27b` | Q4_K numerics re-fit to FastFlowLM's Q4_K (4.625 bpw); lm_head and embedding Q8_0; its MTP layer (7 drafts per step; its DFlash 2 drafter, `qwen3.8-dflash2:27b`, decodes these prompts no faster); at most 16377 positions | Q4_K_M |
| | Qwen3.6 35B-A3B | `qwen3.6-moe:35b-a3b` | Q4_K numerics re-fit to FastFlowLM's Q4_K (4.625 bpw) | Q4_K_M |
| | MiniCPM-V 4.7 1B | `minicpm-v-4.7:1b` | FastFlowLM's own Q4_K quantization (560 MB per token, the lm_head Q8_0), not openbmb's GGUF files; text prompts | Q4_K_M |
| | LFM3 1.7B | `lfm3:1.7b` | a dedicated file (1.61 GB) of LiquidAI's quantization-aware-distilled Q4_0 weights | QAD-Q4_0 |
| | Qwen4 35B-A3B | `qwen4:35b-a3b`; with its DFlash2 drafter (7 drafts per step) `qwen4-dflash2:35b-a3b` | routed experts Q4_K (4.5 bpw, a merged imatrix), the other matrices Q8_0, the token embedding Q5_K, the n-gram table Q8_0 (unsloth's, read from disk); its vision tower BF16; no MTP head | UD-IQ4_XS |
| | MiniCPM5 15B-A2.5B | `minicpm5:15b-a2.5b` | Q4_K, the lm_head Q8_0, bartowski's importance matrix | Q4_K_M |
| OpenFlowLM | Qwen3 0.6B | `qwen3:0.6b` | FastFlowLM's container | Q4_1 |
| | Llama 3.2 1B Instruct | `llama3.2:1b` | FastFlowLM's container of the same Q4_1 | Q4_1 |
| | Llama 3.2 3B Instruct | `llama3.2:3b` | imatrix Q4_1 GGUF (FastFlowLM's container) | Q4_K_M |
| | Llama 3.1 8B Instruct | `llama3.1:8b` | imatrix Q4_1 GGUF (FastFlowLM's container) | Q4_K_M |
| | Qwen3.5 9B | `qwen3.5:9b` | Q4_1 linears, Q8_0 lm_head and ssm_out (FastFlowLM's container) | Q4_K_M (unsloth's, with its MTP layer) |
| | Qwen3.8 27B | `qwen3.8:27b` | Q4_1 linears, Q8_0 lm_head and ssm_out, converted from a Q8_0 GGUF; no MTP head; 131072 positions; prefill with `--prefill-precision single`, which gives these prompts the default's answers 4x sooner (the default's four products a projection: 118.5 s to the first token at 1k) | Q4_K_M |
| | Qwen3.6 35B-A3B | `qwen3.6-moe:35b-a3b` | FastFlowLM's container: Q4_1 routed experts, Q8_0 shared expert, attention, DeltaNet projections and lm_head | Q4_K_M |

OpenFlowLM runs that take over 5 minutes were not measured, and the charts leave them out, as they do models with no
Artlite row yet (FastFlowLM's Gemma 4 E2B).

## llama.cpp

llama.cpp b11699 (7182ef71e, built with Vulkan and `GGML_NATIVE`) on the Radeon 8060S iGPU, Mesa 26.2.4 (RADV), for
the image TTFT chart: `llama-server -m MiniCPM-V-4_7-1B-Q4_K_M.gguf --mmproj FILE -c 32768 -np 1 -ngl 99`, the model
and its vision encoder on the iGPU (flash attention on), the same GGUF files, image prompts and client as Artlite's,
`cache_prompt` false. The iGPU's sessions (a server start and its requests) differ by up to 8%: the chart has the best
of 3.

## Data and charts

| file | |
|---|---|
| `data/artlite.json` | Artlite's results: per model and quant, `ttft_s`, `prefill_tps`, `decode_tps` (keys: prompt lengths in tokens), `mtp` (a drafter's runs, or a list of them: a bar each), `image_ttft_s` (keys: the vision encoder, then the image), `notes` (how a value was measured, not drawn); `image_prompts`: per image chart its title, the encoders and the images (label, size, slice grid) |
| `data/fastflowlm.json`, `data/openflowlm.json`, `data/llama.cpp.json` | the other runtimes' results in the same schema; `comparable_quants` pairs a row with Artlite's files, `same_shapes_as` charts it under a model of the same architecture and sizes |
| `data/devices.json` | the NPU's, the iGPU's and the CPU's numbers of [Where the NPU fits](npu-vs-igpu.md) |
| `charts.py` | draws `images/charts/*.svg` and their `-dark` variants from the data: `overview` (the README's), one per model, the image prompts' and the devices' |

```bash
python docs/charts.py
```

Each model page has more detailed measurements: [Models](models/README.md).
