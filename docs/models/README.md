# Models

How each model runs on the NPU, its files and its measurements: [Llama 3](llama3.md), [Qwen3](qwen3.md),
[Gemma 4](gemma4.md), [Qwen3.5 / 3.6 / 3.8 (and Qwen3.6 35B-A3B), MiniCPM-V 4.7](qwen35.md), [Qwen4 35B-A3B](qwen4.md),
[LFM3 (and LFM3-VL-2B, LFM3-Audio-2B, LFM3-Omni-2B, d1-2B, d1-Omni-2B)](lfm3.md),
[Spark-X2.6 4B, 1.7B](spark.md), [Flint](flint.md), [MiniCPM5 15B-A2.5B, 2B, 1B](minicpm5.md),
[Inkling 2 Mini](inkling2.md), [gpt-oss-20b](gpt-oss.md), [MOSS-Transcribe-Diarize](moss.md),
[MOSS-Image](moss-image.md), [Stable Diffusion 1.5](sd15.md).

Model files are found by path, or relative to the models directory (`ARTLITE_MODELS_DIR`, default
`~/.artlite/models`) as `<account>/<repository>/<file>`: [Installation](../install.md#models-directory). A GGUF file's
architecture, tokenizer and chat template come from its metadata.

A Hugging Face checkpoint directory (`config.json`, safetensors, `tokenizer.json`) is a model file too: `-m
<account>/<repository>` opens it as llama.cpp would open the GGUF its converter makes of it (the same metadata,
vocabulary, chat template and weights, read from the safetensors at every load: no converted copy). Supported:
`Qwen3ForCausalLM`, `LlamaForCausalLM`, `Qwen3_5ForConditionalGeneration` (its MTP block as the drafter),
`MossTranscribeDiarizeForConditionalGeneration` (speech: [MOSS-Transcribe-Diarize](moss.md)); BF16, F16 or F32
weights run as BFP16 tiles, as a BF16 GGUF does. Tested: Qwen/Qwen3-0.6B, Qwen/Qwen3.5-0.8B,
unsloth/Llama-3.2-1B-Instruct (the same logits as their converted GGUFs), OpenMOSS-Team/MOSS-Transcribe-Diarize
(its audio tower as the mmproj, [transcription](moss.md)).

ParoQuant (PARO) checkpoints, int4 or int5 (`int5-bitplane`) with groups of 128 (`quantization_config.quant_method`
`paroquant`), run as checkpoint directories of `Qwen3ForCausalLM`, `LlamaForCausalLM`,
`Qwen3_5ForConditionalGeneration` (its text; int5: Qwen3.5's), `Qwen3_5MoeForConditionalGeneration` (its experts PARO,
its router and shared expert F16) and `Gemma4ForConditionalGeneration` (its text; E4B): their linears as 4-bit (5-bit) tiles of the checkpoint's size (4.5, 5.5 bits per
weight with their scales), each projection's input rotated on the NPU as the checkpoint prescribes (its channel scales
and Givens rounds), the head and embeddings from the checkpoint's F16 tensors; a Qwen3.5 / 3.6 checkpoint's vision
tower with `--mmproj` the directory ([images](qwen35.md#images-qwen35--36--38-qwen4)). Tested: z-lab/Qwen3-0.6B-PARO (KL 0.0011
against the checkpoint computed exactly on the CPU), z-lab/Llama-3.1-8B-Instruct-PARO (its first layers as the
checkpoint computes them; a step of one token 81.7 ms, bartowski's Q4_K_S GGUF 76.0), z-lab/Qwen3.5-0.8B-PARO (KL 0.0003), Launch80/Qwen3.8-27B-PARO-int5
(its first layers within 0.6% of the checkpoint computed exactly; with its base model's DFlash2 drafter,
z-lab/Qwen3.8-27B-DFlash2-GGUF, found and used as for the GGUF files, on steps of up to 8 tokens, the same greedy text
with and without drafts), z-lab/Qwen3.8-27B-PARO (int4: its first layers within 0.5%; the same drafter),
z-lab/Qwen3.6-35B-A3B-PARO (its first layers within 0.6%; with its base model's MTP drafter,
ggml-org's mtp-Qwen3.6-35B-A3B-Q4_0.gguf, found and used as for the GGUF files, the same greedy text),
z-lab/gemma-4-E4B-it-PARO (teacher-forced KL 0.00029 against the checkpoint computed exactly; a step of one token 53.9
ms, ggml-org's Q4_0 GGUF 55.6, at 10% fewer bytes a token). Their speeds next to the GGUF files' (the
model pages' charts' runs, [methodology](../methodology.md)):

| | TTFT 1K / 32K | decode 1K / 32K | with the drafter 1K / 32K (S: tokens a step) |
|---|---|---|---|
| Qwen3.8 27B, PARO int5 | 3.27 / 120 s | 3.0 / 2.8 tokens/s | 8.9 / 6.4 tokens/s (S 8) |
| Qwen3.8 27B, Q4_K_M | 2.25 / 86.4 s | 3.5 / 3.3 | 8.6 / 6.6 (S 8) |
| Qwen3.6 35B-A3B, PARO int4 | 0.825 / 21.4 s | 25.6 / 21.5 | 35.0 / 29.9 (S 4 / 2) |
| Qwen3.6 35B-A3B, Q4_K_M | 0.811 / 21.8 s | 27.4 / 23.5 | 35.8 / 30.5 (S 3) |
| Gemma 4 E4B, PARO int4 | 0.341 / 12.4 s | 17.8 / 14.3 | |
| Gemma 4 E4B, Q4_0 | 0.38 / 12.9 s | 16.7 / 13.7 | 33.0 / 20.4 (S 4 / 2) |

The 27B int5's prompts are slower than its GGUF's: its 5-bit tiles have Q5_K's planar layout, which the prefill
multiplies on three of a column's four cores (the fourth dequantizes), where the GGUF's Q4_K tiles use all four, and a
chunk is compute bound.

## Tested files

Files are named by Hugging Face account and quant.

A file that Artlite would compute wrong is refused before the load, with a sentence that names the reason: PrismML's
Bonsai 2 and 2.5 and Inkling 2 files with rotated experts (their weights are stored in a Hadamard basis), NVFP4 files
with a `.scale` tensor beside their matrices (Inkling 2's run; an NVFP4 file without these tensors runs), and RoPE
scaling (`rope.scaling.*`; gpt-oss's YaRN runs, a drafter's is only warned about). A file with tensors that Artlite
does not read, such as those of a finetune's added layers, runs with a warning that names them: its output may be
wrong.

| architecture | model | files |
|---|---|---|
| llama | Llama 3.2 1B Instruct | unsloth Q4_0, Q4_1, Q4_K_M, BF16; lmstudio-community Q3_K_L, Q4_K_M, its checkpoint directory (BF16); bartowski Q6_K; MaziyarPanahi Q5_K_M |
| | Llama 3.2 3B Instruct | unsloth Q4_K_M, BF16; bartowski Q4_0, Q5_K_M; MaziyarPanahi Q2_K, Q3_K_M |
| | Llama 3.1 8B Instruct | lmstudio-community Q4_K_M; bartowski Q4_K_S; z-lab's PARO checkpoint (int4) |
| | MiniCPM5-1B, MiniCPM5-2B ([MiniCPM5](minicpm5.md)) | openbmb Q4_K_M |
| gemma4 | Gemma 4 E4B it | ggml-org Q4_0, with its MTP drafter; z-lab's PARO checkpoint (int4) |
| qwen35 | Qwen3.5 9B | lmstudio-community Q4_K_M, its mmproj BF16 (images, videos); unsloth's MTP Q4_K_M, with its MTP layer as the drafter |
| | Qwen3.5 0.8B | Qwen's checkpoint directory (BF16, with its MTP block); z-lab's PARO checkpoint (int4) |
| | Qwen3.6 27B | lmstudio-community Q4_K_M, with ggml-org's MTP drafter (Q4_0); its mmproj BF16 (images) |
| | Qwen3.8 27B | lmstudio-community Q4_K_M, with its MTP layer as the drafter; its mmproj BF16 (images); unsloth UD-IQ4_XS (gate / up in two formats, IQ2 tensors), UD-IQ3_XXS, UD-IQ1_M (IQ1_S, IQ1_M tensors); Launch80's PARO checkpoint (int5) |
| | Swift 1.5 (Qwen3.8 27B fine-tune, uncensored) | IsValorum APEX-I-MiniPlus V3 (IQ4_XS / IQ3_S / IQ3_XXS FFN), with its MTP layer as the drafter |
| | MiniCPM-V 4.7 1B | openbmb Q4_K_M, its mmproj f16 (16x, 4x) |
| | vllm-sr d3-lite, d3-nano (decision models: [`/v1/systemone`](../server.md#decisions)) | ggml-org Q8_0, their mmproj Q8_0 (images, videos) |
| | Kev-4B (decision model: [`/v1/systemone`](../server.md#decisions)) | ggml-org Q4_K_M |
| qwen35moe | Qwen3.6 35B-A3B | lmstudio-community Q4_K_M, with ggml-org's MTP drafter (Q4_0); its mmproj BF16 (images); z-lab's PARO checkpoint (int4) |
| | Occamy 1.0 (Qwen3.6 35B-A3B fine-tune, abliterated) | IsValorum APEX-I-MiniPlus V2.1 (IQ3_XXS / Q3_K experts), with its MTP drafter (Q4_K_M); its mmproj Q8_0 (images) |
| qwen4exp | Qwen4 35B-A3B (one sequence: [qwen4](qwen4.md)) | unsloth UD-IQ4_XS, UD-IQ2_XS (two files: the second the n-gram table); its DFlash2 drafter (`MTP/dflash-*-Q4_K_M.gguf`; UD-IQ2_XS: its MTP block), else its MTP block; its mmproj BF16 (images, videos); ISTA-DASLab GSQ-RCO (IQ2_S .. IQ3_S, Q3_K_XXS .. Q4_K_S: the n-gram table linked as the second file), with its MTP block |
| dflash | Qwen3.8 27B's DFlash2 drafter | z-lab Q4_K_M |
| | Flint's DFlash2 drafter | incoai Q4_K_M |
| | Spark-X2.6 4B's and 1.7B's DSpark drafters | XHToken BF16 |
| qwen3 | Qwen3 0.6B | unsloth Q4_1; Qwen's checkpoint directory (BF16); z-lab's PARO checkpoint (int4) |
| | Qwen3-Embedding-0.6B ([embeddings](../server.md#embeddings-and-rerank)) | Qwen Q8_0 |
| | Qwen3-Embedding-4B ([embeddings](../server.md#embeddings-and-rerank)) | Qwen Q4_K_M |
| | Qwen3-Reranker-0.6B ([rerank](../server.md#embeddings-and-rerank)) | ggml-org Q8_0 |
| | Qwen3-Reranker-4B ([rerank](../server.md#embeddings-and-rerank)) | giladgd Q4_K_M |
| vllm-decision2 | vllm-sr Decision-2.0-Kai-0.6B (decision model: [`/v1/systemone`](../server.md#decisions)) | Q8_0 by llama.cpp's converter from vllm-sr's checkpoint |
| lfm3 | LFM3-1.7B | LiquidAI QAD-Q4_0, Q4_K_M, Q8_0 |
| | d1-2B (decision model: [`/v1/systemone`](../server.md#decisions)) | LiquidAI Q4_0, Q4_K_M, Q8_0, its mmproj Q8_0 (images, videos) |
| | LFM3-VL-2B | LiquidAI QAD-Q4_0, its mmproj BF16, Q8_0 ([images](lfm3.md#lfm3-vl-2b-images), [videos](lfm3.md#videos)) |
| | LFM3-Audio-2B (speech in: [transcription, live transcription](lfm3.md#lfm3-audio-2b-speech); speech out: [text to speech, spoken replies](lfm3.md#speech-output)) | LiquidAI Q4_K_M, Q4_0, its mmproj Q8_0 |
| | LFM3-Omni-2B ([images, videos with their sound, speech in and out](lfm3.md#lfm3-omni-2b-images-videos-speech)) | LiquidAI Q4_K_M, Q4_0, its mmproj Q8_0 |
| | d1-Omni-2B (decision model: [`/v1/systemone`](../server.md#decisions); audio clips, spoken questions) | LiquidAI Q8_0, its mmproj Q8_0 |
| moss | MOSS-Transcribe-Diarize 0.9B ([transcription with timestamps and speakers](moss.md)) | OpenMOSS-Team's checkpoint directory (BF16); handy-computer's transcribe.cpp GGUF Q4_K_M |
| spark2_5 | Spark-X2.6 4B | XHToken Q4_K_M, Q8_0, with its DSpark drafter; bartowski Q4_K_M, Q4_0 |
| | Spark-X2.6 1.7B | XHToken Q4_K_M, Q8_0, with its DSpark drafter |
| flint | Flint (40B MoE, ~2.5B active) | RecursiveSI int4 (Q4_1 pairs, packed as Q4_1_64), with incoai's DFlash2 drafter (Q4_K_M) |
| minicpm5_moe | MiniCPM5-15B-A2.5B (15B MoE, 16 of 160 experts: [which files load](minicpm5.md#model-files)) | openbmb Q4_K_M |
| gpt-oss | gpt-oss-20b (21B MoE, 4 of 32 experts: [which files load](gpt-oss.md#model-files)) | unsloth Q4_K_M, Q5_K_M, Q4_0 (MXFP4 experts) |
| inkling2_loop, inkling2 | Inkling 2 Mini (26B MoE, 8 of 128 experts, a looped core) | unsloth UD-Q4_K_XL (NVFP4 / Q8_0 experts), UD-Q4_K_M (its last 4 layers' expert gate / up Q5_K), with its DSpark drafter, its mmproj F16 ([images](inkling2.md#images)); bartowski Q5_K_S (Q5_K / Q5_1 experts) |
| text to image | MOSS-Image-SFT, MOSS-Image-Base, their LoRAs ([text to image, text in images, layouts](moss-image.md)) | OpenMOSS-Team diffusers BF16 (safetensors); its text encoder also from lmstudio-community's Qwen3.5-9B Q4_K_M |
| | Stable Diffusion 1.5 | stable-diffusion-v1-5 diffusers F32 (safetensors) |
