# artlite-cli

Generates text from a prompt with a GGUF model, or images with a diffusers pipeline (MOSS-Image, Stable Diffusion
1.5). The options follow llama.cpp's `llama-cli` where it has an equivalent, the image options stable-diffusion.cpp's
`sd-cli` where it has the same option.

```bash
artlite-cli -m lmstudio-community/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
    -p "Factorize x^2 + x - 6 = 0"
artlite-cli -m openbmb/MiniCPM-V-4.7-1B-gguf/MiniCPM-V-4_7-1B-Q4_K_M.gguf \
    --mmproj openbmb/MiniCPM-V-4.7-1B-gguf/mmproj-model-f16.gguf --image photo.jpg -p "Describe the image."
artlite-cli -m OpenMOSS-Team/MOSS-Image-SFT -p 'A vintage travel poster with the bold title "VISIT MARS"' \
    --size 2:3 -o poster.png
```

`-m` (required) is a GGUF file, a Hugging Face checkpoint directory or a diffusers directory, or a path relative to
the models directory (`ARTLITE_MODELS_DIR`, default `~/.artlite/models`). A GGUF file's architecture comes from its
metadata, a checkpoint's from its `config.json`; the files that run: [Models](models/README.md). The first run of a model builds its NPU designs
([build cache](install.md#build-cache)).

## Text

The prompt goes through the model's chat template (`--raw`: as it is); tokens are then sampled until an end-of-sequence
token, `-n` tokens or a full KV cache. An embedding, rerank or decision model generates no text
([artlite-server](server.md#embeddings-and-rerank) reads it out). The answer streams to stdout; the load summary (the
model's weights and caches, then the RAM the process holds and the most it held while loading) and the prompt and
generation speeds go to stderr.

| option | |
|---|---|
| `-p TEXT`, `--prompt`; `-f FILE`, `--file` | the user message, or a file holding it (one of them is required, but for a transcription: `--audio` alone) |
| `-sys TEXT`, `--system-prompt` | system message |
| `--raw` | the prompt as it is, without the chat template |
| `--think` | let the model think first (Gemma 4, Qwen, LFM3, Inkling 2; default: an empty thought; Inkling 2: its effort `none`, a short thought) |
| `--reasoning-effort LEVEL` | the chat template's `reasoning_effort`, with `--think` (Qwen3.8: `xhigh`, `medium`, `low`; Spark-X: `high`, `low`; Inkling 2: `minimal` .. `max`; default `default`: the template's own) |
| `--chat-template-kwargs JSON` | chat template variables as a JSON object (`{"tools_in_user_message": false}`, `{"date_string": "26 Jul 2024"}`, ...) |
| `--chat-template JINJA_TEMPLATE`, `--chat-template-file FILE` | a Jinja chat template, or a file holding one, in place of the model file's (`tokenizer.chat_template`); it gets the variables the file's gets (`enable_thinking`, `bos_token`, ...); where it opens or closes the thought itself (inline switches such as `<\|think_off\|>` in the prompt), that decides over `--think` |
| `--jinja` | accepted and ignored: chat templates always render with Jinja (llama-cli's switch to them) |
| `-n N`, `--n-predict` | tokens to generate (default -1: until an end-of-sequence token or a full KV cache) |
| `-c N`, `--ctx-size` | KV cache positions (default 0: prompt + `-n` tokens + 256, rounded up to a multiple of 4096) |
| `--temp X` | sampling temperature (default: the model's; 0: greedy) |
| `--top-k N` | sample among the k most likely tokens (default: the model's) |
| `--top-p X` | nucleus sampling threshold (default: the model's) |
| `--repeat-penalty X` | divide the logits of the last `--repeat-last-n` tokens, the prompt's too, by X (multiply the negative ones) (default: the model's; 1: none) |
| `--repeat-last-n N` | the tokens the penalties look back at (default: the model's, 64; 0: none) |
| `--presence-penalty X`, `--frequency-penalty X` | subtract X, or X times their count, from those tokens' logits (default: the model's, 0) |
| `--greedy` | always the most likely token (`--temp 0`) |
| `--grammar GRAMMAR`, `--grammar-file FILE` | the answer follows a GBNF grammar (Lark after `%llguidance`; llama.cpp's `grammars/README.md`), after the model's thought |
| `-j SCHEMA`, `--json-schema`; `-jf FILE`, `--json-schema-file` | the answer is JSON of the schema (`{}`: any JSON object), held as [artlite-server](server.md#structured-output) holds it |
| `-s SEED`, `--seed` | sampling seed (default 1608560892; images: [the pipeline's](#images)) |
| `--no-prefill` | run the prompt as decode steps |
| `--no-lookup` | no draft tokens from the prompt, below |
| `--spec-type auto\|none\|draft-mtp\|draft-dflash\|draft-dspark` | the model's drafter, below (llama-server's names): `auto` (default) the one found by its file name, `none` no drafter (its file is not loaded, Qwen3.8 27B's MTP layer is left out of the weights), `draft-mtp` an MTP drafter, `draft-dflash` a DFlash2 or DSpine block drafter (Qwen3.8 27B: [qwen35](models/qwen35.md#multi-token-prediction-qwen38-27b-qwen36-27b-qwen35-9b-qwen36-35b-a3b-occamy-10); Flint: [flint](models/flint.md#drafting)), `draft-dspark` a DSpark block drafter (Spark-X2.6; Inkling 2: [inkling2](models/inkling2.md#model-files)); one asked for that the model does not have is an error |
| `-md FILE`, `--spec-draft-model` | the drafter's GGUF file in place of the one found by name (an MTP, a DFlash2, a DSpine or a DSpark drafter, by its architecture) |
| `--spec-draft-n-max N` | draft tokens per step at most, from the prompt or the drafter (default and at most: the step's slots - 1, 3 or Qwen3.8 27B's 7; 0: steps of one token, no drafter loaded) |
| `--kv-k single`, `--kv-k hilo` | the KV cache's K precision (Llama, Qwen3, Gemma 4, LFM3, Flint, Inkling 2, MOSS), below |
| `--moe-slots N` | an MoE model's experts per layer in the weights on the NPU (Qwen4 35B-A3B, Qwen3.6 35B-A3B; default: all of them where the free memory holds them, else the most it holds; 0: all), the others packed from the model file when a token routes to them: less memory, below |
| `--moe-prefetch K` | with an explicit `--moe-slots`: K extra slots per layer for the experts the next MoE layer is predicted to route to (its router weights on this layer's router input), packed while the NPU runs the layer before; default 0: off, below |
| `--moe-willneed` | with `--moe-prefetch`: MADV_WILLNEED the predicted experts' rows into the file cache before the pool's worker packs them; default off |
| `--moe-prewarm FILE` | with `--moe-slots`: a JSON `{layer: [expert ids]}` (hot experts first): the pool's slots start filled with them and packed at load |
| `--moe-route-trace FILE` | with `--moe-slots`: append the decode routing (`{layer, experts}`) of every cut to FILE as JSONL |
| `--moe-io-threads N` | with `--moe-slots`: worker pack threads (default 0: half the CPUs, at most 12) |
| `--mmproj FILE` | the vision or speech encoder's file (Qwen3.5 / 3.6 / 3.8: `mmproj-<model>-BF16.gguf`, or a checkpoint directory: its vision tower; MiniCPM-V 4.7: `mmproj-model-f16.gguf`; LFM3-VL-2B: `mmproj-LFM3-VL-2B-BF16.gguf`; LFM3-Audio-2B: `mmproj-LFM3-Audio-2B-Q8_0.gguf`; LFM3-Omni-2B: `mmproj-LFM3-Omni-2B-Q8_0.gguf`; Inkling 2 Mini: `mmproj-F16.gguf`): images, videos or audio in the prompt |
| `--image FILE` | an image (repeatable), where the prompt has `<__media__>` (llama.cpp's marker), else before it ([Qwen](models/qwen35.md#images-qwen35--36--38-qwen4), [MiniCPM-V 4.7](models/qwen35.md#images-minicpm-v-47), [LFM3-VL-2B](models/lfm3.md#lfm3-vl-2b-images), [Inkling 2](models/inkling2.md#images)) |
| `--video FILE` | a video (repeatable; [LFM3-VL-2B, LFM3-Omni-2B](models/lfm3.md#videos); FFmpeg's `ffmpeg` and `ffprobe` on PATH), where the prompt has `<__media__>`, else before it, after the images; LFM3-Omni hears its soundtrack |
| `--image-min-tokens N`, `--image-max-tokens N` | an image's tokens of 32 x 32 pixels at least / at most (Qwen3-VL's and LFM3-VL's mmproj; default the mmproj's limits where it has them, else 8 / 4096 and 64 / 4096, llama.cpp's); Inkling 2's mmproj: tokens of 40 x 40 pixels at most, default 4096 (a larger image resized) |
| `--max-slices N` | an image's slices at most (MiniCPM-V; default: the mmproj's, 9; the model card uses 36) |
| `--audio FILE` | an audio file (repeatable; WAV, MP3, FLAC, Ogg Vorbis: [LFM3-Audio, LFM3-Omni](models/lfm3.md#lfm3-audio-2b-speech), [MOSS-Transcribe-Diarize](models/moss.md)), where the prompt has `<__media__>`, else before it, after the images and videos; without `-p` / `-f` a transcription with the model's ASR prompt (LFM3-Audio: its card's system message; MOSS-Transcribe-Diarize: its instruction, a transcript per file), `-n` by default 64 (MOSS: 128) + 8 (16) tokens per second of audio |
| `--language LANG` | a transcription's language (LFM3-Audio: a code, `en`, `de`, ..., or a name; default: the model tells) |
| `--live [fast\|realtime]` | live transcription (English) of the `--audio` files: the text while the audio streams in, 0.1 s at a time, as fast as it goes or (`realtime`) as a microphone's; stderr reports the NPU's share of the audio's time and (`realtime`) each chunk's latency |
| `--tts TEXT` | speak the text ([LFM3-Audio, LFM3-Omni](models/lfm3.md#speech-output) with its mmproj; llama.cpp's `llama-tts`) into the WAV file `-o` (default `output.wav`; 24 kHz, 16-bit): the model's tts template in `--language` (a code, `en`, `de`, `fr`, ..., or a name; default `en`), `-s` its seed, `-n` its frames of 80 ms at most (default 512); stderr reports the frames and the time per frame |
| `--voice female\|male` | the voice of `--tts` and `--speak` (default `female`) |
| `--speak WAV` | answer `-p` / `-f` and the `--image`, `--video`, `--audio` files with interleaved text and speech (LFM3-Audio, LFM3-Omni): the text to stdout as it comes, the speech into the WAV file |

The model's sampling settings: Llama temperature 0.7, top-k 50; Gemma 4 temperature 1.0, top-k 64, top-p 0.95; Qwen3
its model card's (thinking: temperature 0.6, top-k 20, top-p 0.95; else 0.7, 20, 0.8); Qwen3.5 and later and LFM3
the file's `general.sampling.*`, else the model card's (LFM3: temperature 0.1, top-k 50, repetition penalty 1.1).

`--kv-k` stores K as one bfp16 value per 8 dims (`single`) or as bfp16 hi + lo (`hilo`: 1.5x the cache and its read
time). Llama's default is `single`: `hilo` makes decode at 32K 1.2x slower with no measured quality gain. Gemma 4's
default is `hilo`: `single` takes 2/3 of the cache at KL 0.00028 instead of 0.00023 against the same file on the CPU.
Qwen3's default is `hilo`: its K norm's weights (up to ~100) leave dims a thousand times below their block's largest,
and `single` takes the KL against the same file on the CPU from 0.0037 to 0.0085 (Qwen3 0.6B, a chat). LFM3's default
is `single`: its q / k norm weights stay below 2.5, and at 32K `single` costs a KL of 1.4e-4 against `hilo`'s 1e-5 for
a third less of the cache.

Generation runs in steps of up to 4 tokens (Qwen3.8 27B, Qwen4 with its DFlash2 drafter: 8): the next token and
draft tokens after it, which a step checks at a fraction of what separate steps would cost (the weights stream once).
The drafts come from the prompt where the text so far repeats a part of it (prompt lookup: an edit's old text, a file
rewritten, a list of names again), or from a model's drafter (multi-token prediction: Gemma 4's `mtp-` file, Qwen3.8
27B's DFlash2 file, else its own MTP layer, Qwen4's DFlash2 file, else its MTP block, Flint's DFlash2 file, the `mtp`
files of Qwen3.6 35B-A3B, Occamy and Qwen3.6 27B, the MTP layer of unsloth's `Qwen3.5-9B-MTP` file); each step takes the ones that pay at the model's measured step times, none where
nothing does. A draft is kept only where the model's own
token at its position is that draft, so the text is the one without drafts (greedy: the same tokens, except at near
ties on Qwen3.6 35B-A3B and Occamy, whose steps of several tokens sum their experts in another order). The summary on
stderr counts each kind's draft tokens and the accepted ones.

`--moe-slots` trades speed for memory on a machine whose RAM does not hold the model, as llama.cpp's MoE cache does
(`--moe-cache-mib`), but every expert still runs on the NPU. The weights hold N of each MoE layer's experts; an expert
that a token routes to and that no slot holds is packed from the model file into the least recently used slot, between
the decode step's layers. A prompt packs the experts that no slot holds into a ring of two layers' experts while the NPU
computes the layers before (a prompt of fewer than 320 tokens: the ones it uses, as each layer routes; one of more than
4096 tokens runs its chunks two at a time, layer by layer, so that a layer's experts are packed once for both), and the
slots then take each layer's most used experts. Every routed expert runs, so the text is the one with all experts in
memory. A miss costs ~0.2 ms while the system's file cache holds the model file, ~1.5 ms read from the disk; the
summary on stderr counts them. It runs one sequence at a time. A drafter's step of several tokens reads the union of
their experts, and an MTP block's experts take as many slots of their own. Qwen4 35B-A3B's speeds and memory with a
pool, also in 16 GiB: [qwen4](models/qwen4.md#less-memory).

`--moe-prefetch K` (with an explicit `--moe-slots N`; the image holds N + K experts per layer) reserves K extra slots per
layer for the experts the next MoE layer is predicted to route to: the prediction is `x @ W_next.T` on the current
layer's router input `x` and the next layer's router weights, the top-K experts by votes over the step's slots then
their best logit. The lookahead only ever packs into the K extra slots, so it never evicts a demand expert; a later
demand that finds a predicted expert resident does not pack it again. The prediction runs on its own thread while the
NPU runs the current layer and the demand's misses pack, and the next cut waits for it; a layer-0 token-ID LUT (a
direct-mapped 4096-entry table of each token's top-8 layer-0 experts from its router logits), a logit-residual momentum
term (`z_pred + 0.5 * (z_true - z_pred)` of the previous step), an adaptive gate (the prefetch pauses when the demand
hit rate's EMA is at least 0.90 and resumes below 0.80) and a demand-priority gate (a prefetch job waits while a
demand pack runs) follow MobiInfer. `--moe-willneed` hints the predicted experts' rows into the file cache before the
pack. `--moe-prewarm FILE` fills the slots at load from a ranked JSON `{layer: [expert ids]}` and keeps that hot set
pinned through the prefill's settle. `--moe-route-trace FILE` appends each cut's `{layer, experts}` as JSONL, and
`--moe-io-threads N` sets the pool's pack threads. The summary on stderr reports the lookahead's predictions, packs,
reuse and packed hits, the momentum count, the demand-priority waits and the cut waits (prediction vs prefetch job).
`--moe-prefetch` needs an explicit `--moe-slots`: a pool fitted to the free memory (`--moe-slots` not given) runs
without it (the flag is refused).

Without `--moe-slots`, a model whose weights do not fit the free memory beside the session's other memory (its KV cache,
the prompt's buffers, the process's own, its drafter's, and 1 GiB to spare, as llama.cpp's `--fit`) takes the most
slots that fit; the load line says so. Where the file's experts exceed 1.2 times the free memory, the system's file cache
could not keep them, so they are read past it (direct I/O, as llama.cpp's MoE cache: `ARTLITE_DIRECT_IO`), which on
Strix Halo's SSD makes a prompt 2.8x and a step 5% faster than reads through the file cache. Where the file cache can
keep the experts that no slot holds (a machine of 32 GB running the pool of a 16 GB one), a decode step's misses still
go through it, which then serves the misses that recur, more as a session goes on.

## Images

A diffusers directory as `-m` generates images: [MOSS-Image](models/moss-image.md) (SFT, Base) or [Stable Diffusion
1.5](models/sd15.md). The options default to the pipeline's own defaults, an option the pipeline does not have is an
error, and a request the pipeline cannot run fails before the load. The PNGs go to `-o`; the load time of each part,
the prompt's tokens, each phase's time and the seed go to stderr.

| option | MOSS-Image | Stable Diffusion 1.5 |
|---|---|---|
| `-p TEXT`, `-f FILE` | the prompt, or a file holding it | the same |
| `--negative-prompt TEXT` | what the image should not show (default: none) | the same |
| `-W N`, `--width`; `-H N`, `--height` | any multiples of 16 up to 4 220 160 pixels (default 1024 x 1024) | 512 x 512 only |
| `--size WxH`, `--size RATIO[@PIXELS]` | instead of `-W` / `-H`: `1184x1776`, or an aspect ratio and megapixels as the official app's presets (`16:9@2M`; default 1M) | `512x512`, `1:1@0.25M` |
| `--steps N` | sampling steps (default 50) | default 20 |
| `--cfg-scale X` | classifier-free guidance scale (default 3) | default 7 |
| `--sampler NAME` | `euler` only | `euler_a` (default), `euler`, `ddim` |
| `-s N`, `--seed` | the noise's seed (default 42; -1: a random one, reported) | default 1608560892; -1 as for MOSS-Image |
| `-b N`, `--batch-count` | images of the prompt from one noise draw (default 1) | |
| `--shift X`, `--flow-shift X` | the schedule's shift (default 5) | |
| `--uncond-skip-layers LIST`, `--slg-layers LIST`, `--slg-scale X`, `--slg-start X`, `--slg-stop X` | the official skip and skip-layer guidance options ([MOSS-Image](models/moss-image.md#options)) | |
| `--text-encoder FILE` | a Qwen3.5-9B GGUF file as the text encoder | |
| `-o FILE`, `--output` | the PNG file (default `output.png`; several: `<stem>_1.png`, `<stem>_2.png`, ...) | the same |
