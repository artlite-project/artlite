# MOSS-Image on the NPU

OpenMOSS's MOSS-Image-SFT (Apache-2.0) draws a square image from a prompt at 512 x 512 or 1024 x 1024: a 42-block
single-stream DiT runs one joint sequence of the frame's patch rows and the prompt's text rows, classifier-free
guidance at 3.0 skips the negative branch's block 22, the official shift-5 Euler denoises it in the card's eight
steps, and FLUX.2's VAE decoder writes the PNG. The text encoder is Qwen3.5-9B (Q4_K_M); the checkpoint ships no
weights for it, artlite reads them from the GGUF file. Running it: [artlite-cli](../cli.md#images).

```bash
uvx --from huggingface_hub hf download OpenMOSS-Team/MOSS-Image-SFT \
    --local-dir ~/.artlite/models/OpenMOSS-Team/MOSS-Image-SFT
uvx --from huggingface_hub hf download lmstudio-community/Qwen3.5-9B-GGUF Qwen3.5-9B-Q4_K_M.gguf \
    --local-dir ~/.artlite/models/lmstudio-community/Qwen3.5-9B-GGUF
artlite-cli -m OpenMOSS-Team/MOSS-Image-SFT -p "A red apple on a wooden table, soft daylight, photorealistic" \
    -o apple_512.png --steps 8 --width 512 --height 512 --cfg-scale 3.0 --seed 42
```

```
MOSS-Image-SFT (MOSS-Image): loaded in 28.4 s
MOSS-Image: sampler 'euler_a' ignored: its scheduler is the official shift-5 Euler
MOSS-Image: the DiT built in 7.5 s: 2176 joint rows (1024 video + 64 text, (1088,) the attention's parts), 4.98 GiB preloaded
text encoder: 0.50 s; 8 steps (euler_a, cfg scale 3): 12.32 s (1.54 s per step); VAE decoder: 5.65 s
apple_512.png: 512x512, seed 42
```

The 28.4 s load is the 5.3 GB GGUF file's pages read from disk (6.9 s where the page cache kept them); the DiT's
7.5 s build is its preload and its designs' compile, and the VAE's 5.65 s is the decoder's own build and first decode
(a decode after it: [below](#speed-and-accuracy-strix-point)). The image options follow stable-diffusion.cpp's
`sd-cli`, so the card's few-step run is passed as `--steps 8` and `--cfg-scale 3.0` (the CLI's defaults, 20 and 7.0,
are Stable Diffusion 1.5's); `--sampler` is accepted and ignored (the scheduler has the official shift-5 Euler alone).

## Model files

```
$ARTLITE_MODELS_DIR/
  OpenMOSS-Team/MOSS-Image-SFT/                 (the diffusers directory: model_index.json; 9.7 GiB)
      model_index.json, scheduler/scheduler_config.json
      transformer/                              (the DiT: 3 BF16 safetensors shards, 463 tensors, 9.5 GiB)
          config.json, diffusion_pytorch_model.safetensors.index.json
          diffusion_pytorch_model-0000{1,2,3}-of-00003.safetensors
          pipeline_moss_image.py                (the checkpoint's official inference code; see Source and license)
      vae/                                      (FLUX.2's AutoencoderKLFlux2: F32, 249.5 MB)
          config.json, diffusion_pytorch_model.safetensors
  lmstudio-community/Qwen3.5-9B-GGUF/
      Qwen3.5-9B-Q4_K_M.gguf                    (the prompt's text encoder: Q4_K_M, 5.3 GB)
```

`-m` opens the diffusers directory by its `model_index.json` (`MOSSImagePipeline`, `artlite.open_pipeline`); the
`transformer/` directory alone is the packer's virtual GGUF (`artlite.hf_model.open_weights`: architecture
`moss_image`, 463 tensors, its config's dim 3072, 42 layers, 8192-wide feed-forward, 24 heads, 128 latent
channels, 4096-wide text). The DiT's packed weight image is 4.98 GiB of BFP16 tiles (9 bits a value; the BF16
checkpoint is 9.5 GiB), the VAE's F32 weights 249.5 MB. The text encoder's file is `ARTLITE_MOSS_TEXT`
([environment](../development.md#environment-variables)), default
`lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf`.

## How it runs

- **The prompt** (`models/moss_image/pipeline.py`, `TextEncoder9B`): Qwen3.5-9B on the NPU, through `models.qwen35`'s
  Qwen path, with the official `encode_prompt`'s chat template (`add_generation_prompt`, thinking on); the last
  hidden state (4096 dims, output-normed) is the text encoder's contribution. Both branches are encoded, the
  negative prompt being the empty string (10 rows; the apple prompt's 24), and the encoder's 5.3 GB are released
  before the DiT's weights load (they do not fit one process).
- **The text rows** (`moss_stream.TextProjection`): the 4096 -> 3072 projection and two pre-norm attention and
  SiTU blocks (the checkpoint's `text_embedder`), computed on the host in bf16 operands and fp32 accumulation; they
  are the joint sequence's rows after the frame's.
- **The joint sequence** (`moss_pipeline.ImagePipeline`): the latents (1, 128, H/16, W/16, fp32 noise) patchified 2 x
  2 into the frame's video rows, then the text rows (padded to a 64-row multiple, the padding masked); one branch's joint
  sequence is 1088 rows at 512 x 512 (1024 video + 64 text) and 4160 at 1024 x 1024, the attention non-causal over
  all of it.
- **The 42 blocks** (`moss_pipeline`, `moss_block.Block`): one dispatch a layer, the seven segments in one library
  ELF: patch embed (128 -> 3072), norm 1 with the step's AdaLN shift, qkv (q | k | v of 3072 each), the chunk
  attention, o with the gate and its residual, norm 2 with the shift (the o's residual added inside it), gate up
  with the SiTU epilogue, down with its gate and the residual. The step's two modulations (the time MLP's `mod[6]`
  and `head_mod[2]`, 132 MB of weights) are read once a prompt, not once a step; each norm's gamma and shift carry
  the modulation, and each GEMM's gate epilogue its half of it. The layer's weights are a byte offset of the five
  preloaded BOs; swapping a layer re-points the transfers. The five GEMMs' token chunk is 448 rows (m 112: the
  layer's 127 MB of weights streams once a chunk, 5 reads at 512 x 512 and 19 at 1024 x 1024).
- **Classifier-free guidance**: the two branches share every weight (only their text rows and the latents differ),
  so `block="cfg"` (the model's path) runs both in one chunk of `2 * branch` rows (2176 at 512 x 512, 8320 at
  1024 x 1024), one dispatch a layer for the two; the attention's SEG rows give each branch its own key window, and
  the negative branch's skipped block 22 is the host's read-back of its rows around that dispatch. The guidance is
  3.0 (`--cfg-scale`), the initial noise and the Euler updates fp32.
- **The chunk attention** (`moss_attn_chunk`): the prefill overlay's non-causal attention, 24 heads of 128 dims,
  64 rotated pairs; 64-query passes (qb 2) in one part, 128-query passes (qb 4) where L1 holds four, and a 1024 x
  1024 frame's 4160 rows as three parts, 2048 + 2048 + 64 (a part's prep takes a shim tile's 16 BDs at 2048
  rows), each part a dispatch of the block's program. The CFG merge and the parts compose. (`moss_attn.py` keeps
  the decode design's 4-row form as the alternative `attention="decode"` of the chain path.)
- **The head**: the final RMSNorm, the step's head modulation and the 3072 -> 128 Linear, on the host (the
  official arithmetic). An NPU-head experiment (one device item) measured a 1.04% relative error a forward, which
  the 8-step CFG loop amplifies into the latents; it is not shipped (the conclusion stays in the notes).
- **The VAE decoder** (`vae.NpuVae`): diffusers' `AutoencoderKLFlux2` decoder on the vision overlay, one dispatch.
  The latents' 2 x 2 patch unpacks to 32 channels (the BatchNorm's statistics undone on the host), then the middle
  block's two resnets and single-head attention (64 x 64 pixels) and four up blocks of three resnets, 2 x 2 nearest
  upsampling and GroupNorm(32) + SiLU between them, `conv_out` to RGB. The channels are padded to the layout's
  80-channel passes (the 96-channel level's zeros keep its GroupNorm exact): about 0.5 T real MACs, 1.0-1.1 T with
  the pads at 512 x 512; the 1024 x 1024 levels are four times that.
- **The scheduler**: the checkpoint's `MOSSImageScheduler` (flow-matching Euler, shift 5.0, the sigma grid snapped,
  1000 training timesteps), fp32; 8 steps is the model card's few-step run (the official pipeline's default is 50).

## MOSS-Image and MOSS-Transcribe-Diarize

Both are OpenMOSS models with an Apache-2.0 checkpoint that `artlite.hf_model` opens and both run on the NPU, but
they are different models: MOSS-Transcribe-Diarize ([its page](moss.md)) is a speech model, MOSS-Image an image
generator.

| | MOSS-Image | MOSS-Transcribe-Diarize |
|---|---|---|
| a request | text -> 512 x 512 or 1024 x 1024 PNG | recording -> transcript with timestamps and speakers |
| the media network | a 42-block single-stream DiT (dim 3072, 128 latent channels, 24 heads of 128; a joint video + text sequence) and FLUX.2's VAE decoder | a Whisper encoder and a VQ adaptor in front of the language model |
| the language model | Qwen3.5-9B (a 4096-dim text tower, a GGUF file the checkpoint does not hold) | Qwen3-0.6B (the checkpoint's own weights) |
| sampling | classifier-free guidance 3.0, both branches merged into one forward a step, the official shift-5 Euler, 8 steps | greedy, one prompt of the whole recording (30 s chunks' tokens) |
| memory | one image a process: the 9B's 5.3 GB and the DiT's 4.98 GiB do not both fit | one recording a prompt: the tower's and the language model's weights together |

## Speed and accuracy (Strix Point)

Steady state (inside one process that keeps the pipeline: the encoder and the builds are already there; `artlite-cli` draws one image a process, so a CLI run pays the loads):

| | 512 x 512 | 1024 x 1024 |
|---|---|---|
| joint rows (one CFG branch) | 1088 (1024 video + 64 text) | 4160 (4096 video + 64 text; parts 2048 + 2048 + 64) |
| one Euler step, both branches merged | 1.21 s | 5.24 s |
| 8 steps | 9.67 s | 41.9 s |
| the text encoder | 0.4-0.5 s | 0.4 s |
| the VAE's decode | 0.25 s | 1.13 s |
| **one image (steady)** | **~10.4 s** | **~43.4 s** |

The GEMM chunk is the weight stream's granularity: the shipped 448-row chunk (m 112) reads the layer's 127.4 MB of
projection weights 5 times a block at 512 x 512 and 19 at 1024 x 1024 (the 256-row baseline: 9 and 33). The wider
chunk is 22% faster at 512 x 512 and 19% at 1024 x 1024 over 8 steps (12.47 / 51.50 s at 256; one forward's GEMMs
27.0 -> 18.5 ms at 512, 90.9 -> 64.1 ms at 1024), and its outputs are the 256 chunk's bytes (`tests/moss_image`).

The first image adds, once:

| | 512 x 512 | 1024 x 1024 |
|---|---|---|
| the text encoder's load (Qwen3.5-9B, 5.3 GB) | +28.4 s (6.9 s with the file in the page cache) | +6.9 s |
| the DiT's build (pack the checkpoint, compile the designs) | +7.5 s | +25.2 s |
| the VAE's first decode (build and decode) | +5.4 s | +23.9 s |
| **one CLI image, cold** | **55.5 s** | **1 m 57 s** |

Sampling is the weight stream: a step reads the DiT's 4.98 GiB image in whole token chunks (448 rows: 5 a layer at
512 x 512, 19 at 1024 x 1024; the two branches' rows in the same chunk).
The 1024 x 1024 frame's steps add the attention's cache (the branch's 24 heads, 4160 keys: 51 MB of K / V a
layer, streamed pass by pass) and the cross-part dispatches. The VAE's first decode includes its build and the decoder's
7.8 GiB of DDR images at 1024 x 1024; a decode after it is one dispatch.

The 512 x 512 image of the prompt above, seed 42, 8 steps, CFG 3.0, is the reference image's bytes, byte for byte:
its sha256 is `0804fc11f82b75bf0f8ed30d0498bb77a3e89022aefa9a7e1d7bcfbb057dd8ab` (the reference image of the same
latents: diffusers' fp32 decode, PIL's encoder, adaptive filters, 64 KB IDAT chunks). The NPU decoder's image
against the official CPU decoder (diffusers, fp32) measures 55.9 dB PSNR (the test's gate is 35 dB). At
1024 x 1024 the run records the latents and the image; a numeric gate on those latents is still to be added (the
image's PSNR gate runs when a CPU decode is given).

Against the vendored torch reference (`tests/moss_image/ref.py`) the real layer-0 weights pack to the same bytes
(the whole 130 940 928-byte image byte-equal, independently packed) and every segment of the block runs at rel-L2
<= 2e-2 and cos >= 0.999, the block's output at cos >= 0.999. The synthetic seed-11 image's bytes are pinned
(sha256 `fdf566ff43baba14ad2f2bd9a4e3f2d74a6d858dca06425d8b540df0197f316b`): a layout change breaks that test rather
than passing silently.

## Memory

One image a process: the text encoder's 5.3 GB and the DiT's 4.98 GiB of weights do not both fit `artlite-cli`'s
16 GB cap, so the encoder loads, encodes both branches (0.4-0.5 s), is released, the DiT loads and runs the steps
and is released, and the VAE decodes (its 7.8 GiB of images at 1024 x 1024 have the memory to themselves). A second
`txt2img` in the same process loads the encoder and the DiT again. The DiT's weights pack once into five BOs from the checkpoint's memory maps
(5.35 GB; 4.5-15 s measured), in a background thread while the designs load; nothing is written to disk (the
weights are not a cache). A first build also compiles the designs (the pipeline's 7.5 s / 25.2 s build at
512 / 1024 x 1024 is the preload, the text projection and the head, and that compile).

## Source and license

- **The model weights**: OpenMOSS-Team's MOSS-Image-SFT checkpoint (the `transformer/`'s 463 BF16 tensors, the
  `vae/`'s F32 decoder, the `scheduler/`'s config) is Apache-2.0, as the model card states. It is OpenMOSS's
  (MOSI's) release; the checkpoint's `transformer/config.json` is the DiT's authoritative shape.
- **The inference code in the checkpoint**: `transformer/pipeline_moss_image.py` is the official text-to-image
  pipeline that ships with the checkpoint (its docstring: "MOSSImage modeling and text-to-image pipeline"; its
  dependencies are torch, diffusers and transformers, which Artlite's runtime does not use). It is the reference
  the NPU's arithmetic is judged against.
- **The vendored reference**: `tests/moss_image/ref.py` keeps that file's model classes and arithmetic verbatim
  in the parts that matter (`_RMSNorm`, `_rotate`, the SDPA attention, `_situ`, the per-8-row-block
  `[gate | hidden]` interleave), with diffusers, transformers and the training code dropped and an independent
  checkpoint reader and BFP16 packer added. The file is vendored from the checkpoint's Apache-2.0 code; it carries
  the license line and a "Modified for Artlite" notice. `tests/moss_image/moss_vae.py` likewise runs diffusers'
  `AutoencoderKLFlux2` in a separate environment for the CPU reference; neither diffusers nor transformers is a
  run-time dependency (`pyproject.toml`'s dependencies have neither, and `tests/test_no_torch.py` imports every
  module without torch).
- **The text encoder's files**: `lmstudio-community/Qwen3.5-9B-GGUF`'s `Qwen3.5-9B-Q4_K_M.gguf`; Qwen3.5-9B is
  Apache-2.0 (Qwen / Alibaba), the GGUF conversion and quantization are lmstudio-community's.
- **The contribution**: the pull request that adds MOSS-Image declares this third-party material (the checkpoint's
  pipeline code, the vendored test reference and the text encoder's file) and its license, as
  [CONTRIBUTING](../../CONTRIBUTING.md)'s Contributor Assignment Agreement asks (section 4.4); Artlite's own files
  keep their LGPL-2.1-or-later license.

NPU code: `src/models/moss_image/` (the model object `MossImage`: `pipeline.py`), its DiT (`moss_pipeline.py`,
`moss_block.py`, `moss_chain.py`, `moss_attn.py`, `moss_attn_chunk.py`), its weights
(`moss_image.py`, `moss_weights.py`), its shapes (`moss_plan.py`), the block's host reference (`dit_chain.py`) and
the VAE decoder (`vae.py`). The AdaLN fold the blocks share is `src/artlite/vision/adaln.py`.

