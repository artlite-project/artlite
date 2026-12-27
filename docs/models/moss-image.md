# MOSS-Image on the NPU

OpenMOSS's MOSS-Image (Apache-2.0) generates images from natural-language prompts, tag lists and JSON layouts, and
renders text in them (English and Chinese). A 42-block diffusion transformer (DiT, 5.1B parameters) samples 2 x 2
patches of FLUX.2's latents, conditioned by the hidden states of Qwen3.5-9B's text model, and FLUX.2's small VAE
decoder turns them into pixels. MOSS-Image-SFT, the fine-tuned model, is the one to use; MOSS-Image-Base is its
pretrained base. Artlite runs the official pipeline (`pipeline_moss_image.py` and its app's options) with all three
networks on the NPU. Running it: [artlite-cli](../cli.md#images), or [artlite-server](../server.md#images) with
OpenAI's and AUTOMATIC1111's image APIs:

```bash
artlite-server -m OpenMOSS-Team/MOSS-Image-SFT
```

```bash
artlite-cli -m OpenMOSS-Team/MOSS-Image-SFT -o note.png -p 'A wide view of a refrigerator beside a kitchen counter with a fruit bowl. A small sticky note on the refrigerator door is handwritten in Chinese:“
记得买牛奶和鸡蛋！
牛奶两盒，鸡蛋一打。
顺便带一袋面包。”'
```

<img alt="A silver refrigerator beside a kitchen counter with a bowl of fruit; a yellow sticky note on its door reads, handwritten in Chinese, 记得买牛奶和鸡蛋！牛奶两盒，鸡蛋一打。顺便带一袋面包。" src="../images/moss-image-example.jpg" width="512">

```
MOSS-Image-SFT (MOSS-Image): loaded in 8.2 s (DiT 1.6 s, VAE decoder 0.1 s, text encoder 6.5 s); 14.9 GB of RAM, 16.1 at most
prompt: 62 tokens
text encoder: 0.17 s; 50 steps (euler, cfg scale 3, shift 5): 132.43 s (the first 5.69 s, then 2.59 s per step); VAE decoder: 0.37 s
note.png: 1024x1024, seed 42
```

## Model files

```
$ARTLITE_MODELS_DIR/OpenMOSS-Team/MOSS-Image-SFT/     (the diffusers directory, 27 GB)
    model_index.json, scheduler/scheduler_config.json
    transformer/    config.json, 3 safetensors shards     (the DiT, BF16, 10.2 GB)
    text_encoder/   config.json, 4 safetensors shards     (Qwen3.5-9B's text model, BF16, 16.8 GB)
    tokenizer/      tokenizer.json, tokenizer_config.json, chat_template.jinja
    vae/            config.json, diffusion_pytorch_model.safetensors   (FLUX.2's small decoder)
```

```bash
uvx --from huggingface_hub hf download OpenMOSS-Team/MOSS-Image-SFT \
    --local-dir ~/.artlite/models/OpenMOSS-Team/MOSS-Image-SFT
```

MOSS-Image-Base has the same layout and runs the same way (`-m OpenMOSS-Team/MOSS-Image-Base`), at the same speed.
Only its `transformer/` differs from SFT's: beside a downloaded SFT, its `text_encoder/` and `vae/` can be links to
SFT's.

The DiT can also be ComfyUI's single BF16 file (`diffusion_models/moss_image_sft_bf16.safetensors` or
`moss_image_base_bf16.safetensors` of [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image)): put it, or a
link to it, into `transformer/` beside `config.json`, in place of the shards and their `.index.json`. Its int8 files are
another format, which Artlite does not read.

The text encoder can also come from a Qwen3.5-9B GGUF file (`--text-encoder`, below), but the directory still needs
`text_encoder/config.json` and `tokenizer/`: `--exclude "text_encoder/model*"` in the download leaves out the rest of
the text encoder (16.8 GB).

## Options

The defaults are the official pipeline's and its app's. Options with an sd-cli counterpart use sd-cli's names; the
others use the official pipeline's names.

| option | |
|---|---|
| `-p TEXT`, `-f FILE` | the prompt, or a file holding it (a layout's JSON, for example) |
| `--negative-prompt TEXT` | what the image should not show (default: none) |
| `-W N`, `-H N` | the image's width and height, multiples of 16 (default 1024 x 1024) |
| `--size WxH`, `--size RATIO[@PIXELS]` | the size instead of `-W` / `-H`: `1184x1776`, or an aspect ratio and megapixels (of 2^20 pixels; default 1M), rounded as the official app's presets: `16:9@2M` is 1936 x 1088, `1:1@0.25M` 512 x 512 |
| `--steps N` | sampling steps (default 50). The scheduler snaps its grid to the training timesteps, so above ~200 steps a run takes fewer than asked; stderr says how many |
| `--cfg-scale X` | classifier-free guidance scale (default 3; 1 runs no negative branch) |
| `--shift X`, `--flow-shift X` | the flow-matching schedule's shift (default 5, the scheduler's) |
| `--uncond-skip-layers LIST` | the DiT blocks the negative branch skips inside the window below (default `22`; `''` for none) |
| `--slg-layers LIST`, `--slg-scale X` | skip-layer guidance: a third branch, the positive one skipping these blocks, inside the window, pushed away from by this scale (default none, 0) |
| `--slg-start X`, `--slg-stop X` | the window in which both skips apply, as fractions of the steps (default 0 and 1) |
| `-s N`, `--seed` | the noise's seed (default 42; -1 draws one, and stderr reports it) |
| `-b N`, `--batch-count` | images of the prompt in one run, the official `num_images_per_prompt` (default 1) |
| `--lora FILE[:SCALE],...`, `--lora-scaled` | LoRA files merged into the DiT's weights at the load, each with a strength (default 1): [LoRAs](#loras) |
| `--cfg-reuse N` | the negative branch runs in every N-th step only and its guidance is kept between (default 1: every step, as the official pipeline): [Fewer steps and branches](#fewer-steps-and-branches) |
| `--text-encoder FILE` | a Qwen3.5-9B GGUF file as the text encoder (default: `text_encoder/`) |
| `-o FILE` | the PNG file (default `output.png`; several images: `<stem>_1.png`, `<stem>_2.png`, ...) |

`--sampler` accepts only `euler`: the official pipeline has no other sampler.

The official app's presets: pixel counts of 0.25M (512²), 1M, 1.5M, 2M and 4M at the aspect ratios 1:8, 1:4, 1:3, 1:2,
9:16, 2:3, 3:4, 1:1, 4:3, 3:2, 16:9, 2:1, 3:1, 4:1 and 8:1, so `--size 3:4@1.5M` is the app's 1.5M 3:4 image. The
model card recommends 1M to 2M pixels.

`-b N` draws the noise of all N images at once, as the official pipeline does, and image k takes the k-th slice of it.
sd-cli's `-b` instead runs N images with the seeds seed, seed + 1, ...; so does a loop over `-s`.

Each PNG holds these settings as text ([artlite-cli](../cli.md#images)).

## Prompts

- Natural language, tag lists (`best quality, 1girl, silver hair, ...`), or a layout: a JSON object with
  `summary.caption` and `items` whose boxes give the positions of texts and objects (the
  [user guide](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md#layout-prompts-experimental)). Pass a
  layout with `-f layout.json`, at the size its coordinates assume.
- Text to render goes in quotes, as in the example above (English or Chinese).
- The official app starts with `best quality, masterpiece` as the prompt and `nsfw, worst quality, bad anatomy,
  watermark, jpeg artifact` as the negative prompt; the pipeline's defaults (and Artlite's) leave both empty.
- A prompt is read up to 4096 tokens (the official `max_sequence_length`), its chat template included; stderr prints
  the prompt's tokens and warns when the rest is cut.

## LoRAs

`--lora` takes the safetensors files that ComfyUI, the common trainers (kohya's scripts, ai-toolkit, SimpleTuner,
musubi-tuner, LyCORIS), diffusers and PEFT write for MOSS-Image, as a path or a file of the models directory:

```bash
artlite-cli -m OpenMOSS-Team/MOSS-Image-SFT --lora style.safetensors:0.8,character.safetensors -p '...'
```

- Taken: LoRA, LoKr, LoHa and DoRA changes of any of the DiT's matrices, and differences of weights, norms and biases
  (`diff`, `diff_b`). Of 1825 different MOSS-Image LoRA files published on Hugging Face, 1795 load.
- The strengths add up as in ComfyUI. A strength of 1 is the trainer's scale: `alpha / rank` where the file or its
  PEFT configuration has an alpha, else 1.
- Refused, with the tensor's name: files that carry more than such changes (control adapters with inputs of their own,
  a replaced timestep embedder, custom adapters), and LoRAs of other models.
- They are merged at the load, before the weights are packed for the NPU: a step takes the time it takes without
  them, and the load ~2 s more (LoKr ~4 s). Changing a strength means loading again.
- The NPU's weights have 7-bit mantissas in blocks of 8, a coarser grid than most LoRAs' changes, so a change is
  rounded up or down at random, in proportion, which keeps its effect; the same files give the same weights each time.

## Fewer steps and branches

A step-distilled LoRA makes an image in a few steps without guidance. With
[MOSS-Image-SFT-4-steps](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps) (a 4-step file and a 3-step file) a
1024 x 1024 image takes 6 s instead of 130 s (8 s for the first one of a process; 19 s from the command to the PNG):

```bash
artlite-cli -m OpenMOSS-Team/MOSS-Image-SFT --steps 4 --cfg-scale 1 -p '...' \
    --lora akhaliq/MOSS-Image-SFT-4-steps/moss_image_sft_4step_v2.0.safetensors
```

The options are the model card's: `--cfg-scale 1`, 4 steps (3 for the 3-step file), 6 to 8 above 1024 x 1024. A seed's
image is composed differently than with 50 steps.

Without a LoRA, at 1024 x 1024:

| options | time of an image | LPIPS to the 50-step image, six prompts |
|---|---|---|
| (the defaults: 50 steps, both branches in each) | 129 s | |
| `--cfg-reuse 2` | 101 s | 0.06 - 0.33 |
| `--steps 25` | 65 s | 0.11 - 0.34 |

`--cfg-reuse N` runs the negative branch in every N-th step and keeps the guidance (the difference of the two branches)
for the steps between, which run the positive branch alone, in about half the time. Both keep the composition of most
images and change details. On the six test prompts (posters, signs, a handwritten note, an infographic) both, and the
4-step LoRA, rendered every quoted text exactly but for one punctuation mark.

## How it runs

- **The text encoder** is Qwen3.5-9B's text model through Artlite's [Qwen3.5](qwen35.md) code, as a readout model
  without its LM head (7.85 GB of bfp16 tiles on the NPU). Each prompt runs alone, as the official pipeline encodes
  it, in its chat template with thinking enabled: ~0.17 s for a short prompt, 2.9 s for 4096 tokens. The empty
  negative prompt is encoded at load, and recent prompts' rows are kept, so a seed sweep encodes its prompt once.
  `--text-encoder` takes a Qwen3.5-9B GGUF file instead (Q4_K_M: 4.26 GB on the NPU, 0.12 s a short prompt); its
  rows are further from the official ones, but with the official DiT its 512² images stayed within LPIPS 0.01 of the
  official images.
- **The DiT** runs on Artlite's DiT overlay: each step is one forward of all its branches (the positive, the negative,
  and skip-layer guidance's), in dispatches of whole blocks. Its weights are packed from the safetensors into bfp16
  tiles at every load (~1.5 s). The first forward at a size builds its programs on the host; later steps and images of
  that size reuse them.
- **The VAE decoder** runs on the same overlay: convolutions, group norms, upsamplers and the mid block's attention,
  a dispatch per level.
- **Sampling** is the official one on the host, bit for bit: the scheduler's snapped grid, the noise of a seed
  (`torch.randn` on a CPU generator, without torch), guidance and the Euler update in fp32.

A seed gives the official image up to arithmetic: the NPU computes in bf16 and bfp16 where the official pipeline uses
bf16 and fp32. On prompts that small changes do not move, the images are close to the official ones (the 512² test
images: LPIPS 0.006); on prompts near a fork, which even a 1e-6 change of the noise moves, the image can compose
differently (another layout of the same scene, the text still exact).

## Speed and memory (Strix Halo)

| size | a step | 50 steps | the first image of a size: its programs built | VAE decoder |
|---|---|---|---|---|
| 512² | 0.61 s | 31 s | +1.8 s | 0.1 s |
| 1024² | 2.57 s | 129 s | +3.1 s | 0.4 s |
| 2048² | 16.1 s | 13.4 min | +5.8 s | 1.9 s |

The example above takes 142 s from the command to the PNG. Its load, 8.2 s with the checkpoint in the page cache,
otherwise takes as long as the drive needs for 27 GB: 14 s at 2 GB/s, 33 s at 0.9 GB/s. `-b N` makes a step N times
longer, so a batch saves no time per image (`-b 4`: 0.59 s instead of 0.61 at 512², 2.64 s instead of 2.57 at 1024²).

At 1024² the process peaks at 16.6 GB, at 2048² at 19.3 GB. That is the networks' weights in the NPU's formats (the
text encoder's 7.85 GB of bfp16 tiles and the DiT's 5.4 GB, where the checkpoint's BF16 files take 27 GB), their
activations and programs, and ~1 GB of host memory; it stays flat over steps and images. Loading peaks at 16.1 GB. A
batch adds its activations (1024² with `-b 4`: 18.1 GB). The XRT backend (Windows' code path) holds 0.3-0.7 GB more
(its 1 GB region of small buffers is pinned whole) at the same speed. With Linux before 7.2 (one 64 MB device heap)
the programs that do not fit it run from one shared buffer, at the same speed and memory.

The first run ever compiles the networks' NPU designs (~140 s for the text encoder; [build
cache](../install.md#build-cache)).

## Differences from the official pipeline

- Images of at most 4 220 160 pixels, the largest preset's (1680 x 2512): no larger image has run on the NPU. The
  official pipeline has no bound.
- A step's forward of at most 49 920 tokens (the largest that has run: 2048² with skip-layer guidance's three
  branches), so `-b` has a bound per size: 19 images at 512², 5 at 1024², 1 at 2048² (with skip-layer guidance 13, 3
  and 1). A larger batch is refused before the load with the largest that fits. The official pipeline runs any batch
  in one forward.
- The noise of seed -1 is drawn from 0 .. 2^32 - 1, as the official app draws it.

Design: the module docstrings of `src/models/moss_image/` (`pipeline.py`, `text_encoder.py`, `dit.py`, `vae.py`) and of
the DiT overlay, `src/artlite/dit/`.
