"""artlite-cli: generate text from a prompt with a GGUF model on the NPU, its architecture read from the file
(``models.open_model``), or images with a diffusers pipeline (``models.pipeline_class``: MOSS-Image, Stable Diffusion
1.5). The options follow llama.cpp's ``llama-cli`` where it has an equivalent, the image options stable-diffusion.cpp's
``sd-cli`` where it has the same option, else the pipeline's own names (MOSS-Image's official ones).

    artlite-cli -m lmstudio-community/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q4_0.gguf -p "..."
    artlite-cli -m openbmb/MiniCPM-V-4.7-1B-gguf/MiniCPM-V-4_7-1B-Q4_K_M.gguf \\
        --mmproj openbmb/MiniCPM-V-4.7-1B-gguf/mmproj-model-f16.gguf --image photo.jpg -p "Describe the image."
    artlite-cli -m OpenMOSS-Team/MOSS-Image-SFT -p "..." -o image.png

Text: the prompt goes through the model's chat template (``--raw``: as it is), with ``--image``, ``--video`` and
``--audio`` files (a model with a vision or speech encoder: ``--mmproj``) as llama.cpp's ``llama-mtmd-cli`` places them
(``--audio`` alone: a transcription with the model's own ASR prompt, ``Model.transcription``: LFM3-Audio's system
message for ``--language``, MOSS-Transcribe-Diarize's instruction and a transcript per file); tokens are then sampled
until an end-of-sequence token, ``-n`` tokens or a full KV cache. The text streams to stdout, the load and speed
report to stderr. Images: the image options default to the pipeline's (``txt2img``'s), an option the pipeline lacks
is an error, and a request it refuses fails before the load (``check_request``); the PNGs go to ``-o`` (several:
``<stem>_1.png``, ``<stem>_2.png``, ... as sd-cli names them), the load times, the prompt's tokens, each phase's time
and the seed to stderr. Speech (``--tts``:
LFM3-Audio's or LFM3-Omni's model with its mmproj, as llama.cpp's ``llama-tts``): the WAV goes to ``-o`` (default
output.wav), the frames, the speech's length and the times to stderr.
"""

import argparse
import dataclasses
import inspect
import json
import os
import re
import sys
import time
from typing import NoReturn

import jinja2
import numpy as np

from artlite import HeapFullError
from artlite.model_config import MODELS_DIR, model_path

from . import is_diffusers, open_model, pipeline_class, structured
from .audio import N_FFT, SR, load_audio
from .detokenizer import StreamDecoder
from .hostenv import memory_note, performance_mode, stale_install
from .model import MEDIA_MARKER, Model, media_parts
from .moss_image.sizes import fit_size
from .npu_model import NpuModel, auto_capacity
from .png import write_png
from .sampling import seed
from .sd15.sampling import SAMPLERS
from .sequence import token_ids
from .spec_options import add_spec_options, spec_options
from .templating import TEMPLATE_RESERVED, template_option

SEED = 1608560892  # (text's default seed)
# (an image option's name in the pipelines' ``txt2img`` -> its option here)
IMAGE_OPTIONS = {"negative_prompt": "--negative-prompt", "steps": "--steps", "cfg_scale": "--cfg-scale",
                 "sampler": "--sampler", "shift": "--shift", "seed": "--seed", "width": "-W / --size",
                 "height": "-H / --size", "images": "-b", "uncond_skip_layers": "--uncond-skip-layers",
                 "slg_layers": "--slg-layers", "slg_scale": "--slg-scale", "slg_start": "--slg-start",
                 "slg_stop": "--slg-stop"}


def image_size(text: str) -> tuple[int, int]:
    """``--size``: ``WxH``, or ``RATIO[@PIXELS]`` (``16:9@2M``; PIXELS in megapixels of 2^20, default 1M) as the
    official app's presets compute it (``sizes.fit_size``)."""
    if m := re.fullmatch(r"(\d+)x(\d+)", text):
        return int(m[1]), int(m[2])
    m = re.fullmatch(r"(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)(?:@(\d+(?:\.\d+)?)M?)?", text, re.IGNORECASE)
    if not m or not float(m[1]) > 0 or not float(m[2]) > 0 or m[3] is not None and not float(m[3]) > 0:
        raise argparse.ArgumentTypeError(f"{text!r}: WxH (1024x768), or RATIO[@PIXELS] (16:9, 16:9@2M, 1:1@0.25M)")
    return fit_size(round(float(m[3] or 1) * 2**20), f"{m[1]}:{m[2]}")


def layers(text: str) -> tuple[int, ...]:
    """A comma-separated list of block indices ("" : none)."""
    try:
        return tuple(int(x) for x in text.split(",") if x.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: block indices separated by commas (22 or 7,8; '' for none)") \
            from None


def arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="artlite-cli", description="Generate text with a GGUF model on the NPU, or "
                                "images with a diffusers pipeline (MOSS-Image, Stable Diffusion 1.5)")
    p.add_argument("-m", "--model", required=True, type=model_path,
                   help=f"GGUF file or diffusers directory; a relative path is also looked up in the models directory "
                        f"({MODELS_DIR}, ARTLITE_MODELS_DIR)")
    prompt = p.add_mutually_exclusive_group()
    prompt.add_argument("-p", "--prompt", help="the user message (an image's description)")
    prompt.add_argument("-f", "--file", help="read the user message from this file")
    p.add_argument("-sys", "--system-prompt", help="system message")
    p.add_argument("--raw", action="store_true", help="the prompt is the raw text (no chat template)")
    p.add_argument("--think", action="store_true", help="let the model think first (default: an empty thought)")
    p.add_argument("--reasoning-effort", metavar="LEVEL", default="default",
                   help="the chat template's reasoning_effort, with --think (Qwen3.8's: xhigh, medium, low; Spark-X's: "
                        "high, low; Inkling 2's: minimal .. max; default: default, the template's own)")
    p.add_argument("--chat-template-kwargs", type=json.loads, default={},
                   help="chat template variables as a JSON object (reasoning_effort, tools_in_user_message, ...)")
    p.add_argument("--chat-template", metavar="JINJA_TEMPLATE",
                   help="a Jinja chat template in place of the model file's (tokenizer.chat_template)")
    p.add_argument("--chat-template-file", metavar="FILE", help="the same from a file")
    p.add_argument("--jinja", action="store_true",
                   help="llama-cli's switch to Jinja chat templates: always on (accepted, no effect)")
    p.add_argument("-n", "--n-predict", type=int, default=-1,
                   help="tokens to generate (default: -1, until an end-of-sequence token or a full KV cache)")
    p.add_argument("-c", "--ctx-size", type=int, default=0,
                   help="KV cache positions (default: 0, prompt + n-predict tokens + 256, rounded up to a multiple of 4096)")
    p.add_argument("--temp", type=float, help="sampling temperature (default: the model's; 0: greedy)")
    p.add_argument("--top-k", type=int, help="sample among the k most likely tokens (default: the model's)")
    p.add_argument("--top-p", type=float, help="nucleus sampling threshold (default: the model's)")
    p.add_argument("--repeat-penalty", type=float,
                   help="divide the logits of the last --repeat-last-n tokens by this (default: the model's; 1: none)")
    p.add_argument("--repeat-last-n", type=int,
                   help="the tokens the penalties look back at (default: the model's, 64; 0: none)")
    p.add_argument("--presence-penalty", type=float,
                   help="subtract this from the logits of the last --repeat-last-n tokens (default: the model's, 0)")
    p.add_argument("--frequency-penalty", type=float, help="subtract this times their count from the logits of the "
                   "last --repeat-last-n tokens (default: the model's, 0)")
    p.add_argument("--greedy", action="store_true", help="always the most likely token (--temp 0)")
    structured.add_arguments(p)
    p.add_argument("-s", "--seed", type=int, help=f"sampling seed (default {SEED}); images: the noise's (default: "
                   f"the pipeline's, MOSS-Image 42, SD 1.5 {SEED}; -1: a random one, reported)")
    p.add_argument("--no-prefill", action="store_true", help="run the prompt as decode steps")
    p.add_argument("--no-lookup", action="store_true",
                   help="no draft tokens from the context (prompt lookup) in the multi-token steps")
    add_spec_options(p)
    p.add_argument("--kv-k", choices=("single", "hilo"),
                   help="K precision of the KV cache (Llama, Qwen3, Gemma, LFM3, Flint, Inkling, MOSS): one bfp16 "
                        "block per 8 dims (Llama's and LFM3's default), or hi + lo blocks (the others' default; +50%% "
                        "cache bytes and read time)")
    p.add_argument("--moe-slots", type=int, metavar="N",
                   help="an MoE model's experts per layer in the weight image (Qwen4 35B-A3B, Qwen3.6 35B-A3B; "
                   "default: all where the free memory holds them, else the most it holds; 0: all): the others are "
                   "packed from the model file when a token routes to them, with less memory and slower prompts and "
                   "steps (one sequence)")
    p.add_argument("--moe-sidecar", metavar="MANIFEST",
                   help="with an expert pool: a packed expert sidecar's JSON manifest (`models.moe_sidecar build`): "
                   "the experts it holds are read from its binary (slot runs) instead of the model file; checked "
                   "against the image and the model's files at load")
    p.add_argument("--moe-direct", action="store_true",
                   help="with --moe-sidecar: read the sidecar's entries with O_DIRECT (4096-byte aligned staging "
                   "buffer; falls back to buffered pread and latches if the filesystem refuses it); default: off")
    p.add_argument("--moe-sidecar-drop", action="store_true",
                   help="with --moe-sidecar (buffered pread): POSIX_FADV_DONTNEED each entry's pages after reading "
                   "it, so a large sidecar does not fill the page cache")
    p.add_argument("--moe-sidecar-nocrc", action="store_true",
                   help="with --moe-sidecar: skip the per-entry CRC32 (trust a sidecar verified offline; faster)")
    p.add_argument("--moe-les", action="store_true",
                   help="with an expert pool: lookahead expert scheduling (two passes: the resident experts on the NPU "
                        "while the misses pack; a design of 8 slots)")
    vis = p.add_argument_group("images in the prompt (Qwen3.5 / 3.6 / 3.8, MiniCPM-V 4.7, LFM3-VL)")
    vis.add_argument("--mmproj", type=model_path, help="the vision or speech encoder's GGUF file (mmproj-*.gguf), or a checkpoint directory (its vision tower)")
    vis.add_argument("--image", action="append", default=[],
                     help=f"an image file (repeatable): where the prompt has {MEDIA_MARKER}, else before it")
    vis.add_argument("--video", action="append", default=[],
                     help=f"a video file (repeatable; LFM3-VL's and LFM3-Omni's mmproj; FFmpeg's ffmpeg and ffprobe on "
                          f"PATH): where the prompt has {MEDIA_MARKER}, else before it, after the images; LFM3-Omni hears "
                          "its soundtrack")
    vis.add_argument("--max-slices", type=int,
                     help="an image's slices at most (MiniCPM-V; default: the mmproj's, 9; the model card uses 36)")
    vis.add_argument("--image-min-tokens", type=int,
                     help="an image's tokens at least (Qwen3-VL's, LFM3-VL's mmproj; default 8 and 64, llama.cpp's)")
    vis.add_argument("--image-max-tokens", type=int,
                     help="an image's tokens at most (Qwen3-VL's, LFM3-VL's, Inkling 2's mmproj; default 4096, llama.cpp's)")
    aud = p.add_argument_group("audio in the prompt (LFM3-Audio)")
    aud.add_argument("--audio", action="append", default=[],
                     help=f"an audio file (repeatable; WAV, MP3, FLAC, Ogg Vorbis): where the prompt has {MEDIA_MARKER}, "
                          "else before it, after the images; without -p / -f a transcription (ASR)")
    aud.add_argument("--language", default="",
                     help="the transcription's language (a code: en, de, ...; or a name; default: the model detects it)")
    aud.add_argument("--live", nargs="?", const="fast", choices=("fast", "realtime"),
                     help="live transcription (English) of the --audio files, the text while the audio streams in: as "
                          "fast as it goes, or paced as a microphone's (realtime: each chunk's latency)")
    spk = p.add_argument_group("speech out (LFM3-Audio)")
    spk.add_argument("--tts", metavar="TEXT", help="speak the text (the model's tts template) into the WAV file -o")
    spk.add_argument("--voice", default="female", choices=("female", "male"), help="the voice (default: female)")
    spk.add_argument("--speak", metavar="WAV", help="answer -p / -f and the --image / --video / --audio files in "
                     "interleaved text and speech: the text to stdout as it comes, the speech into this WAV file")
    img = p.add_argument_group("images (a diffusers directory: MOSS-Image, Stable Diffusion 1.5; defaults: the "
                               "pipeline's)")
    img.add_argument("-W", "--width", type=int, metavar="N",
                     help="image width (MOSS-Image: a multiple of 16, default 1024; SD 1.5: 512 only)")
    img.add_argument("-H", "--height", type=int, metavar="N", help="image height (as -W)")
    img.add_argument("--size", type=image_size, metavar="WxH|RATIO[@PIXELS]",
                     help="the image size instead of -W / -H: 1184x1776, or an aspect ratio and megapixels as the "
                          "official app's presets (16:9@2M; 1:1@0.25M is 512x512; default 1M)")
    img.add_argument("--negative-prompt", metavar="TEXT", help="what the image should not show (default: none)")
    img.add_argument("--steps", type=int, metavar="N", help="sampling steps (default: MOSS-Image 50, SD 1.5 20)")
    img.add_argument("--cfg-scale", type=float, metavar="X",
                     help="classifier-free guidance scale (default: MOSS-Image 3, SD 1.5 7)")
    img.add_argument("--sampler", metavar="NAME",
                     help=f"sampling method (SD 1.5: {', '.join(SAMPLERS)}, default euler_a; MOSS-Image: euler only)")
    img.add_argument("--shift", "--flow-shift", type=float, metavar="X",
                     help="the flow-matching schedule's shift (MOSS-Image; default: its scheduler's, 5)")
    img.add_argument("-b", "--batch-count", type=int, metavar="N", help="images per prompt from one noise draw, the "
                     "official num_images_per_prompt (MOSS-Image; default 1)")
    img.add_argument("--uncond-skip-layers", type=layers, metavar="LIST", help="the DiT blocks the negative branch "
                     "skips inside the SLG window (MOSS-Image; default 22; '' for none)")
    img.add_argument("--slg-layers", type=layers, metavar="LIST",
                     help="skip-layer guidance: the blocks a third branch skips (MOSS-Image; default none)")
    img.add_argument("--slg-scale", type=float, metavar="X",
                     help="skip-layer guidance's scale (MOSS-Image; default 0: none)")
    img.add_argument("--slg-start", type=float, metavar="X", help="the start of the window in which the branches skip "
                     "their blocks, as a fraction of the steps (MOSS-Image; default 0)")
    img.add_argument("--slg-stop", type=float, metavar="X",
                     help="the end of that window (MOSS-Image; default 1)")
    img.add_argument("--text-encoder", type=model_path, metavar="FILE",
                     help="a Qwen3.5-9B GGUF file as the text encoder (MOSS-Image; default: text_encoder/)")
    img.add_argument("-o", "--output", help="the PNG file to write (default: output.png; several images: "
                     "<stem>_1.png, <stem>_2.png, ...); --tts: the WAV file (default: output.wav)")
    return p


def prompt_text(args: argparse.Namespace) -> str:
    """The prompt of ``-p``, or the contents of ``-f``; "" for a transcription (``--audio`` alone)."""
    if args.file:
        with open(args.file) as f:
            return f.read()
    if args.prompt is None:
        if not getattr(args, "audio", None):
            raise ValueError("a prompt: -p or -f (or --audio files to transcribe)")
        return ""
    return args.prompt


def fail(error: object) -> NoReturn:
    """Exit with ``error`` as the tool's message."""
    sys.exit(f"artlite-cli: {error}")


def loaded(args: argparse.Namespace, model: Model, npu: NpuModel, t0: float, what: str) -> None:
    """The line to stderr that a model is loaded (``t0``: the start of its opening), ``what`` it is loaded for."""
    sys.stderr.write(f"{os.path.basename(args.model)} ({model.name}): {what}; loaded in {time.perf_counter() - t0:.1f} s: "
                     f"{npu.describe()}{memory_note()}\n")


def image_options(args: argparse.Namespace) -> dict[str, object]:
    """The image options given on the command line, by the pipelines' ``txt2img`` names (``IMAGE_OPTIONS``)."""
    width, height = args.width, args.height
    if args.size is not None:
        if width is not None or height is not None:
            raise ValueError("--size or -W / -H, not both")
        width, height = args.size
    given = {"negative_prompt": args.negative_prompt, "steps": args.steps, "cfg_scale": args.cfg_scale,
             "sampler": args.sampler, "shift": args.shift, "seed": args.seed, "width": width, "height": height,
             "images": args.batch_count, "uncond_skip_layers": args.uncond_skip_layers, "slg_layers": args.slg_layers,
             "slg_scale": args.slg_scale, "slg_start": args.slg_start, "slg_stop": args.slg_stop}
    return {k: v for k, v in given.items() if v is not None}


def output_paths(output: str, n: int) -> list[str]:
    """The PNG files of n images: ``output``, or ``<stem>_1.png``, ``<stem>_2.png``, ... (sd-cli's names)."""
    if n == 1:
        return [output]
    stem, ext = os.path.splitext(output)
    return [f"{stem}_{k}{ext or '.png'}" for k in range(1, n + 1)]


def generate_image(args: argparse.Namespace) -> None:
    """Text to images with a diffusers pipeline: the request checked before the load, the PNGs to ``-o``, the load
    times, the prompt's tokens, each phase's time and the seed to stderr."""
    name = os.path.basename(os.path.normpath(args.model))
    try:
        options = image_options(args)
        text = prompt_text(args)
        cls = pipeline_class(args.model)
        takes = inspect.signature(cls.txt2img).parameters
        if unknown := [IMAGE_OPTIONS[k] for k in options if k not in takes]:
            raise ValueError(f"{cls.name} has no option {', '.join(unknown)}")
        load = {"text_encoder": args.text_encoder} if args.text_encoder else {}
        if load and "text_encoder" not in inspect.signature(cls).parameters:
            raise ValueError(f"{cls.name} has no option --text-encoder")
        pipe = cls(args.model, **load)
        checks = inspect.signature(pipe.check_request).parameters
        pipe.check_request(**{k: v for k, v in options.items() if k in checks})
        t0 = time.perf_counter()
        backend = pipe.load()
    except (OSError, ValueError, NotImplementedError, HeapFullError) as e:
        fail(e)
    except KeyboardInterrupt:
        fail("interrupted")
    parts = getattr(backend, "load_times", {})
    sys.stderr.write(f"{name} ({pipe.name}): loaded in {time.perf_counter() - t0:.1f} s"
                     + (f" ({', '.join(f'{k} {v:.1f} s' for k, v in parts.items())})" if parts else "")
                     + f"{memory_note()}\n")
    tty = sys.stderr.isatty()

    def progress(step: int, steps: int) -> None:
        if tty:
            sys.stderr.write(f"\rstep {step}/{steps}" + ("\n" if step == steps else ""))
            sys.stderr.flush()

    try:
        out = pipe.txt2img(text, progress=progress, **options)
    except (ValueError, HeapFullError) as e:  # (HeapFullError: an NPU driver's device heap too small for a program)
        fail(e)
    except KeyboardInterrupt:  # (between dispatches: none left running, ``dit.NpuDit``)
        fail("interrupted")
    paths = output_paths(args.output or "output.png", len(out.images))
    try:
        for path, image in zip(paths, out.images, strict=True):
            write_png(path, image)
    except OSError as e:
        fail(e)
    o = out.params
    used, total = out.tokens[0]
    if total > used:
        sys.stderr.write(f"artlite-cli: warning: the prompt has {total} tokens: the text encoder reads its first {used}\n")
    asked = f"; {o['steps']} asked, the snapped grid runs {out.steps}" if out.steps != o["steps"] else ""
    guide = [o["sampler"], f"cfg scale {o['cfg_scale']:g}"]
    if "shift" in o:
        guide.append(f"shift {o['shift']:g}")
    if o.get("slg_layers") and o.get("slg_scale"):
        guide.append(f"skip-layer guidance {o['slg_scale']:g} on {','.join(map(str, o['slg_layers']))}")
    per = (out.t_steps - out.t_first) / (out.steps - 1) if out.steps > 1 else out.t_steps
    sys.stderr.write(f"prompt: {total} tokens\n"
                     f"text encoder: {out.t_text:.2f} s; {out.steps} step{'s' * (out.steps > 1)} ({', '.join(guide)}{asked}): "
                     f"{out.t_steps:.2f} s (the first {out.t_first:.2f} s, then {per:.2f} s per step); VAE decoder: "
                     f"{out.t_vae:.2f} s\n"
                     f"{', '.join(paths)}: {o['width']}x{o['height']}, seed {out.seed}\n")


def speak(args: argparse.Namespace, options: dict[str, object]) -> None:
    """``--tts``: the text spoken (``Lfm.tts``) into the WAV file -o; the frames and times to stderr."""
    from .lfm3a.speech import SR, SpeechStats, wav

    out = args.output or "output.wav"
    t0 = time.perf_counter()
    try:
        model = open_model(args.model, **options)
        if not model.capabilities.speech:
            raise ValueError(f"{model.name}: no speech output (LFM3-Audio's model and its mmproj)")
        npu = model.load(capacity=args.ctx_size or 4096, prefill=not args.no_prefill)
    except (OSError, ValueError, NotImplementedError) as e:
        fail(e)
    loaded(args, model, npu, t0, "speech")
    st, chunks, first = SpeechStats(), [], None
    t0 = time.perf_counter()
    try:
        for y in model.tts(args.tts, voice=args.voice, language=args.language or "en", seed=args.seed,
                           max_frames=args.n_predict if args.n_predict > 0 else 512, stats=st):
            if first is None and len(y):
                first = time.perf_counter() - t0
            chunks.append(y)
    except ValueError as e:
        fail(e)
    dt = time.perf_counter() - t0
    y = np.concatenate(chunks)
    with open(out, "wb") as f:
        f.write(wav(y, SR))
    audio = len(y) / SR
    sys.stderr.write(f"{out}: {st.frames} frames, {audio:.2f} s of speech ({SR} Hz) in {dt:.2f} s (real time x"
                     f"{audio / dt if dt else 0:.2f}), first audio after {first or 0:.2f} s; per frame: the depthformer "
                     f"{1e3 * st.t_depth / max(st.frames, 1):.1f} ms, the model's step {1e3 * st.t_steps / max(st.frames, 1):.1f} "
                     f"ms, the codec {1e3 * st.t_codec / max(st.frames, 1):.1f} ms\n")


def voice_reply(args: argparse.Namespace, options: dict[str, object]) -> None:
    """``--speak``: a spoken reply (``Lfm.voice_reply``) to -p / -f and the --audio files: its text to stdout as it comes,
    its speech into the WAV file; the frames and times to stderr."""
    from .lfm3a.speech import SR, SpeechStats, wav

    t0 = time.perf_counter()
    try:
        model = open_model(args.model, **options)
        if not model.capabilities.speech:
            raise ValueError(f"{model.name}: no speech output (LFM3-Audio's model and its mmproj)")
        text = prompt_text(args) if args.prompt is not None or args.file else ""
        content = media_parts(images=args.image, videos=args.video, audio=args.audio)
        if text:
            content.append({"type": "text", "text": text})
        if not content:
            raise ValueError("--speak answers -p / -f, or --image, --video, --audio files")
        msgs = ([{"role": "system", "content": args.system_prompt}] if args.system_prompt else []) + \
            [{"role": "user", "content": content}]
        npu = model.load(capacity=args.ctx_size or 8192, prefill=not args.no_prefill)
    except (OSError, ValueError, NotImplementedError) as e:
        fail(e)
    loaded(args, model, npu, t0, "a spoken reply")
    st, chunks, dec = SpeechStats(), [], StreamDecoder(model.tokenizer)
    t0, first = time.perf_counter(), None
    for kind, x in model.voice_reply(msgs, seed=args.seed, stats=st):
        if kind == "text":
            print(dec.feed(x), end="", flush=True)
        elif len(x):
            first = first if first is not None else time.perf_counter() - t0
            chunks.append(x)
    print(flush=True)
    dt = time.perf_counter() - t0
    y = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    with open(args.speak, "wb") as f:
        f.write(wav(y, SR))
    sys.stderr.write(f"{args.speak}: {st.frames} frames, {len(y) / SR:.2f} s of speech in {dt:.2f} s, first audio after "
                     f"{first or 0:.2f} s\n")


def live(args: argparse.Namespace, options: dict[str, object]) -> None:
    """``--live``: each --audio file as a stream (``models.lfm3a.live``), pushed 0.1 s at a time; the text to stdout,
    the chunks' times to stderr."""
    from .lfm3a.host import HOP, STRIDE
    from .lfm3a.live import CHUNK_ROWS, LiveAsr

    row = STRIDE * HOP  # (samples of a row)

    if not args.audio or args.prompt is not None or args.file:
        fail("--live transcribes --audio files (no -p / -f)")
    t0 = time.perf_counter()
    try:
        model = open_model(args.model, **options)
        if model.audio is None:
            raise ValueError("--live needs the model's speech encoder (--mmproj: LFM3-Audio's)")
        clips = [load_audio(a) for a in args.audio]
        npu = model.load(capacity=args.ctx_size or 2048, prefill=not args.no_prefill)
        asr = LiveAsr(model, npu, model.audio.encoder)
    except (OSError, ValueError, NotImplementedError) as e:
        fail(e)
    npu.prepare(64)
    loaded(args, model, npu, t0, "live ASR")
    step = SR // 10
    for x in clips:
        asr.start()
        lat: list[float] = []  # (realtime: from the end of the audio a chunk's rows need to its text)
        t_npu, cpu0 = npu.t_npu, time.process_time()
        t0 = time.perf_counter()
        for i in range(0, len(x), step):
            if args.live == "realtime":
                time.sleep(max(0.0, t0 + (i + step) / SR - time.perf_counter()))
            n = asr.chunks
            print(asr.push(x[i:i + step]), end="", flush=True)
            if args.live == "realtime" and asr.chunks > n:
                lat.append(time.perf_counter() - t0 - min(len(x), row * asr.stream.taken + N_FFT - HOP) / SR)
        print(asr.end(), flush=True)
        dt, audio, cpu = time.perf_counter() - t0, len(x) / SR, time.process_time() - cpu0
        st = asr.stream
        busy = st.t_encode + npu.t_npu - t_npu
        sys.stderr.write(f"\n{audio:.1f} s of audio in {dt:.2f} s: {asr.chunks} chunks of {CHUNK_ROWS} rows (0.96 s); "
                         f"the encoder: {st.dispatches} dispatches in {st.t_encode:.2f} s; the text: {asr.t_text:.2f} s; "
                         f"the NPU busy {busy:.2f} s ({100 * busy / audio:.1f}% of the audio's time), the host's CPU "
                         f"{cpu:.2f} s ({100 * cpu / audio:.1f}%)"
                         + (f"; latency: median {1e3 * sorted(lat)[len(lat) // 2]:.0f} ms, max {1e3 * max(lat):.0f} ms"
                            if lat else "") + "\n")


def main(argv: list[str] | None = None) -> None:
    args = arg_parser().parse_args(argv)
    if stale := stale_install():
        sys.stderr.write(f"artlite-cli: warning: {stale}\n")
    performance_mode(lambda line: sys.stderr.write(line + "\n"))
    if is_diffusers(args.model):
        generate_image(args)
        return
    args.seed = SEED if args.seed is None else args.seed
    seed(args.seed)
    name = os.path.basename(args.model)
    t0 = time.perf_counter()
    options = {"kv_k": args.kv_k, "mmproj": args.mmproj, "max_slices": args.max_slices,
               "image_min_tokens": args.image_min_tokens, "image_max_tokens": args.image_max_tokens,
               "moe_slots": args.moe_slots, "moe_sidecar": args.moe_sidecar, "moe_direct": args.moe_direct,
               "moe_sidecar_drop": args.moe_sidecar_drop, "moe_sidecar_nocrc": args.moe_sidecar_nocrc,
               "moe_les": args.moe_les, **spec_options(args)}
    options = {k: v for k, v in options.items() if v is not None}  # (``open_model``'s)
    variables = {k: v for k, v in args.chat_template_kwargs.items() if k not in TEMPLATE_RESERVED} | \
        ({} if args.reasoning_effort == "default" else {"reasoning_effort": args.reasoning_effort})
    if args.live:
        live(args, options)
        return
    if args.tts is not None:
        speak(args, options)
        return
    if args.speak:
        voice_reply(args, options)
        return
    try:
        text = prompt_text(args)
        template = template_option(args.chat_template, args.chat_template_file)
        model = open_model(args.model, chat_template=template, **options)
        if not model.generates:
            raise NotImplementedError(f"{os.path.basename(args.model)}: an embedding, rerank or decision model, "
                                      f"without text generation (artlite-server's routes read it out)")
        if "reasoning_effort" in variables:  # (the template's spelling of a level: ``Model.efforts``)
            variables["reasoning_effort"] = model.efforts.get(variables["reasoning_effort"], variables["reasoning_effort"])
        budget = max(args.n_predict, 0)
        if args.audio and not (args.image or args.video or args.system_prompt) and args.prompt is None and not args.file:
            # (a transcription: the model's ASR prompt; room for its transcripts where -n gives none)
            clips = [load_audio(a) for a in args.audio]
            turns = model.transcription(media_parts(audio=clips), language=args.language)
            prompts = [model.chat(m, think=args.think, variables=variables) for m in turns]
            base, rate = model.transcript_tokens
            budget = budget or base + rate * max(len(c) for c in clips) // SR
        else:
            prompts = [model.prompt(text, system=args.system_prompt, raw=args.raw, think=args.think, images=args.image,
                                    audio=args.audio, videos=args.video, variables=variables)]
        ids = prompts[0]
        # (as the prompt says where the template decided: its inline tags over --think)
        think = args.think if args.raw else structured.prompt_thinks(model.tokenizer, token_ids(ids), model.reasoning,
                                                                     args.think, blocks=model.blocks)
        sampling = model.sampling(think=think)
        given = {"temp": args.temp, "top_k": args.top_k, "top_p": args.top_p, "repeat_penalty": args.repeat_penalty,
                 "repeat_last_n": args.repeat_last_n, "presence_penalty": args.presence_penalty,
                 "frequency_penalty": args.frequency_penalty}
        sampling = dataclasses.replace(sampling, **{k: v for k, v in given.items() if v is not None})
        if args.greedy:
            sampling = dataclasses.replace(sampling, temp=0.0)
        constraint = structured.from_args(args)
        mask = None
        if constraint is not None:  # (the answer's: after the thought; not a raw prompt's)
            v = structured.vocab(model.tokenizer, int(getattr(getattr(model, "cfg", None), "vocab_size", 0)),
                                 sorted(model.eos_token_ids), markers=list(model.marks.ids))
            opened = not args.raw and model.reasoning is not None and \
                structured.ends_inside(model.tokenizer, token_ids(ids), model.reasoning[0])
            # (a model of blocks: the grammar holds its whole turn, its thoughts too)
            c = structured.compiled(constraint, v, blocks=None if args.raw else model.blocks)
            thought = None if c.turn else structured.thought_of(model.reasoning, model.tokenizer, opened=opened,
                                                                think=think and not args.raw, marks=model.marks)
            mask = structured.GrammarMask(v, c.grammar, thought=thought, digits=constraint.json, opens=c.opens)
    except jinja2.TemplateError as e:  # (the template refuses the prompt or a variable)
        fail(f"the chat template failed: {e}")
    except (OSError, ValueError, NotImplementedError) as e:
        fail(e)
    if model.vision is not None and (args.image or args.video):
        v = model.vision
        what = ", ".join(f"{n} {k}" for n, k in ((len(args.image), "image(s)"), (len(args.video), "video(s)")) if n)
        sys.stderr.write(f"{what}: {v.entries} entries through the encoder in {v.t_encode:.2f} s "
                         f"({1e3 * v.t_encode / max(v.entries, 1):.0f} ms each)\n")
    if model.audio is not None and args.audio:
        a = model.audio
        sys.stderr.write(f"{len(args.audio)} audio clip(s) through the encoder in {a.t_encode:.2f} s\n")
    longest = max(len(p) for p in prompts)
    capacity = args.ctx_size or auto_capacity(longest + budget)
    if longest >= capacity:
        fail(f"a prompt of {longest} tokens does not fit a KV cache of {capacity} positions")
    try:
        npu = model.load(capacity=capacity, prefill=not args.no_prefill)
    except NotImplementedError as e:
        fail(f"{name}: not supported yet: {e}")
    npu.lookup = not args.no_lookup
    if args.spec_draft_n_max is not None:
        npu.DRAFTS = min(npu.DRAFTS, args.spec_draft_n_max)
    npu.prepare(longest)
    loaded(args, model, npu, t0, " + ".join(str(len(p)) for p in prompts) + " prompt tokens")
    for k, ids in enumerate(prompts):  # (a transcription's conversations one after another, each from an empty cache)
        if k:
            npu.reset()
        out = StreamDecoder(model.tokenizer)
        t0 = time.perf_counter()
        logits = npu.forward(ids)
        t1 = time.perf_counter()
        npu_s, host_s, passes = npu.t_npu, npu.t_host, npu.dispatches
        n = 0
        for token in npu.generate(logits, args.n_predict, sampling, ids, mask):
            n += 1
            if token not in model.eos_token_ids:
                print(out.feed(token), end="", flush=True)
        t2 = time.perf_counter()
        passes = max(npu.dispatches - passes, 1)
        host = f", {(npu.t_host - host_s) / passes * 1e3:.1f} ms of host inputs each" if npu.t_host > host_s else ""
        if len(prompts) > 1:  # (a transcript a line)
            print(flush=True)
        sys.stderr.write(f"\n\nprompt: {len(ids)} tokens in {t1 - t0:.2f} s ({len(ids) / (t1 - t0):.1f} tokens/s); "
                         f"generation: {n} tokens in {t2 - t1:.2f} s ({n / max(t2 - t1, 1e-9):.2f} tokens/s): {passes} "
                         f"dispatches of {(npu.t_npu - npu_s) / passes * 1e3:.1f} ms{host}"
                         f"{'; ' + npu.stats() if npu.stats() else ''}\n")


if __name__ == "__main__":
    main()
