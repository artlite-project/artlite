import hashlib
import inspect
import os
import shutil
from collections.abc import Callable, Iterable, Iterator, Sequence
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16

from models.sampling import Penalties, Sampling

# CPU reference results of the slow tests (whole-model logits), cached across runs in a folder per model: gitignored
REFS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "refs")
REFRESH_REFS = False  # --refresh-refs (conftest): recompute and overwrite the cached references
# the long-prompt corpus (gitignored): tests/datasets/fetch_datasets.py fetches it
ESSAYS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets", "paul_graham_essays")


def to_numpy(t: torch.Tensor) -> np.ndarray:
    """A CPU tensor as a numpy array (bf16 as ``ml_dtypes.bfloat16``, through an int16 view; no copy when contiguous):
    what the runtime API (``artlite.from_numpy``, ``op.run``, ``FusedOperator.get_buffer``) takes."""
    t = t.detach().contiguous()
    return t.view(torch.int16).numpy().view(bfloat16) if t.dtype == torch.bfloat16 else t.numpy()


def to_torch(a: np.ndarray) -> torch.Tensor:
    """A numpy array as a CPU tensor sharing its memory (``ml_dtypes.bfloat16`` as torch.bfloat16, through an int16
    view): the runtime API's results (``Tensor.numpy()``, ``op.run``) in the torch references."""
    a = np.asarray(a)
    return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16) if a.dtype == bfloat16 else torch.from_numpy(a)


def as_torch(x: torch.Tensor | np.ndarray) -> torch.Tensor:
    """A tensor of a torch reference's or a runtime result's values (``to_torch``; a tensor as it is)."""
    return to_torch(x) if isinstance(x, np.ndarray) else x


def normalized(pixels: np.ndarray, mean: Sequence[float] = (0.5,) * 3, std: Sequence[float] = (0.5,) * 3
               ) -> np.ndarray:
    """uint8 pixels (H, W, 3) -> an image encoder's input (3, H, W) float32: (p / 255 - mean) / std (llama.cpp's; the
    NPU encoders fold it into their patch weights)."""
    x = pixels.transpose(2, 0, 1).astype(np.float32) / np.float32(255)
    return (x - np.float32(mean)[:, None, None]) / np.float32(std)[:, None, None]


def essay(name: str) -> str:
    """The text of one essay of the long-prompt corpus, or skip the test if the corpus was not fetched."""
    path = os.path.join(ESSAYS_DIR, name)
    if not os.path.exists(path):
        pytest.skip(f"{path} missing: run tests/datasets/fetch_datasets.py")
    with open(path) as f:
        return f.read()


def image_messages(image: str | None) -> list[dict[str, object]]:
    """The media tests' chat prompt: an essay paragraph, the image (``image``: its file, as the app's image part; None:
    the template's part alone), more essay and the question."""
    words = essay("founders.txt").split()
    before, after = " ".join(words[:90]), " ".join(words[90:300]) + "\n\nDescribe the image."
    img = {"type": "image"} | ({"image": image} if image else {})
    return [{"role": "user", "content": [{"type": "text", "text": before}, img, {"type": "text", "text": after}]}]


def essays() -> str:
    """The whole corpus: the essays concatenated sorted by file name."""
    names = sorted(n for n in os.listdir(ESSAYS_DIR) if n.endswith(".txt")) if os.path.isdir(ESSAYS_DIR) else []
    if not names:
        pytest.skip(f"{ESSAYS_DIR} missing: run tests/datasets/fetch_datasets.py")
    return "".join(essay(n) for n in names)


# synthetic videos (``video_file``): name -> (size, rate, seconds, audio, the video stream's start); "astronaut": the
# README's astronaut picture panned and zoomed, a LibriSpeech clip (6930-75918-0001, 14.2 s) as its soundtrack (none in
# "astronaut-silent")
VIDEOS = {
    "odd-25fps": ("320x240", "25", 2.6, True, 0.0),  # (5 frames: an odd last pair)
    "ntsc-start": ("640x360", "30000/1001", 6.5, True, 0.5),  # (a fractional rate; the video starting at 0.5 s)
    "short": ("200x120", "10", 1.0, True, 0.0),  # (4 frames at least)
    "big-1080p": ("1920x1080", "30", 7.0, True, 0.0),  # (14 frames over the pixel bound: scaled down)
    "silent": ("480x272", "24", 4.0, False, 0.0),  # (no audio stream)
    "cut": ("320x240", "10", 8.0, True, 0.0),  # (cut without encoding: fewer frames shown than stored, an odd count)
    "astronaut": ("960x540", "25", 14.2, True, 0.0),
    "astronaut-silent": ("960x540", "25", 14.2, False, 0.0),
    "astronaut-small": ("320x180", "25", 4.0, False, 0.0),  # (8 frames of 60 tokens: a decision's prompt)
}
ASTRONAUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "images", "sd15-astronaut.jpg")
SPEECH_CLIP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets", "librispeech", "6930-75918-0001.wav")
VIDEOS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets", "videos")


def video_file(name: str) -> str:
    """A synthetic MP4 of ``VIDEOS`` (H.264, AAC), made by ffmpeg once into ``VIDEOS_DIR`` (gitignored), named by a
    hash of its command (skip without ffmpeg)."""
    import subprocess
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("no ffmpeg / ffprobe")
    size, rate, sec, audio, start = VIDEOS[name]
    cmd = ["ffmpeg", "-v", "error", "-y"]
    if name.startswith("astronaut"):
        if audio and not os.path.exists(SPEECH_CLIP):
            pytest.skip(f"{SPEECH_CLIP} missing: run tests/datasets/fetch_datasets.py")
        w, h = size.split("x")
        pan = (f"scale=1920:-2,zoompan=z='1+0.002*on':x='iw/2-(iw/zoom/2)+2*on':y='ih/2-(ih/zoom/2)':d=1:s={w}x{h}"
               f":fps={rate}")
        cmd += ["-loop", "1", "-framerate", rate, "-i", ASTRONAUT, *(["-i", SPEECH_CLIP] if audio else []), "-t", str(sec),
                "-vf", pan]
    else:
        if start:
            cmd += ["-itsoffset", str(start)]
        cmd += ["-f", "lavfi", "-i", f"testsrc2=size={size}:rate={rate}:duration={sec}"]
        if audio:
            cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:beep_factor=4:duration={sec + start}"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"] + (["-c:a", "aac"] if audio else [])
    cut = ["-ss", "1.3", "-t", "3.8", "-c", "copy"] if name == "cut" else []
    cmd += ["-g", "30"] if cut else []
    path = os.path.join(VIDEOS_DIR, f"{name}-{hashlib.sha256(repr(cmd + cut).encode()).hexdigest()[:12]}.mp4")
    if os.path.exists(path):
        return path
    os.makedirs(VIDEOS_DIR, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp.mp4"
    if cut:
        subprocess.run([*cmd, tmp + ".whole.mp4"], check=True)
        cmd = ["ffmpeg", "-v", "error", "-y", *cut[:2], "-i", tmp + ".whole.mp4", *cut[2:]]
    subprocess.run([*cmd, tmp], check=True)
    if cut:
        os.remove(tmp + ".whole.mp4")
    os.replace(tmp, path)
    for f in os.listdir(VIDEOS_DIR):  # (the video's earlier versions)
        if f.startswith(name + "-") and len(f) == len(os.path.basename(path)) and f != os.path.basename(path):
            os.remove(os.path.join(VIDEOS_DIR, f))
    return path


def video_frames(data: bytes, info: Any, indices: list[int] | np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """``models.video.Frames``' frames at once (``info``: its ``Info``): uint8 (frames, height, width, 3)."""
    from models import video

    with video.Frames(data, info, indices, size) as fr:
        return np.stack(list(fr))


def check_param_ranges(pf: Any) -> int:
    """Every chunk size of a compiled prefill (``artlite.prefill.chunks.ChunkPrefill``) at every position the planner
    may start it (``fits``), with the tokens it takes there and with its fewest: its scratchpad parameters within the
    ranges its library's arguments allow (``ParameterScratchpad``'s check, which ``Library.set_params`` makes before a
    dispatch). A parameter's range is the tightest among the operators that read it, so a size whose operators' offsets
    fit its own arguments can still overrun another size's. Returns the chunks checked."""
    from artlite._native import ParameterScratchpad

    pad = ParameterScratchpad(np.zeros(256, np.uint32), pf.lib.build.params)
    takes_n = "n" in inspect.signature(pf.params).parameters  # (the valid tokens: a prefill whose parameters use them)
    checked = 0
    for T in pf.sizes:
        for p0 in range(0, pf.ov.max_positions - T + 1, pf.group):
            if not pf.fits(T, p0):
                continue
            m = pf.take(T, p0, T)
            for args in [(T, p0, n) for n in {m, min(m, 3)}] if takes_n else [(T, p0)]:  # (3: the GDN layers' fewest)
                for name, value in pf.params(*args).items():
                    pad.write(name, value)
            checked += 1
    return checked


def sized(base: type, sizes: tuple[int, ...]) -> type:
    """A model's prefill class ``base`` of chunks of ``sizes`` alone (its ``CHUNKS``): a test's prompt in the chunks it
    asks for, fewer designs to compile."""
    return type(base.__name__, (base,), {"CHUNKS": sizes, "__qualname__": base.__qualname__})


def run_steps(ov: Any, x: np.ndarray, p: int, sizes: Iterable[int]) -> int:
    """The rows x[p:] on an overlay (a ``ModelOverlay``) in decode steps of ``sizes`` tokens: the position after them."""
    for S in sizes:
        ov.step(x[p:p + S], p, logits=False)
        p += S
    return p


def run_prompt(ov: Any, pf: Any, x: np.ndarray, p: int) -> np.ndarray:
    """x[p:] through the chunks of a prefill (a ``ChunkPrefill`` of the overlay's), the tokens they leave as decode steps:
    the last token's logits (fp32)."""
    n = x.shape[0]
    m = 0
    for T in pf.plan(p, n - p):
        m = min(T, n - p)
        pf.run(x[p:p + m], p, T)
        p += m
    if p == n:
        return np.asarray(ov.logits_of(pf.hidden(m - 1)), np.float32)
    while p < n:
        S = min(ov.SLOTS, n - p)
        out = np.asarray(ov.step(x[p:p + S], p), np.float32)
        p += S
    return out[-1]


def spoil_kv(ov: Any) -> None:
    """The overlay's empty sequence, its caches full of wrong values (0.12 in every block), so that a record which the next
    run does not write shows."""
    ov.reset()
    ov.dev.view("KV")[:] = 123
    ov.dev.flush("KV")


def chunk_sizes(monkeypatch: pytest.MonkeyPatch, module: ModuleType, name: str, sizes: tuple[int, ...]) -> None:
    """``sized`` for the prefill class ``module.name`` as the model constructs it."""
    monkeypatch.setattr(module, name, sized(getattr(module, name), sizes))


def forced_logits(npu: Any, tokens: list[int], first: int = 0, *, batch: int = 1) -> np.ndarray:
    """Teacher-forced logits (len(tokens) - first, vocab) fp32 of tokens[first:] by an overlay model (``OverlayModel``),
    from position 0, ``batch`` tokens per dispatch."""
    npu._generating()
    npu.reset()
    npu.prompt(tokens[:first])
    # (a screened head's rows as arrays: every logit exact)
    return np.concatenate([npu.cap(np.asarray(npu.steps(tokens[i:i + batch])))
                           for i in range(first, len(tokens), batch)])


def forced_drafts(npu: Any, tokens: list[int], first: int, *, turns: Sequence[int] = (), prefill: bool = True
                  ) -> Iterator[tuple[list[int], np.ndarray]]:
    """Teacher-forced drafts of an overlay model's drafter (``SpeculativeMixin``): tokens[:first] from position 0 as
    prompts that start at 0 and at ``turns`` (a later one after the cached positions, as a chat's next turn; with
    ``prefill`` False all as decode steps), then per position of tokens[first:-1] the drafter's guesses after its token
    (``_mtp``, as a generation's round: up to ``DRAFTS``) and the model's step of the token alone (a round that keeps
    it): the guesses (of the tokens after it) and the model's logits (vocab,) fp32 of the next token. A drafter with a
    head table (``_table``) sees all the tokens first: runs over the same tokens draft from the same rows."""
    assert npu._drafting, "a drafter"
    if npu._follows:
        npu._table.see(tokens)
    npu.reset()
    pf = npu.prefill
    if not prefill:
        npu.prefill = None
    try:
        for a, b in zip((0, *turns), (*turns, first)):
            npu.prompt(tokens[a:b], logits=b == first)
    finally:
        npu.prefill = pf
    penalties = Penalties(Sampling(temp=0))
    npu._begin()
    for token in tokens[first:-1]:
        p = npu.position
        d = npu._mtp(token, npu.DRAFTS, penalties)
        logits = npu.cap(npu._verify([token], True)[0])
        npu._kept(p, [token], 1, True)
        yield d, logits


def draft_prompts(host: Any) -> dict[str, tuple[list[int], tuple[int, ...]]]:
    """The drafter gate's prompts (``draft_gate``) as a model's host side (``models.model.Model``) tokenizes them: the
    ids and where later prompts start (``forced_drafts(turns=)``). Replies that copy their context (a
    summary, a quote: the drafter attends to the prompt's positions), the quote's second half as a later prompt (decode
    steps up to a cache group, then a chunk after them), a question without context (the prefill's smallest chunks) and
    an essay to continue (no chat template)."""
    quote = host.prompt(essay("founders.txt")[:3000] + "\n\nQuote the essay's first two paragraphs exactly, then "
                        "explain their main point in one sentence.")
    return {
        "summary": (host.prompt(essay("apple.txt")[:3000] + "\n\nSummarize the essay above in a few paragraphs."), ()),
        "quote": (quote, (len(quote) // 2 | 1,)),  # (an odd position: inside a cache group)
        "question": (host.prompt("Explain how photosynthesis works in plants, step by step."), ()),
        "essay": (host.prompt(essay("gba.txt")[:3500], raw=True), ()),
    }


def draft_gate(model: Any, prompts: dict[str, tuple[list[int], tuple[int, ...]]], n: int = 128
               ) -> dict[str, np.ndarray]:
    """A drafter's teacher-forced drafts (``forced_drafts``) after each prompt through the prefill and as
    decode steps, over the model's greedy reply of up to n tokens after the decode steps' prompt (the reference the
    prefill is held to). Per path ("prefill", "steps"), per position of the replies: the tokens a round starting there
    gives (1 + the leading guesses the reply has), whether the first guess is the model's argmax and its probability
    under the model (temperature 1: a draft is kept where the sampled token is it) (positions, 3)."""
    out: dict[str, list[np.ndarray]] = {"prefill": [], "steps": []}
    for name, (ids, turns) in prompts.items():
        model.reset()
        pf, model.prefill = model.prefill, None
        try:
            reply = list(model.generate(model.forward(ids), n, Sampling(temp=0.0), ids))
        finally:
            model.prefill = pf
        seq = ids + reply
        line = f"{name}: prompt {len(ids)}, reply {len(reply)}:"
        for path, rows in out.items():
            r = []
            for q, (d, logits) in enumerate(forced_drafts(model, seq, len(ids), turns=turns,
                                                          prefill=path == "prefill")):
                after = seq[len(ids) + q + 1:]
                a = next((i for i, (x, y) in enumerate(zip(d, after)) if x != y), min(len(d), len(after)))
                r.append((1 + a, bool(d) and d[0] == int(logits.argmax()),
                          float(torch.softmax(as_torch(logits), -1)[d[0]]) if d else 0.0))
            rows.append(np.array(r, np.float64))
            line += f"  {path} " + " / ".join(f"{x:.3f}" for x in rows[-1].mean(0))
        print(line)
    got = {k: np.concatenate(v) for k, v in out.items()}
    print(f"{len(got['steps'])} positions (tokens per round / first guess the argmax / its probability): " +
          ", ".join(f"{k} " + " / ".join(f"{x:.4f}" for x in v.mean(0)) for k, v in got.items()))
    return got


def _compact(obj: Any) -> Any:
    """Tensors cloned (a view, e.g. some rows of the logits, would be saved with its whole storage)."""
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, (list, tuple)):
        return type(obj)(_compact(x) for x in obj)
    return obj


def model_key(path: str) -> tuple[str, int]:
    """A model file's identity in a reference cache key: its name and size."""
    return os.path.basename(path), os.path.getsize(path)


def model_refs(model: str) -> str:
    """The folder of a model file's cached references: ``REFS_DIR/<file name without .gguf>``."""
    return os.path.join(REFS_DIR, os.path.basename(model).removesuffix(".gguf"))


def ref_entry(model: str, name: str, key: object, version: bytes, suffix: str = "") -> str:
    """The path of a cached reference (a file or a folder): ``REFS_DIR/<model>/<name>_<hash of key>_<hash of version>
    <suffix>``. ``key``: what the reference is of (model identity, inputs); ``version``: what computes it (the
    reference's source files, the llama.cpp build), so that a new version replaces the entry of the same key
    (``stored``)."""
    k = hashlib.sha256(repr(key).encode()).hexdigest()[:16]
    v = hashlib.sha256(version).hexdigest()[:16]
    return os.path.join(model_refs(model), f"{name}_{k}_{v}{suffix}")


def source_version(sources: Iterable[str], extra: object = ()) -> bytes:
    """A reference's version: its source files' bytes and ``extra`` (e.g. ``llama_cpp.lib_identity()``)."""
    out = repr(extra).encode()
    for src in sources:
        with open(src, "rb") as f:
            out += f.read()
    return out


def hit(path: str) -> bool:
    """Whether a cached reference exists (and ``--refresh-refs`` is off); a hit marks it used: an entry's mtime is
    its last use, so ``find tests/refs -mindepth 2 -maxdepth 2 -mtime +30`` lists those no test read for 30 days."""
    if os.path.exists(path) and not REFRESH_REFS:
        os.utime(path)
        return True
    return False


def computing() -> None:
    """Before computing a missing reference: in the tests' planning process (``artlite.planning``: it runs
    the selected tests to find their designs) stop the test there, as at its first device access; the test run
    computes it."""
    from artlite import planning

    if planning.planning_active():
        raise planning.PlanStop("planning: a reference is computed by the test run")


def other_versions(path: str) -> list[str]:
    """The other versions of a reference at ``path`` (``ref_entry``: the same name and key) in its folder."""
    folder, base = os.path.split(path)
    stem, _, rest = base.rpartition("_")
    return [os.path.join(folder, f) for f in os.listdir(folder)
            if f != base and len(f) == len(base) and f.startswith(stem + "_") and f.endswith(rest[16:])]


def stored(path: str) -> None:
    """After a reference was stored at ``path`` (``ref_entry``): remove its other versions."""
    for old in other_versions(path):
        shutil.rmtree(old) if os.path.isdir(old) else os.remove(old)


def cached_ref(model: str, name: str, key: object, compute: Callable[[], Any], *, sources: Iterable[str] = (),
               version: object = ()) -> Any:
    """``compute()`` (tensors, or containers of them), cached in the ``model`` file's folder of ``REFS_DIR``
    (``ref_entry``): ``key``, what it is of (model identity, inputs); ``sources`` (the reference implementation's
    files) and ``version`` (e.g. the llama.cpp build), what computes it: a new version replaces the old result.
    ``--refresh-refs`` recomputes."""
    path = ref_entry(model, name, key, source_version(sources, version), ".pt")
    if hit(path):
        return torch.load(path)
    computing()
    out = _compact(compute())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    torch.save(out, tmp)
    os.replace(tmp, path)
    stored(path)
    return out
