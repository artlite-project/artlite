"""What a measurement of a model is, for ``artlite-bench`` and the tools that measure as it does: llama-bench's test and
its samples (``Test``, ``token_source``, ``measure``), the fields that describe the build, the machine and the file
(``environment``, ``file_info``, ``file_type_name``), and a library program's time (``loop_ms``)."""

import math
import re
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import gguf
import numpy as np

from artlite.gguf_model import GGUFFile
from artlite.hf_model import open_weights

from .hostenv import cpu_name, git, read_text
from .npu_model import NpuModel

if TYPE_CHECKING:
    from artlite.prefill.chunks import ChunkPrefill


@dataclass(frozen=True)
class Test:
    model: str  # GGUF file
    n_prompt: int
    n_gen: int
    n_depth: int

    @property
    def name(self) -> str:
        """llama-bench's: pp512, tg128, pp512+tg128, tg128 @ d4096."""
        name = "+".join(f"{kind}{n}" for kind, n in (("pp", self.n_prompt), ("tg", self.n_gen)) if n)
        return name + (f" @ d{self.n_depth}" if self.n_depth else "")


def environment() -> dict[str, object]:
    """The fields that describe the build and the machine."""
    return {"build_commit": git("rev-parse", "--short=9", "HEAD") or "unknown",
            "build_number": int(git("rev-list", "--count", "HEAD") or 0),
            "cpu_info": cpu_name(),
            "gpu_info": read_text("/sys/class/accel/accel0/device/vbnv"),  # (the device the runtime opens)
            "backends": "NPU"}


def file_type_name(ftype: object) -> str:
    """llama.cpp's name of a GGUF ``general.file_type``: Q4_0, Q4_K - Medium, BF16, ..."""
    try:
        name = gguf.LlamaFileType(int(ftype)).name.removeprefix("MOSTLY_")
    except (TypeError, ValueError):
        return "unknown"
    return re.sub(r"_K_([SML])$", lambda m: "_K - " + {"S": "Small", "M": "Medium", "L": "Large"}[m[1]], name)


def file_info(path: str, *, gguf: GGUFFile | None = None) -> tuple[dict[str, object], int]:
    """A GGUF file's fields (llama.cpp's model_type, size and parameters) and its vocabulary size; ``gguf``: the file
    already open."""
    f = gguf or open_weights(path)
    params = sum(math.prod(dims) for dims, _, _, _ in f.tensor_info.values())
    ftype = f.meta.get("general.file_type")
    bits = f.paro_bits  # (a checkpoint directory: no file type; a PARO checkpoint's bits)
    quant = file_type_name(ftype) if ftype is not None else f"PARO int{bits}" if bits else "unknown"
    info = {"model_filename": path,
            "model_type": f"{f.arch} {f.meta.get('general.size_label', f'{params / 1e9:.1f}B')} {quant}",
            "model_size": sum(nbytes or 0 for _, _, _, nbytes in f.tensor_info.values()),
            "model_n_params": params}
    return info, f.string_count("tokenizer.ggml.tokens")


def token_source(n_vocab: int, bos: list[int], rng: np.random.Generator) -> Callable[[int, int], list[int]]:
    """Random input tokens: ``(n, position)`` -> n tokens from a position, the first ``bos`` at position 0."""

    def tokens(n: int, position: int) -> list[int]:
        ids = rng.integers(n_vocab, size=n).tolist()
        return bos + ids[len(bos):] if ids and position == 0 else ids

    return tokens


def measure(npu: NpuModel, test: Test, tokens: Callable[[int, int], list[int]], *, reps: int, warmup: bool,
            progress: str | None) -> list[int]:
    """The test's samples (ns): each a prompt and / or generated tokens after the depth's prompt (not timed);
    ``tokens``: ``token_source``'s; ``progress``: the prefix of progress lines to stderr (None: none)."""

    def say(what: str) -> None:
        if progress is not None:
            sys.stderr.write(f"{progress}{what}\n")

    if test.n_gen and not npu.generates:
        raise NotImplementedError("an embedding, rerank or decision model generates no tokens: prompts only (-n 0)")
    run = npu.forward if npu.generates else lambda t: npu.outputs(t, [-1])

    for n in (test.n_depth, test.n_prompt):
        npu.prepare(n)  # (compiles before anything is timed)
    if warmup:
        npu.reset()
        if test.n_prompt:
            say("warmup prompt run")
            run(tokens(test.n_prompt, 0))
        if test.n_gen:
            say("warmup generation run")
            npu.top_k(tokens(1, npu.position)[0], 1)
    samples = []
    for r in range(1, reps + 1):
        npu.reset()
        if test.n_depth:
            say(f"depth run {r}/{reps}")
            run(tokens(test.n_depth, 0))
        prompt, gen = tokens(test.n_prompt, test.n_depth), tokens(test.n_gen, test.n_depth + test.n_prompt)
        t0 = time.perf_counter_ns()
        if prompt:
            say(f"prompt run {r}/{reps}")
            run(prompt)
        if gen:
            say(f"generation run {r}/{reps}")
        for token in gen:
            npu.top_k(token, 1)
        samples.append(time.perf_counter_ns() - t0)
    return samples


def loop_ms(pf: "ChunkPrefill", prog: list, seconds: float) -> float:
    """The median ms of a library program run for ``seconds`` (after one run), in pieces of at most 400 items."""
    bufs = list(pf.ov.dev.buffers.values())
    splits = list(range(400, len(prog), 400))
    pf.lib.run(prog, splits=splits, bufs=bufs)
    t = []
    end = time.perf_counter() + seconds
    while time.perf_counter() < end or len(t) < 3:
        t0 = time.perf_counter()
        pf.lib.run(prog, splits=splits, bufs=bufs)
        t.append(time.perf_counter() - t0)
    return statistics.median(t) * 1e3
