"""A model on the NPU as the tools and the server drive it (``NpuModel``: a prompt's logits, steps, the generation loop,
a sequence's state as host copies: ``Checkpoint`` and the KV records) and the default KV cache capacity."""

import contextlib
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .sampling import Mask, Penalties, Probs, Sampling
from .sequence import Sequence as Tokens

if TYPE_CHECKING:
    from artlite.decode.model import HostRecords


def auto_capacity(tokens: int) -> int:
    """KV cache positions for a session of ``tokens`` (prompt and generated), with room for a prefill's padded last
    chunk, in whole 4096s (no design depends on the capacity: a cache holds what its session needs)."""
    return -(-(max(tokens, 1) + 256) // 4096) * 4096


@dataclass(eq=False)
class Checkpoint:
    """A sequence's state at ``position`` as host copies (``NpuModel.checkpoint``): what continuing from there needs
    besides the KV caches' records of the positions before it; ``nbytes`` of host memory."""

    position: int
    state: Any
    nbytes: int


class NpuModel:
    """A model on the NPU. ``forward`` runs a prompt after the cached positions and returns its last token's logits,
    ``step`` / ``top_k`` run one token; ``generate`` samples from them. ``t_npu``: seconds in dispatches, ``t_host``:
    host work on their inputs, ``dispatches``: their count.

    A sequence's state as host copies (a prompt cache's): ``checkpoint`` / ``restore`` (the state at a position besides
    the KV records), ``read_records`` / ``write_records`` (the records of positions).

    A model that holds several sequences is one of its ``lanes`` (the model per sequence: each a model as this one,
    driven by one thread at a time); ``device`` gives a caller the NPU between their dispatches."""

    cfg: Any  # the model file's configuration (``artlite.model_config``: ``hidden_size``, ``rms_norm_eps``, ...)
    capacity: int  # KV cache positions
    position: int  # cached positions
    eos_token_ids: tuple[int, ...] | set[int]
    prefill: Any = None  # the chunk prefill (an ``artlite.prefill.chunks.ChunkPrefill``), or None: prompts as steps
    t_npu = t_host = 0.0
    dispatches = 0
    drafted = accepted = 0  # draft tokens run and accepted (of every drafter; 0: a model without drafts)
    recurrent = False  # positions are kept only where a checkpoint was taken (states that hold the whole sequence)
    group = 1  # ``rewind`` and a ``restore`` without a checkpoint land on its multiples
    causal = True  # False: a prompt's every token sees all of them (vllm-d3's decision models): one chunk from position
    # 0, no decode steps (``readouts`` only)
    generates = True  # False: a readout model's (``models.readouts.readout_model``: its image holds no LM head): its
    # prompts' rows only (``outputs``, ``readouts``), no logits, no tokens
    DRAFTS = 0  # draft tokens per step at most (0: steps of one token)
    failed = False  # a dispatch failed and the sequence has not started over (``recover``): the model's calls raise
    # A prompt's caller's, or None: a model whose chunks take seconds (``ChunkPrefill.HALTS``) calls it inside a chunk,
    # between its dispatches, with the chunk's size. What it raises stops the prompt there, with ``position`` at the
    # chunk's start and the states and rings past a checkpoint unknown: the caller restores one, or resets.
    halt: Callable[[int], None] | None = None
    # A model that ``saves`` leaves checkpoints inside a prompt: a prompt's caller sets ``save_at``, the positions it
    # wants them at, and ``on_saved``, which takes each one as the prompt passes it (the prompt does not stop there for
    # its caller; where no chunk can leave one inside, the model splits its chunks there).
    saves = False
    save_at: Collection[int] = ()
    on_saved: Callable[[Checkpoint], None] | None = None
    lookup: bool  # drafts from the context (``configure``; a model on an overlay: ``SpeculativeMixin``'s)
    # another hardware context ran on the device (``Model.vision_ran``; ``OverlayModel.stale``)
    stale: Callable[[], None]

    @property
    def lanes(self) -> "tuple[NpuModel, ...]":
        """The model per sequence it holds: itself, and with several sequences each other one's."""
        return (self,)

    def configure(self, *, lookup: bool, drafts: int | None) -> None:
        """A tool's drafting options on every lane: prompt lookup, and at most ``drafts`` draft tokens a step."""
        for lane in self.lanes:
            lane.lookup = lookup
            if drafts is not None:
                lane.DRAFTS = min(lane.DRAFTS, drafts)

    def device(self) -> contextlib.AbstractContextManager[None]:
        """The NPU to the caller alone (a context): no dispatch of the model's other lanes runs inside (what runs
        another hardware context on the device, an encoder, takes it)."""
        return contextlib.nullcontext()

    def prepare(self, prompt_len: int, *, later: list[Callable[[], None]] | None = None) -> None:
        """Compile and open what a prompt of ``prompt_len`` tokens and the generation after it need (before they are
        timed). ``later``: takes the builds of what else a step makes at its first use, a call each, to run on the
        model's thread between the steps (a server: while no request waits)."""

    def describe(self) -> str:
        """What the model holds in memory (weights, caches)."""
        raise NotImplementedError

    def stats(self) -> str:
        """More of its generation's statistics for the report (e.g. draft tokens), or ""."""
        return ""

    def reset(self) -> None:
        """Forget the cached positions: a new sequence."""
        raise NotImplementedError

    def recover(self) -> None:
        """After a failure on the device, whose state is unknown then: start over (``reset``)."""
        self.reset()

    def idle(self) -> None:
        """The reader of a generation's tokens stopped reading (a stop string, a forced opener next; the generator may
        stay suspended): a model that waits for the generation's next step before it runs others' need not."""

    def rewind(self, n: int) -> int:
        """Keep at most the first ``n`` cached positions (a prompt cache: a new prompt continues from the prefix it
        shares with the cached tokens) and return how many it kept; this default keeps none (``reset``)."""
        self.reset()
        return 0

    def forward(self, tokens: list[int] | Tokens, *, progress: Callable[[int], None] | None = None) -> np.ndarray:
        """Run tokens after the cached positions: the logits (vocab,) fp32 of the last. ``progress``: called with the
        number of tokens done as they run (an exception it raises stops the prompt between dispatches, the positions
        run so far cached)."""
        raise NotImplementedError

    def prompt(self, tokens: list[int] | Tokens, *, logits: bool = False,
               progress: Callable[[int], None] | None = None) -> np.ndarray | None:
        """Run tokens after the cached positions (``forward``); ``logits``: return the last one's."""
        out = self.forward(tokens, progress=progress)
        return out if logits else None

    def outputs(self, tokens: list[int] | Tokens, at: Sequence[int] | None = None, *,
                progress: Callable[[int], None] | None = None, sets: Sequence[int] | None = None) -> np.ndarray:
        """Run tokens (ids, or a ``sequence.Sequence``: images' rows among them) after the cached positions
        (``prompt``) and return the last layer's outputs (len(at), hidden) fp32 of the tokens at indices ``at``
        (negative: from the end; None: every token), output-normed (the LM head's input): a readout's rows (embeddings, a classifier's or the LM head's rows on the host: ``models.readouts``).
        ``sets`` (a non-causal model whose prefill reads sets: LFM3's d1): the prompt as a state and questions after it,
        bounds (S, e1, .., en): the state's tokens 0 .. S - 1 see every token on the non-causal layers, question k's
        (e(k-1) .. ek - 1, e0 = S) see the state's and question k's; None: every token sees every token."""
        raise NotImplementedError(f"{type(self).__name__} has no readouts")

    packs = False  # whether ``readouts`` packs inputs into prefill chunks (a readout model's prefill)
    lead_tokens = 0  # the length of a ``readouts`` lead that may run inside its first packed chunk (0: none)

    def readouts(self, inputs: list[list[int] | Tokens], at: list[np.ndarray], *, lead: list[int] | None = None,
                 sets: list[Sequence[int] | None] | None = None, progress: Callable[[int], None] | None = None
                 ) -> list[np.ndarray]:
        """Several inputs' output rows (each as ``outputs`` returns them): each input's tokens after the cached positions
        (a prefix every one of them continues; ``lead``: tokens of it not cached yet, run first; ``sets``: each one's
        as ``outputs`` takes them); the model is left at the prefix's end. ``progress``: called between the dispatches
        with the tokens done of what runs (an exception it raises stops the readouts there, the positions unknown).
        This default runs them one after another from a checkpoint there."""
        if lead:
            self.outputs(lead, [-1], progress=progress)
        p = self.position
        cp = self.checkpoint() if p else None
        out = []
        for k, (ids, rows) in enumerate(zip(inputs, at, strict=True)):
            self.restore(p, cp)
            out.append(self.outputs(ids, rows, progress=progress, **({"sets": sets[k]} if sets is not None else {})))
        self.restore(p, cp)
        return out

    def readout_seconds(self, lengths: list[int], position: int = 0) -> float | None:
        """Estimated seconds of ``readouts`` of inputs of ``lengths`` tokens after ``position`` (None: no estimate); this
        default: each alone (``prompt_seconds``)."""
        t = [self.prompt_seconds(n, position) for n in lengths]
        known = [x for x in t if x is not None]
        return None if len(known) < len(t) else sum(known)

    def prompt_seconds(self, n: int, position: int = 0) -> float | None:
        """Estimated seconds of a prompt of n tokens from ``position`` (None: no estimate)."""
        return None

    def resume_seconds(self, n: int, position: int) -> float | None:
        """Estimated seconds of a prompt of n tokens from ``position`` as ``prompt`` runs it, its decode steps counted
        (None: no estimate): what a prompt cache weighs to pick the position a model that ``saves`` goes on from."""
        return None

    def checkpoint(self) -> Checkpoint:
        """The state at the current position that continuing from it needs besides the KV caches' records of the
        positions before it (any position: inside a cache group, after a step whose drafts were rejected)."""
        raise NotImplementedError

    def restore(self, position: int, checkpoint: Checkpoint | None = None) -> None:
        """Continue from ``position``: the caches hold the records of the positions before it (this sequence's, or
        ``write_records``'), ``checkpoint`` (taken there) the rest of the state; without one, a position a rewind
        lands on (a multiple of ``group``; of a recurrent model: 0, a new sequence)."""
        raise NotImplementedError

    @property
    def record_bytes(self) -> float:
        """Bytes of ``read_records``' copies per position (whole groups aside): what a prompt cache's RAM holds per
        position of a saved sequence."""
        raise NotImplementedError

    def read_records(self, start: int, end: int) -> "list[HostRecords]":
        """Host copies of the KV caches' records of positions start .. end - 1 (whole groups; one per cache: the
        model's, a drafter's)."""
        raise NotImplementedError

    def write_records(self, records: "list[HostRecords]", start: int, end: int) -> None:
        """The caches' records of positions start .. end - 1 from ``read_records``' copies (which hold them)."""
        raise NotImplementedError

    def step(self, token: int) -> np.ndarray:
        """Run ``token`` at the next position: the logits (vocab,) of the next token."""
        raise NotImplementedError

    def top_k(self, token: int, k: int, penalties: Penalties | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Run ``token`` at the next position: the ``k`` largest logits of the next token (fp32, descending) and their
        token ids (``penalties``: of the penalized logits)."""
        raise NotImplementedError

    def generate(self, logits: np.ndarray, max_tokens: int, sampling: Sampling, prompt: Sequence[int] = (),
                 mask: Mask | None = None, probs: Probs | None = None, *, drafts: int | None = None) -> Iterator[int]:
        """Sample up to ``max_tokens`` tokens (< 0: no limit) after the cached positions; ``logits``: of the last
        cached one; ``prompt``: the prompt's tokens (the penalties' first); ``mask``: the tokens each may be (told
        each token as it is sampled); ``probs``: told each choice before its token is yielded (``logprobs``);
        ``drafts``: draft tokens per step at most in this generation, up to ``DRAFTS`` (None: ``DRAFTS``). Ends after
        an end-of-sequence token or when the cache is full."""
        raise NotImplementedError
