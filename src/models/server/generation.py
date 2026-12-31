"""One job's generation on the engine's worker (``Generation``): the prompt from what the prompt cache keeps (in parts
for a recurrent model's checkpoints), then the tokens, each through the stop strings, the thought split and the tool
call parser into the job's events, and the prompt cache told what the device holds at the end.

A job that runs an answer ahead of the next request (``Job.ahead``, ``max_tokens`` 0) is a prompt like any other, with
its checkpoints and its halt inside a chunk; its end is a log line, no event. A model that does not halt inside its
chunks runs it in pieces (``_pieces``): a request that comes waits for one, not for a chunk of seconds.

Text the model did not sample is forced: a forced tool call's opener (``Calls.force``) at the prompt's end, or - after
a thought, where one may come first - after the answer began and no call did; a thought's end (llama-server's
reasoning budget, ``textflow.ThoughtBudget``: its message and the template's end of a thought) once the thought took
its tokens, after a token that is not white space, or the control route asked for it. The generation ends where every
token but the last ran, the device rewinds to there and runs the forced text."""

from __future__ import annotations

import dataclasses
import functools
import logging
import random
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..detokenizer import StreamDecoder
from ..model import Harmony
from ..sequence import Sequence
from ..structured import Ban, GrammarMask, thought_of
from .jobs import Cancelled, Delta, Done, Job, Progress, prob_entry, timings
from .textflow import (
    BlockSplitter,
    HarmonySplitter,
    HarmonyStops,
    ReasoningSplitter,
    StopMatcher,
    ThoughtBudget,
    thought_split,
)
from .tools import visible_parts

if TYPE_CHECKING:
    from .engine import Engine, Lane

log = logging.getLogger("artlite.server")
# an answer run ahead goes in pieces (``Generation._pieces``) of PIECE_LEAST to PIECE tokens, each of PIECE_SECONDS at
# most by the model's estimate or, of a model whose chunks have a floor near that (the weights stream once per chunk),
# a quarter more than the shortest piece takes
PIECE, PIECE_LEAST, PIECE_SECONDS = 2048, 256, 0.5


class Generation:
    """A job run on a lane of ``engine`` (its worker; the lane's sequence of the model and prompt cache): ``run``; its
    end is an event (``done``; ``Cancelled`` raised: the caller's ``cancelled``, any other exception: its
    ``error``)."""

    def __init__(self, engine: Engine, job: Job, lane: Lane):
        self.engine, self.job, self.lane = engine, job, lane
        self.npu, self.model, self.cache = lane.npu, engine.model, lane.cache
        self._blocks = self.model.blocks if job.chat else None  # (a chat answer's blocks: ``textflow.thought_split``)
        self.ids = job.ids
        self.gen: list[int] = []  # (the generation's tokens)
        self.finish = "length"
        self.it: Any = None  # (the token iterator of the running step)
        self.t0 = self.t1 = 0.0  # (the start; the prompt's end)
        self.kept = 0  # (the prompt's tokens that were cached)
        self.drafted0 = self.accepted0 = self.d0 = 0
        self.logits: Any = None
        self.due: list[int] | Sequence | None = None  # (the prompt's end, its checkpoint not taken yet: ``_checkpoint``)
        self.halted = False  # (the job's cancel stopped a chunk: ``_halt``)
        # a forced call: its opener ends the prompt (``early``), or follows the thought where one may come first
        # (``late``)
        self.force: str | None = None
        self.early: list[int] = []
        self.early_text = ""  # (the text of ``early``: a thought's end at once, a forced opener)
        self.late = ""
        self.budget: ThoughtBudget | None = None
        self.mask: Any = None
        self.stop = StopMatcher(job.stop)
        if isinstance(self._blocks, Harmony):  # (a prompt that ends inside a message: no header comes first)
            self.stop = HarmonyStops(job.stop, self._blocks, header=not (job.continued or job.opened))
        self.split: ReasoningSplitter | BlockSplitter | HarmonySplitter | None = None
        self.calls: Any = None
        self.text: StreamDecoder | None = None
        self.entries: list[dict[str, Any]] = []  # (llama-server's probs: one per sampled token)
        self.sent = self.sampled = 0
        self.probs: Callable[..., None] | None = None
        # (the job's draws: its seed's, whatever generates beside it)
        self.sampling = dataclasses.replace(job.sampling, rng=random.Random(job.seed if job.seed >= 0 else None))

    # ------------------------------------------------------------------
    # The steps
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Run the job: the prompt, the tokens, the cache told what the device holds, the ``done`` event."""
        job = self.job
        if job.cancel.is_set():
            raise Cancelled
        self.t0 = time.perf_counter()
        self.engine.begin(self.lane)
        self.kept, last, how = self.cache.prepare(self.ids, enabled=job.cache_prompt)
        job.kept = self.kept
        npu = self.npu
        self.drafted0, self.accepted0 = npu.drafted, npu.accepted
        self.d0 = npu.dispatches
        self._budget()
        self._forced_call()
        job.state = "prompt"
        npu.halt = self._halt
        try:
            self._prompt(last)
            d1, t_npu1, t_host1 = npu.dispatches, npu.t_npu, npu.t_host
            job.state = "generating"
            self._filters()
            self._generate()
        finally:
            npu.halt, npu.save_at, npu.on_saved = None, (), None
            self._settle()
        self._report(how, d1, t_npu1, t_host1)

    def _budget(self) -> None:
        """The thought's budget (``Job.budget``; ``Job.control``: the control route may end it)."""
        job, model = self.job, self.model
        if model.reasoning is not None and (job.budget >= 0 or job.control):
            self.budget = ThoughtBudget(thought_split(model.reasoning, self._blocks, inside=job.opened,
                                                      once=model.thought_first), budget=job.budget)

    def _forced_call(self) -> None:
        """The text forced at the prompt's end (a thought the prompt opened with a budget of no token: its end; the
        forced call's opener, ``Calls.force``, where no thought comes first) and the forced call's opener after the
        thought; the mask of the answer's structured output (``structured.GrammarMask``, after the thought), or of the
        calls' names."""
        job, model = self.job, self.model
        tools = job.tools
        # (a harmony prompt that ends inside a message, a continued one: ``into``, the header that opened it. The
        # grammar of the whole turn starts with it, and holds a call to come: no opener goes after the message's text)
        h, into = self._blocks, ""
        if isinstance(h, Harmony) and (job.continued or job.opened):
            into = h.analysis if job.opened else h.answer
        self.force = tools.force if tools is not None and not into else None
        thought = job.reasoning and model.reasoning is not None and (job.inside or job.think)
        end = job.thought_end(empty=not job.continued) if self.budget is not None and self.budget.due() else ""
        if end:
            self.budget.feed(end)
        self.early_text = end + (self.force if self.force and not thought else "")
        self.early = model.tokenizer.encode(self.early_text) if self.early_text else []
        self.late = (tools.syntax.gap if job.inside else "") + self.force if self.force and thought else ""
        self.mask = None
        if job.grammar is not None:  # (the answer's and its calls'; the thought stays free)
            # (a grammar of a model of blocks holds the whole turn, its thoughts too: ``Compiled.turn``)
            thought = None if job.grammar.turn else \
                thought_of(model.reasoning, model.tokenizer, opened=job.opened, think=job.think,
                           ends=tools.syntax.ends if tools is not None else (), marks=model.marks)
            self.mask = GrammarMask(self.engine.vocab(), job.grammar.grammar, thought=thought,
                                    digits=job.grammar.json, name=job.name, opens=job.grammar.opens)
            for t in model.tokenizer.encode(into) if into else ():  # (the prompt's tokens: the mask's alone)
                self.mask.accept(t)
            if tools is not None:  # (the grammar holds the answer to its call: no opener after the thought)
                self.late = ""
        elif job.ban:
            self.mask = Ban(self.engine.vocab(), job.ban)

    def _progress(self, i: int) -> None:
        job = self.job
        if job.progress:
            data: Progress = {"total": len(self.ids), "cache": self.kept,
                              "processed": min(self.kept + i, len(self.ids)),
                              "time_ms": (time.perf_counter() - self.t0) * 1e3}
            job.emit("progress", data)
        if job.cancel.is_set():
            raise Cancelled

    def _halt(self, T: int) -> None:
        """(inside a prompt's chunk of size T, ``NpuModel.halt``) A cancelled job stops there, unless that drops more
        finished positions (those since the last checkpoint) than the chunk holds: then the chunk, which would take no
        longer than running them again, runs out and ``_progress`` stops at its end, keeping them."""
        if self.job.cancel.is_set() and self.npu.position - self.cache.resume(self.npu.position) <= T:
            self.halted = True
            raise Cancelled

    def _forced(self, tokens: list[int]) -> None:
        """Tokens the generation did not sample (a forced opener): they go into the generation and the mask."""
        self.gen.extend(tokens)
        for t in tokens if self.mask is not None else ():
            self.mask.accept(t)

    def _prompt(self, last: Any) -> None:
        """The prompt through the NPU (in parts: a checkpoint after each), the logits at its end (a forced opener
        after it); the end's checkpoint waits for the first token (``_checkpoint``)."""
        ids, kept, npu, cache = self.ids, self.kept, self.npu, self.cache
        self._progress(0)
        # (the checkpoints a model that ``saves`` leaves inside the prompt as it runs)
        npu.save_at, npu.on_saved = cache.save_points(ids, kept), functools.partial(cache.saved, ids)
        at = kept
        for m in cache.marks(ids, kept, last=self.job.mark):  # (the prompt in parts: a checkpoint after each)
            npu.prompt(ids[at:m], progress=lambda i, b=at - kept: self._progress(b + i))
            at = m
            cache.checkpoint(ids[:m])
        if last is not None and not self.early:  # (all of it cached: a checkpoint of its end, with its logits)
            self.logits = last
        else:
            for m in self._pieces(at, len(ids)):
                npu.prompt(ids[at:m], progress=lambda i, b=at - kept: self._progress(b + i))
                at = m
            self.logits = npu.forward(ids[at:] + self.early, progress=lambda i, b=at - kept: self._progress(b + i))
            self.due = ids + self.early
        self._forced(self.early)
        self.t1 = time.perf_counter()

    def _pieces(self, at: int, end: int) -> list[int]:
        """Where an answer run ahead splits its prompt from ``at`` to ``end`` (the constants above, by
        ``NpuModel.prompt_seconds``), each piece ending at a multiple of ``group``, where the next one's chunk can
        start. None for a request's prompt, nor where the model halts inside a chunk."""
        npu, out = self.npu, []
        if not self.job.ahead or getattr(npu.prefill, "HALTS", False):
            return out
        group = npu.group
        least = max(PIECE_LEAST, group)
        while True:
            p, n = -(-at // group) * group, PIECE  # (an estimate from inside a group counts no chunk)
            if (s := npu.prompt_seconds(least, p)) is not None:
                limit = max(PIECE_SECONDS, 1.25 * s)
                while n > least:
                    t = npu.prompt_seconds(n, p)
                    assert t is not None  # (``least`` tokens have an estimate)
                    if t <= limit:
                        break
                    n //= 2
            at = (at + n) // group * group
            if at >= end:
                return out
            out.append(at)

    def _checkpoint(self) -> None:
        """The prompt end's checkpoint (``PromptCache.checkpoint``), once the first token's text was sent: the token
        comes from the prompt's logits, so the device holds the prompt's end until the generation's next step."""
        if self.due is not None:
            tokens, self.due = self.due, None
            self.cache.checkpoint(tokens, self.logits)

    def _times(self, t: float) -> dict[str, Any]:
        npu = self.npu
        return timings(cache_n=self.kept, prompt_n=len(self.ids) - self.kept, prompt_s=self.t1 - self.t0,
                       predicted_n=len(self.gen), predicted_s=t - self.t1,
                       drafts=(npu.drafted - self.drafted0, npu.accepted - self.accepted0))

    def _filters(self) -> None:
        """The generated text's filters: the stop strings, the thought split, the tool call parser, and the
        probabilities' entries. The text is marked (``Model.marks``): they find the model's markers only where their
        tokens wrote them, the stop strings too; what is sent drops the marks (``_send``)."""
        job, model = self.job, self.model
        tools = job.tools
        self.text = StreamDecoder(model.tokenizer, marks=model.marks)
        inside = job.opened if self._blocks is not None else job.inside  # (blocks: read in either case)
        self.split = thought_split(model.reasoning, self._blocks, inside=inside, once=model.thought_first,
                                   ends=tools.syntax.ends if tools is not None else (), lead=not job.continued,
                                   reasoning=job.reasoning) \
            if model.reasoning is not None and (job.reasoning or self._blocks is not None) else None
        self.calls = tools.parser() if tools is not None else None
        post = job.sampling if job.post_sampling else None
        if job.n_probs > 0:
            self.probs = lambda row, t, cap, cand: self.entries.append(
                prob_entry(model.tokenizer, row, t, cap, cand, n=job.n_probs, sampling=post))

    def _parse(self, s: str) -> list[tuple[str, Any]]:
        split, calls = self.split, self.calls
        parts = split.feed(s) if split is not None else [("content", s)] if s else []
        return calls.parts(parts) if calls is not None else parts

    def _send(self, parts: list[tuple[str, Any]]) -> None:
        if parts:
            data: Delta = {"parts": visible_parts(parts), "timings": self._times(time.perf_counter())}
            if self.probs is not None:  # (the sampled tokens up to here, whose text this delta holds)
                data["probs"], self.sent = self.entries[self.sent:self.sampled], self.sampled
            self.job.emit("delta", data)

    def _generate(self) -> None:
        """The tokens, in steps: a step that ends where a forced opener goes is followed by the opener."""
        npu, model, ids, gen = self.npu, self.model, self.ids, self.gen
        logits = self.logits
        self._send(self._parse(self.stop.skip(self.early_text) + self.early_text))
        while True:
            kind = self._tokens(logits)
            if kind is None or self.finish == "stop":
                break
            text = self.job.thought_end(empty=self.budget.spent == 0) if kind == "end" else self.late
            n = npu.rewind(npu.position)  # (the generation stopped where the next request would continue)
            tokens = model.tokenizer.encode(text)
            logits = npu.forward((ids + gen)[n:] + tokens)
            self._forced(tokens)
            self._send(self._parse(self.stop.skip(text) + text))
            if kind == "end":
                self.budget.feed(text)
            else:
                self.late = ""
        if self.stop.word is None:
            self._send(self._parse(self.stop.flush()))
        calls = self.calls
        tail = self.split.flush() if self.split is not None else []
        self._send(calls.parts(tail) + calls.flush(cut=self.finish == "length") if calls is not None else tail)
        if calls is not None and calls.calls and not calls.calling:
            self.finish = "tool_calls"

    def _tokens(self, logits: Any) -> str | None:
        """One step of the generation from ``logits``: tokens until the end, a stop, a cancel, or where forced text
        goes; which goes next: ``end`` (the thought's), ``opener`` (the forced call's), or None."""
        job, npu, model, ids, gen, calls = self.job, self.npu, self.model, self.ids, self.gen, self.calls
        left, kind = max(job.max_tokens - len(gen), 0) if job.max_tokens >= 0 else -1, None  # (forced text counts)
        budget = self.budget
        self.it = npu.generate(logits, left, self.sampling, ids + gen, self.mask, self.probs, drafts=job.drafts)
        try:
            for token in self.it:
                gen.append(token)
                self.sampled += 1
                job.n_gen = len(gen)
                if token in model.eos_token_ids:
                    self.finish = "stop"
                    break
                piece = self.text.feed(token)
                s, hit = self.stop.feed(piece)
                self._send(self._parse(s))
                self._checkpoint()
                if hit:
                    self.finish = "stop"
                    break
                if job.cancel.is_set():
                    raise Cancelled
                ending = False
                if budget is not None:  # (the thought took its tokens, or its end was asked: its end follows)
                    budget.feed(piece)
                    if job.end_thought.is_set():
                        job.end_thought.clear()
                        budget.asked = True
                    # (after a whole character that is not white space: the template trims the thought it renders
                    # again, and its own end follows)
                    ending = not self.text.pending and budget.due() and not piece[-1:].isspace()
                # (the answer began and no call did: the forced call's opener follows)
                forcing = bool(self.late) and self.split is not None and self.split.answering and not calls.started
                # the answer is complete, or forced text goes next: end where every token but the last ran (a
                # step of drafts runs several; the parser drops what follows a call when parallel is off)
                if (ending or forcing or (calls is not None and calls.done)) and \
                        npu.position + 1 <= len(ids) + len(gen):
                    kind = "end" if ending else "opener" if forcing else None
                    break
        finally:
            self._checkpoint()  # (the first token ended the step)
            npu.idle()  # (the generator stays suspended where the reading stopped)
        return kind

    def _settle(self) -> None:
        """The prompt cache told what the device holds: a step of drafts ran tokens past a stop string or a cancel; a
        chunk that the cancel stopped leaves it to go back (``PromptCache.halted``)."""
        if self.halted:
            self.cache.halted()
            return
        npu, ids, gen = self.npu, self.ids, self.gen
        rest: list[int] = []
        while self.it is not None and len(ids) + len(gen) + len(rest) < npu.position:
            if (t := next(self.it, None)) is None:
                break
            rest.append(t)
        self.cache.ran((ids + gen + rest)[:npu.position])

    def _report(self, how: str, d1: int, t_npu1: float, t_host1: float) -> None:
        """The ``done`` event and the log line (artlite-cli's report: the generation's dispatches, the time of each, the
        host's inputs)."""
        job, npu, ids, gen, kept, calls = self.job, self.npu, self.ids, self.gen, self.kept, self.calls
        t2 = time.perf_counter()
        lane = f"lane {self.lane.index}, " if len(self.engine.lanes) > 1 else ""
        if job.ahead:
            log.info(f"{job.name}: {len(ids) - kept} tokens run ahead in {t2 - self.t0:.2f} s ({lane}{kept} cached)")
            return
        t = self._times(t2)
        full = self.finish == "length" and not 0 <= job.max_tokens <= len(gen)
        done: Done = {"finish_reason": self.finish, "context_full": full, "stop_word": self.stop.word, "timings": t,
                      "n_prompt": len(ids), "n_cached": len(self.cache.tokens),
                      "n_calls": calls.calls if calls is not None else 0,
                      "probs": self.entries[self.sent:self.sampled]}
        job.emit("done", done)
        passes = max(npu.dispatches - d1, 1)
        host = f", {(npu.t_host - t_host1) / passes * 1e3:.1f} ms of host inputs each" if npu.t_host > t_host1 else ""
        drafts = f"; {t['draft_n']} draft tokens, {t['draft_n_accepted']} accepted" if "draft_n" in t else ""
        how = f" ({how})" if how else ""
        t1 = self.t1
        # (how requests meet: the jobs that ran or waited when this one came, its wait for a lane)
        came = f"{job.beside} beside it" if job.beside else "none beside it"
        if job.beside or job.waited > 0.05:  # (also for an answer that was running ahead)
            came += f", waited {job.waited:.2f} s"
        log.info(f"{job.name} ({lane}{came}): {kept} cached tokens{how}; prompt: {len(ids) - kept} tokens in {t1 - self.t0:.2f} s "
                 f"({t['prompt_per_second']:.1f} tokens/s, {d1 - self.d0} dispatches); generation: {len(gen)} tokens "
                 f"in {t2 - t1:.2f} s ({t['predicted_per_second']:.2f} tokens/s): {passes} dispatches of "
                 f"{(npu.t_npu - t_npu1) / passes * 1e3:.1f} ms{host}{drafts}; finish: {self.finish}")
