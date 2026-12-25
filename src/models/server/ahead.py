"""A chat answer run ahead of the next request (``--cache-answer``). The next prompt holds the answer as the client
sends it back and as the chat template renders it then: without the thought where the client does not send
``reasoning_content`` back (many scripts, Roo Code, Cline) or the template drops the earlier answers' thoughts. Those
tokens differ from the ones the device holds after the generation, and they would run again with the next message.

So, after a chat job's ``done`` event, the conversation is rendered as the next request will hold it: the request's
messages, the answer (its content and tool calls; its thought where the client sends thoughts back) and the next
message, a tool result per call, else a user message. It is rendered with two contents of that message: what the two
share, cut where that message begins (``PromptCache.last_message``), is the next prompt's start whatever it says. The
engine runs it while nobody waits (``Engine.submit_ahead``), where the lane's prompt cache does not keep it already.

A render takes Python's lock for as long as a request's own (Gemma 4's tokenizer: ~0.4 s at 51K tokens), so it must
not meet one: it starts ``AHEAD_WAIT`` after the answer, which lets a request that follows at once (a tool loop's) go
first, and each of the two only while no chat request is on its way (``ApiContext.starting``) and the engine has had no
other work since the answer (``Engine.idle_after``)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..sampling import Sampling
from ..sequence import Sequence
from .agents import Blocks
from .cache import common_prefix
from .errors import ApiError
from .jobs import Job
from .prompt import text_of
from .schemas import ChatRequest, Message
from .tools import customs

if TYPE_CHECKING:
    from .context import ApiContext

log = logging.getLogger("artlite.server")

NEXT = ("0", "1")  # two contents of the next message: its own tokens begin where their renderings differ
AHEAD_WAIT = 0.1  # seconds from an answer to its first render
REMEMBERED = 256  # keys of answers that had a thought (``answer_keys``), the latest


def answer_keys(message: Message) -> list[int]:
    """What an answer is known by when a client sends it back: its calls' ids and its text."""
    calls = (message.model_extra or {}).get("tool_calls") or []
    known = [str(c["id"]) for c in calls if isinstance(c, dict) and c.get("id")]
    text = text_of(message.content).strip()
    return [hash(k) for k in (*known, *([text] if text else []))]


class RunAhead:
    """The chat answers of ``ctx``'s server run ahead of the requests that follow them."""

    def __init__(self, ctx: ApiContext):
        self.ctx = ctx
        self.thoughts_back: bool | None = None  # (the last client whose request showed it; None: none did yet)
        self._thought: dict[int, None] = {}  # (``answer_keys`` of the answers that had a thought, the oldest first)
        self._tasks: set[asyncio.Task] = set()

    def returns_thoughts(self, messages: list[Message]) -> bool | None:
        """Whether a request's client sends an answer's thought back. Its earlier answers say so: one has
        ``reasoning_content``; else one that had a thought here comes back without it: no. Answers that show neither
        (none, ones without a thought, ones this server did not write) leave what the last request that showed it did
        (None: none has yet)."""
        answers = [m for m in messages if m.role == "assistant"]
        if any(m.reasoning_content for m in answers):
            self.thoughts_back = True
        elif any(k in self._thought for m in answers for k in answer_keys(m)):
            self.thoughts_back = False
        return self.thoughts_back

    def _remember(self, answer: Message) -> None:
        """An answer that had a thought."""
        self._thought.update(dict.fromkeys(answer_keys(answer)))
        while len(self._thought) > REMEMBERED:
            del self._thought[next(iter(self._thought))]

    def watch(self, req: ChatRequest, ids: list[int] | Sequence, *, tools: list[dict[str, Any]], cont: str | None
              ) -> Callable[[Job, str, dict[str, Any]], None] | None:
        """What watches the events of the job of a chat request (its prompt ``ids``, the template's functions ``tools``,
        ``cont``: ``PromptBuilder.continuation``) to run its answer ahead, or None: nothing runs ahead (the server's
        option, a continued message, media in the conversation, whose encoder would run again, or a non-causal model).
        An answer with a thought runs only for a client that has shown whether it sends thoughts back."""
        thoughts = self.returns_thoughts(req.messages)
        if not self.ctx.options.cache_answer or cont is not None or isinstance(ids, Sequence) or \
                not self.ctx.engine.npu.causal:
            return None
        blocks = Blocks()

        def watch(j: Job, kind: str, data: dict[str, Any]) -> None:
            if kind == "delta":
                blocks.feed(data["parts"])
            elif kind == "done" and j.cache_prompt:
                answer = Message.model_validate(blocks.message(data["n_calls"], customs(req.tools).keys()))
                if answer.reasoning_content:  # (what the next request holds of it depends on the client)
                    self._remember(answer)
                    if thoughts is None:
                        return
                    if not thoughts:
                        answer.reasoning_content = None
                task = asyncio.create_task(self._run(j, req, tools, answer))
                self._tasks.add(task)  # (the loop keeps no reference of its own)
                task.add_done_callback(self._tasks.discard)

        return watch

    async def _run(self, j: Job, req: ChatRequest, tools: list[dict[str, Any]], answer: Message) -> None:
        """Submit the run of job ``j``'s ``answer``."""
        engine = self.ctx.engine
        await asyncio.sleep(AHEAD_WAIT)
        try:
            ids = await self._next_prompt(j, req, tools, answer)
        except ApiError as e:  # (a template that takes no such next message)
            log.debug("%s's answer does not run ahead: %s", j.name, e.message)
            return
        except Exception:
            log.exception("%s's answer does not run ahead", j.name)
            return
        if ids is not None and len(ids) < engine.npu.capacity and self._wanted(j):
            engine.submit_ahead(Job(ids=ids, emit=lambda kind, data: None, sampling=Sampling(temp=0.0), max_tokens=0,
                                    ahead=True), after=j)

    def _wanted(self, j: Job) -> bool:
        """Whether job ``j``'s answer may still run ahead: no chat request is on its way to the engine, and the engine
        has had no other work since."""
        return not self.ctx.starting and self.ctx.engine.idle_after(j)

    async def _next_prompt(self, j: Job, req: ChatRequest, tools: list[dict[str, Any]], answer: Message
                           ) -> list[int] | None:
        """The start of the prompt that follows job ``j``'s ``answer``, up to where its next message begins, or None:
        the run is no longer wanted."""
        calls = (answer.model_extra or {}).get("tool_calls")

        async def render(text: str) -> list[int]:
            after = [Message.model_validate({"role": "tool", "tool_call_id": c["id"], "content": text})
                     for c in calls] if calls else [Message(role="user", content=text)]
            ids, _ = await self.ctx.prompts.render([*req.messages, answer, *after], req.chat_template_kwargs,
                                                   effort=req.reasoning_effort, tools=tools)
            return ids

        rendered = []
        for text in NEXT:
            if not self._wanted(j):
                return None
            rendered.append(await render(text))
        a, b = rendered
        n = common_prefix(a, b)
        at = self.ctx.engine.lanes[j.lane].cache.last_message(a[:n])
        return a[:n if at is None else at]
