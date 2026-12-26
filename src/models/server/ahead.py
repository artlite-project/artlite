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
from .tools import customs, deferred

if TYPE_CHECKING:
    from .context import ApiContext

log = logging.getLogger("artlite.server")

NEXT = ("0", "1")  # two contents of the next message: its own tokens begin where their renderings differ
AHEAD_WAIT = 0.1  # seconds from an answer to its first render
REMEMBERED = 256  # keys of answers that had a thought (``answer_keys``), the latest
CLIENTS = 64  # clients whose habits are kept, the latest

# whether a client sends an answer's thought back: while its tool loop runs, and once the next question follows (None:
# not known)
Habit = tuple[bool | None, bool | None]


def without_thoughts(messages: list[Message]) -> list[Message]:
    return [m.model_copy(update={"reasoning_content": None}) if m.reasoning_content else m for m in messages]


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
        self.habits: dict[tuple[str, ...], Habit] = {}  # (by the names of a client's tools, the latest last)
        self._thought: dict[int, None] = {}  # (``answer_keys`` of the answers that had a thought, the oldest first)
        self._tasks: set[asyncio.Task] = set()

    def habit(self, messages: list[Message], tools: list[dict[str, Any]]) -> Habit:
        """The habit of a request's client, which its tools tell from others: some send the thoughts back until the tool
        loop ends and drop all of a turn's with the next question. The answers since the last question and those before
        it show it, each for their own part: one has ``reasoning_content``; else one that had a thought here comes back
        without it: no (answers without a thought and ones this server did not write show nothing). A part that a
        request does not show (a new conversation, its first tool loop) is as the client's last one showed it."""
        turn, result = 0, False  # (the last question's index: a text behind a tool's result is the client's own)
        for i, m in enumerate(messages):
            if m.role in ("assistant", "tool"):
                result = m.role == "tool"
            elif m.role == "user" and not result:
                turn = i
        client = tuple(t["function"]["name"] for t in tools if not deferred(t))
        known = self.habits.pop(client, (None, None))
        shown: list[bool | None] = []
        for part in (messages[turn:], messages[:turn]):
            answers = [m for m in part if m.role == "assistant"]
            shown.append(True if any(m.reasoning_content for m in answers) else
                         False if any(k in self._thought for m in answers for k in answer_keys(m)) else None)
        loop, after = shown
        # A thought dropped in the loop does not come back later. Where the client has sent them back in its loops, the
        # text behind the result was the next question instead.
        if loop is False:
            loop, after = bool(known[0] and result and messages[-1].role == "user"), False
        loop, after = known[0] if loop is None else loop, known[1] if after is None else after
        self.habits[client] = loop, after
        while len(self.habits) > CLIENTS:
            del self.habits[next(iter(self.habits))]
        return loop, after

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
        An answer with a thought runs only for a client that has shown whether it sends such an answer's back."""
        loop, after = self.habit(req.messages, tools)
        if not self.ctx.options.cache_answer or cont is not None or isinstance(ids, Sequence) or \
                not self.ctx.engine.npu.causal:
            return None
        blocks = Blocks()

        def watch(j: Job, kind: str, data: dict[str, Any]) -> None:
            if kind == "delta":
                blocks.feed(data["parts"])
            elif kind == "done" and j.cache_prompt:
                answer = Message.model_validate(blocks.message(data["n_calls"], customs(req.tools).keys()))
                messages, calls = [*req.messages, answer], bool((answer.model_extra or {}).get("tool_calls"))
                sent = loop if calls else after
                if answer.reasoning_content:  # (what the next request holds of it depends on the client)
                    self._remember(answer)
                    if sent is None:
                        return
                if sent is False:  # (a user message ends the turn: its other answers' thoughts go too)
                    messages = [*req.messages, *without_thoughts([answer])] if calls else without_thoughts(messages)
                task = asyncio.create_task(self._run(j, req, tools, messages))
                self._tasks.add(task)  # (the loop keeps no reference of its own)
                task.add_done_callback(self._tasks.discard)

        return watch

    async def _run(self, j: Job, req: ChatRequest, tools: list[dict[str, Any]], messages: list[Message]) -> None:
        """Submit the run of job ``j``'s answer, the last of ``messages`` (the conversation as the client will send
        it)."""
        engine = self.ctx.engine
        await asyncio.sleep(AHEAD_WAIT)
        try:
            ids = await self._next_prompt(j, req, tools, messages)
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

    async def _next_prompt(self, j: Job, req: ChatRequest, tools: list[dict[str, Any]], messages: list[Message]
                           ) -> list[int] | Sequence | None:
        """The start of the prompt that follows ``messages`` (job ``j``'s answer the last), up to where its next message
        begins, or None: the run is no longer wanted."""
        calls = (messages[-1].model_extra or {}).get("tool_calls")

        async def render(text: str) -> list[int] | Sequence:
            after = [Message.model_validate({"role": "tool", "tool_call_id": c["id"], "content": text})
                     for c in calls] if calls else [Message(role="user", content=text)]
            ids, _ = await self.ctx.prompts.render([*messages, *after], req.chat_template_kwargs,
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
