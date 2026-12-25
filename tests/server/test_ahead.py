"""A chat answer run ahead of the next request (``models.server.ahead``, ``Engine.submit_ahead``) on ``fakes``' fake
model: a client that drops the thoughts and one that returns them, a template that drops them, tool loops, a request
that comes before it, while it renders, waits or runs, its pieces, several lanes, what runs nothing ahead, the status
routes, a failure and the shutdown."""

import contextlib
import gc
import itertools
import json
import logging
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from models.sampling import Sampling
from models.server import api
from models.server.context import ApiContext
from models.server.engine import AHEAD_MIN, Engine
from models.server.jobs import Job

from .fakes import QWEN, TOOLS_TEMPLATE, WEATHER, FakeModel, FakeNpu, app_of, call_pieces, chat, make, wait_ready

THINK = {"chat_template_kwargs": {"enable_thinking": True}}
N = 40  # (a thought's and an answer's words: more than ``AHEAD_MIN``)


class Served:
    """A thinking fake model served with ``--cache-answer``: ``submitted`` and ``finished``, the runs ahead."""

    def __init__(self, model: FakeModel, npu: FakeNpu, engine: Engine):
        self.model, self.npu, self.engine = model, npu, engine
        self.client: TestClient | None = None
        self.ctx: ApiContext | None = None
        self.submitted: list[Job] = []
        self.finished: list[Job] = []
        self.answers: list[Job] = []  # (the jobs whose answers they ran)
        submit, run = engine.submit_ahead, engine._job

        def submit_ahead(job: Job, *, after: Job) -> None:
            submit(job, after=after)
            self.answers.append(after)
            self.submitted.append(job)

        def job(lane: object, j: Job) -> None:
            run(lane, j)
            if j.ahead:
                self.finished.append(j)

        engine.submit_ahead, engine._job = submit_ahead, job

    def ran(self, n: int) -> Job:
        """The n-th run ahead, once it ended."""
        wait_for(lambda: len(self.finished) >= n)
        return self.finished[n - 1]

    def quiet(self) -> None:
        """Time for a run ahead that should not come."""
        time.sleep(0.3)

    def settled(self) -> None:
        """Once the last answer has run ahead, or will not."""
        engine = self.engine

        def nothing_runs() -> bool:
            with engine._cv:
                return engine._ahead is None and not any(lane.ahead for lane in engine.lanes)

        wait_for(lambda: not self.ctx.ahead._tasks and nothing_runs())

    def drops_thoughts(self) -> None:
        """As after a request of a client that drops them."""
        self.ctx.ahead.habits = {(): (False, False), ("get_weather",): (False, False)}


def keeping(model: FakeModel) -> None:
    """The fake's template writes a message's thought, where it has one (a prompt that thinks ends in ``<think>``)."""

    def chat_ids(messages: list[dict[str, object]], *, think: bool = False,
                 tools: list[dict[str, object]] | None = None, preserve: bool = False,
                 variables: dict[str, object] | None = None) -> list[int]:
        text = "<s>" + (f"<|system|>tools: {' '.join(t['function']['name'] for t in tools)}" if tools else "")
        for m in messages:
            thought = m.get("reasoning_content") if preserve else None
            calls = "".join(f" call {c['function']['name']} {json.dumps(c['function']['arguments'])}"
                            for c in m.get("tool_calls") or [])
            text += f"<|{m['role']}|>" + (f"<think>{thought}</think>" if thought else "") + f"{m['content']}{calls}"
        return model.tokenizer.encode(text + "<|assistant|>" + ("<think>" if think else ""))

    model.chat = chat_ids


def wait_for(what: Callable[[], object], timeout: float = 5) -> None:
    t0 = time.perf_counter()
    while not what():
        assert time.perf_counter() - t0 < timeout
        time.sleep(0.002)


@contextlib.contextmanager
def served(*, keeps: bool = True, app: dict[str, object] | None = None, **kw: object) -> Iterator[Served]:
    """``keeps``: the template writes the thoughts a request returns (else it drops them); ``app``: ``app_of``'s
    keywords; ``kw``: ``make``'s."""
    model, npu, engine = make(reasoning=QWEN, capacity=4096, **kw)
    if keeps:
        keeping(model)
    s = Served(model, npu, engine)

    def context(*args: object) -> ApiContext:
        s.ctx = ApiContext(*args)
        return s.ctx

    with mock.patch.object(api, "ApiContext", context):
        served_app = app_of(engine, **{"n_ctx": 4096, "cache_answer": True} | (app or {}))
    with TestClient(served_app) as client:
        assert wait_ready(engine, 5)
        s.client = client
        yield s


def words(n: int, w: str) -> list[str]:
    """A reply's pieces: n words."""
    return [f"{w}0", *[f" {w}{i}" for i in range(1, n)]]


def reply(i: int) -> list[str]:
    """A thought and an answer (the prompt opened the thought)."""
    return [*words(N, f"t{i}_"), "</think>", *words(N, f"a{i}_")]


def user(text: str) -> dict[str, str]:
    return {"role": "user", "content": text}


def ask(s: Served, messages: list[dict[str, object]], **body: object) -> dict:
    r = chat(s.client, messages, **THINK | body)
    assert r.status_code == 200, r.text
    return r.json()


def echo(body: dict, *, thought: bool = False) -> dict:
    """A response's message as a client sends it back (``thought``: with its ``reasoning_content``)."""
    m = dict(body["choices"][0]["message"])
    if not thought:
        m.pop("reasoning_content", None)
    return m


def run_tokens(npu: FakeNpu) -> int:
    """The tokens a fake's prompts ran."""
    return sum(c[1] for c in npu.calls if c[0] in ("forward", "prompt"))


@pytest.mark.parametrize("turn", [False, True], ids=["prefix", "turn-marker"])
@pytest.mark.parametrize("exact", [False, True], ids=["rewinds", "recurrent"])
def test_client_drops_thoughts(exact: bool, turn: bool) -> None:
    """A client that does not send thoughts back: its first request shows nothing; after its second answer the
    conversation with that answer runs ahead, up to where the next message begins (with a turn marker: before it), and
    the third request has only its own message to run."""
    with served(exact=exact, turns=("<|user|>", "") if turn else None) as s:
        model, npu, engine = s.model, s.npu, s.engine
        npu.replies = [reply(0), reply(1), ["z"]]
        messages = [user("q0")]
        r = ask(s, messages)
        s.quiet()
        assert not s.submitted
        messages += [echo(r), user("q1 and more")]
        r = ask(s, messages)
        job = s.ran(1)
        messages += [echo(r), user("q2 and more")]
        ids = model.chat(messages, think=True, preserve=True)
        mark = max(i for i, t in enumerate(ids) if t == model.tokenizer.id("<|user|>"))
        assert job.ids == ids[:mark + (not turn)] and job.name == "request 2's answer"
        assert engine.cached == job.ids == npu.seq[:npu.position]
        r = ask(s, messages)
        assert r["timings"]["cache_n"] == len(job.ids) and r["timings"]["prompt_n"] == len(ids) - len(job.ids)
        assert npu.seq[:len(ids)] == ids and engine.cached == npu.seq[:npu.position]


def test_habit_in_a_new_conversation() -> None:
    """A request without earlier answers goes by what its client showed before."""
    with served() as s:
        s.npu.replies = [reply(0), reply(1), ["run"], reply(2)]  # (a run ahead's prompt takes a reply too)
        messages = [user("q")]
        messages += [echo(ask(s, messages)), user("more")]
        ask(s, messages)
        s.ran(1)
        ask(s, [user("another conversation")])
        job = s.ran(2)
        assert s.engine.cached == job.ids and words(N, "a2_")[-1] in s.model.tokenizer.decode_bytes(job.ids).decode()


def test_client_returns_thoughts() -> None:
    """A client that sends the thoughts back: the device holds what the next prompt begins with, nothing runs; its
    conversations' first turns too."""
    with served() as s:
        s.npu.replies = [reply(0), reply(1), reply(2), reply(3)]
        messages = [user("q0")]
        r = ask(s, messages)
        for i in range(1, 3):
            messages += [echo(r, thought=True), user(f"q{i}")]
            r = ask(s, messages)
            n = run_tokens(s.npu)
            s.ran(i)
            assert run_tokens(s.npu) == n
        ask(s, [user("another")])
        n = run_tokens(s.npu)
        s.ran(3)
        assert run_tokens(s.npu) == n and s.engine.cached == s.npu.seq[:s.npu.position]


def test_answers_without_thoughts_show_nothing() -> None:
    """An earlier answer without a thought, or one this server did not write, does not show that a client drops
    thoughts: an answer with one waits until the client showed it, and a client that then returns it runs nothing."""
    with served(exact=True, turns=("<|user|>", "<|user|>")) as s:
        s.npu.replies = [["Hello."], reply(1), reply(2)]
        messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "a"}, user("go on")]
        r = ask(s, messages, chat_template_kwargs={"enable_thinking": False})
        messages += [echo(r, thought=True), user("now think")]
        r = ask(s, messages)
        s.quiet()
        assert s.ctx.ahead.habits[()] == (None, None) and all(j.name == "request 1's answer" for j in s.submitted)
        messages += [echo(r, thought=True), user("more")]
        n = run_tokens(s.npu)
        ask(s, messages)
        assert s.ctx.ahead.habits[()] == (None, True) and run_tokens(s.npu) - n < 12


def test_answer_without_thought() -> None:
    """An answer without a thought is sent back the same by every client: it runs ahead before any showed its habit."""
    with served(keeps=False) as s:
        s.npu.replies = [words(N, "w"), ["z"]]
        messages = [user("q0")]
        r = ask(s, messages, chat_template_kwargs={"enable_thinking": False})
        job = s.ran(1)
        messages += [echo(r), user("q1")]
        r = ask(s, messages, chat_template_kwargs={"enable_thinking": False})
        assert s.ctx.ahead.habits[()] == (None, None) and r["timings"]["cache_n"] == len(job.ids) > AHEAD_MIN


def test_template_drops_thoughts() -> None:
    """A template that drops the earlier answers' thoughts although the client returns them: the answer runs ahead in
    the template's form."""
    with served(keeps=False) as s:
        s.npu.replies = [reply(0), reply(1), ["z"]]
        messages = [user("q0")]
        messages += [echo(ask(s, messages), thought=True), user("q1")]
        messages += [echo(ask(s, messages), thought=True), user("q2")]
        job = s.ran(1)
        ids = s.model.chat(messages, think=True)
        assert job.ids == ids[:len(job.ids)] and s.engine.cached == job.ids
        r = ask(s, messages)
        assert r["timings"]["cache_n"] == len(job.ids) and r["timings"]["prompt_n"] < 8


def test_tool_call() -> None:
    """An answer with a tool call runs ahead as far as the call's result begins."""
    with served(app={"template": TOOLS_TEMPLATE}) as s:
        model, npu = s.model, s.npu
        npu.replies = [[*words(N, "t_"), "</think>", *words(N, "c_"), *call_pieces("get_weather", city="Paris")], ["z"]]
        s.drops_thoughts()
        messages = [user("q"), {"role": "assistant", "content": "a"}, user("Q")]
        r = ask(s, messages, tools=[WEATHER])
        assert r["choices"][0]["finish_reason"] == "tool_calls"
        answer = echo(r)
        job = s.ran(1)
        (call,) = answer["tool_calls"]
        messages += [answer, {"role": "tool", "tool_call_id": call["id"], "content": "sunny and warm"}]
        r = ask(s, messages, tools=[WEATHER])
        assert r["timings"]["cache_n"] == len(job.ids) and r["timings"]["prompt_n"] < 12
        assert npu.seq[:len(job.ids)] == job.ids and "c_39 call get_weather" in \
            model.tokenizer.decode_bytes(job.ids).decode()


class Agent:
    """A client with a tool of its own, whose turns are tool loops (``text``: it puts a text behind each result): its
    ``messages`` with their thoughts, of which it sends those of ``habit`` (while a loop runs, once the next question
    follows), and what its requests ``ran``, by its name for each."""

    def __init__(self, s: Served, habit: tuple[bool, bool], *, tool: str, text: bool = False):
        self.s, self.habit, self.text = s, habit, text
        self.tool = {"type": "function", "function": WEATHER["function"] | {"name": tool}}
        self.messages: list[dict[str, object]] = []
        self.question = 0  # (the last one's index)
        self.ran: dict[object, int] = {}

    def ask(self, text: str) -> None:
        self.question = len(self.messages)
        self.messages.append(user(text))

    def answer(self, name: object, replies: Iterator[int], *, call: bool) -> None:
        """The next answer, with a call and its result or without (all but a first word are the same in every answer:
        the fake's vocabulary is small)."""
        s, i = self.s, next(replies)
        calls = call_pieces(self.tool["function"]["name"], city="Paris") if call else []
        s.npu.replies = [[f"t{i}", *words(N, "t")[1:], "</think>", f"a{i}", *words(N, "a")[1:], *calls], ["z"]]
        sent = [m if self.habit[i < self.question] else {k: v for k, v in m.items() if k != "reasoning_content"}
                for i, m in enumerate(self.messages)]
        r = ask(s, sent, tools=[self.tool])
        s.settled()
        self.ran[name] = r["timings"]["prompt_n"]
        self.messages.append(echo(r, thought=True))
        for c in self.messages[-1].get("tool_calls") or []:
            self.messages += [{"role": "tool", "tool_call_id": c["id"], "content": "sunny"},
                              *([user("it is noon")] if self.text else [])]

    def again(self) -> set[object]:
        """The requests that ran the answer before them again (the others: their own messages alone)."""
        return {name for name, n in self.ran.items() if n > N // 2}


# clients' habits, and the requests (conversation, turn, request of the turn) that run the answer before them again, as
# the client had not shown yet what they would hold: on a model that rewinds and on a recurrent one (the template writes
# a call otherwise than the model: it runs an answer with one again too)
CLIENTS = {"all": ((True, True), set(), {(0, 0, 1)}),
           "none": ((False, False), {(0, 0, 1)}, {(0, 0, 1)}),
           "loop": ((True, False), {(0, 1, 0)}, {(0, 0, 1), (0, 1, 0)})}


@pytest.mark.parametrize("text", [False, True], ids=["results", "results-and-text"])
@pytest.mark.parametrize("clients", list(itertools.combinations(CLIENTS, 2)), ids="-".join)
@pytest.mark.parametrize("exact", [False, True], ids=["rewinds", "recurrent"])
def test_tool_loops(exact: bool, clients: tuple[str, str], text: bool) -> None:
    """Conversations of two agents in turn, which send different thoughts back: but for each one's first requests
    (``CLIENTS``), a request has only its own messages to run."""
    with served(exact=exact, app={"template": TOOLS_TEMPLATE}) as s, mock.patch("models.server.ahead.AHEAD_WAIT", 0.01):
        replies = itertools.count()
        agents = {c: Agent(s, CLIENTS[c][0], tool=f"tool_{c}", text=text) for c in clients}
        for conversation in range(2):
            for a in agents.values():
                a.messages = []
                for turn in range(2):
                    a.ask(f"q{conversation}_{turn}")
                    for k in range(3):
                        a.answer((conversation, turn, k), replies, call=k < 2)
        for c, a in agents.items():
            assert a.again() == CLIENTS[c][1 + exact], (c, a.ran)


def test_question_behind_a_result() -> None:
    """The user stops a tool loop and asks on, behind a result: a client that drops the thoughts of finished turns alone
    drops them there, and still sends the next loop's back."""
    with served(app={"template": TOOLS_TEMPLATE}) as s, mock.patch("models.server.ahead.AHEAD_WAIT", 0.01):
        replies = itertools.count()
        a = Agent(s, (True, False), tool="get_weather")
        for turn in range(3):
            a.ask(f"q{turn}")
            for k in range(3):
                a.answer((turn, k), replies, call=True)
        assert a.again() == {(1, 0), (2, 0)}, a.ran


def test_anthropic() -> None:
    """``/v1/messages``: thinking blocks sent back are thoughts that come back; without them the answer runs ahead."""
    with served() as s:
        s.npu.replies = [reply(0), reply(1), reply(2), ["z"]]
        body = {"max_tokens": 500, "thinking": {"type": "enabled", "budget_tokens": 1000}}

        def post(messages: list[dict[str, object]]) -> list[dict[str, object]]:
            r = s.client.post("/v1/messages", json={**body, "messages": messages})
            assert r.status_code == 200, r.text
            return r.json()["content"]

        messages = [user("q0")]
        content = post(messages)
        assert [b["type"] for b in content] == ["thinking", "text"]
        messages += [{"role": "assistant", "content": content}, user("q1")]
        content = post(messages)
        n = run_tokens(s.npu)
        s.ran(1)
        assert run_tokens(s.npu) == n
        messages += [{"role": "assistant", "content": content[1:]}, user("q2")]
        messages[1] = {"role": "assistant", "content": messages[1]["content"][1:]}
        content = post(messages)
        job = s.ran(2)
        assert run_tokens(s.npu) - n > AHEAD_MIN and s.engine.cached == job.ids


def test_responses() -> None:
    """``/v1/responses``: reasoning items sent back are thoughts that come back; without them the answer runs ahead."""
    with served() as s:
        s.npu.replies = [reply(0), reply(1), reply(2), ["z"]]

        def post(items: list[dict[str, object]]) -> list[dict[str, object]]:
            r = s.client.post("/v1/responses", json={"input": items, "reasoning": {"effort": "high"}, "store": False})
            assert r.status_code == 200, r.text
            return r.json()["output"]

        items = [user("q0")]
        output = post(items)
        assert [i["type"] for i in output] == ["reasoning", "message"]
        items += [*output, user("q1")]
        output = post(items)
        n = run_tokens(s.npu)
        s.ran(1)  # (the client returns thoughts: its next prompt's start is what the device holds)
        assert run_tokens(s.npu) == n
        items = [i for i in [*items, *output, user("q2")] if i.get("type") != "reasoning"]
        post(items)
        job = s.ran(2)
        assert run_tokens(s.npu) - n > AHEAD_MIN and s.engine.cached == job.ids


@pytest.mark.parametrize("exact", [False, True], ids=["rewinds", "recurrent"])
def test_request_stops_the_run(exact: bool, caplog: pytest.LogCaptureFixture) -> None:
    """A request that comes while an answer runs ahead stops it and runs next, from where the run or a checkpoint
    left the sequence; its tokens are its own."""
    with served(exact=exact, turns=("<|user|>", "")) as s:
        model, npu, engine = s.model, s.npu, s.engine
        lane = engine.lanes[0]
        running, go = threading.Event(), threading.Event()

        def piece(position: int) -> None:
            if lane.ahead is not None and not running.is_set():
                running.set()
                assert go.wait(5)

        npu.on_piece, npu.replies = piece, [reply(0), ["z"]]
        s.drops_thoughts()
        messages = [user("q0")]
        r = ask(s, messages)
        messages += [echo(r), user("q2")]
        assert running.wait(5)
        ahead = lane.ahead
        out: list[dict] = []
        t = threading.Thread(target=lambda: out.append(ask(s, messages)))
        t.start()
        wait_for(ahead.cancel.is_set)
        assert not out
        time.sleep(0.1)  # (its wait, for the log)
        caplog.set_level(logging.INFO, "artlite.server")
        go.set()
        t.join(10)
        wait_for(lambda: "request 2 (none beside it, waited " in caplog.text)
        ids = model.chat(messages, think=True, preserve=True)
        assert s.finished[0] is ahead and out[0]["timings"]["cache_n"] < len(ahead.ids)  # (stopped before its end)
        assert npu.seq[:len(ids)] == ids and engine.cached == npu.seq[:npu.position] and lane.ahead is None


def test_stale_run_refused() -> None:
    """An answer whose run is submitted after its lane took other work does not run: the lane's sequence moved on."""
    with served() as s:
        s.npu.replies = [reply(0), ["z"]]
        s.drops_thoughts()
        ask(s, [user("q0")])
        job = s.ran(1)
        assert s.client.post("/completion", json={"prompt": "another"}).status_code == 200
        s.engine.submit_ahead(job, after=s.answers[0])
        s.quiet()
        assert s.engine._ahead is None and len(s.finished) == 1


@contextlib.contextmanager
def busy_lane(s: Served) -> Iterator[None]:
    """Lane 1 works on a completion for the duration."""
    go, held = threading.Event(), threading.Event()

    def hold(position: int) -> None:
        held.set()
        assert go.wait(5)

    s.npu.lanes[1].on_piece = hold
    t = threading.Thread(target=lambda: s.client.post("/completion", json={"prompt": "busy", "id_slot": 1}))
    t.start()
    try:
        assert held.wait(5)
        yield
    finally:
        go.set()
        t.join(10)
        s.npu.lanes[1].on_piece = None


def test_other_lane_works() -> None:
    """An answer that ends while another lane works does not run ahead; a run that waits for a busy lane (submitted as
    it got busy) runs once that lane is done, unless a request comes first."""
    with served(lanes=2) as s:
        engine, npu = s.engine, s.npu
        a = npu.lanes[0]
        npu.lanes[0].replies = [reply(0), reply(1)]
        s.drops_thoughts()
        messages = [user("q0")]
        with busy_lane(s):
            ask(s, messages, id_slot=0)
            s.quiet()
            assert not s.submitted and engine._ahead is None
        ask(s, messages, id_slot=0)
        job = s.ran(1)
        assert engine.lanes[0].cache.tokens == job.ids == a.seq[:a.position]
        for comes in (False, True):
            with busy_lane(s):
                n = len(s.finished)
                again = Job(ids=job.ids, emit=job.emit, sampling=job.sampling, max_tokens=0, ahead=True)
                engine.submit_ahead(again, after=s.answers[0])
                time.sleep(0.05)
                assert engine._ahead is again and engine.lanes[0].ahead is None and len(s.finished) == n
                if comes:
                    r = s.client.post("/completion", json={"prompt": "x", "id_slot": 0})  # (its lane: at once)
                    assert r.status_code == 200 and engine._ahead is None
            s.quiet()
            assert len(s.finished) == 2  # (the first of the two ran)


@pytest.mark.parametrize("exact", [False, True], ids=["rewinds", "recurrent"])
def test_run_in_pieces(exact: bool) -> None:
    """A model that does not halt inside a chunk runs an answer ahead in pieces by its estimate (here a chunk's floor
    of 0.6 s: pieces of the least size), each ending at a multiple of its group: a request that comes waits for one, and
    goes on from where it ended."""
    with served(exact=exact, turns=("<|user|>", ""), chunk=4096) as s, \
            mock.patch("models.server.generation.PIECE_LEAST", 16):
        model, npu, engine = s.model, s.npu, s.engine
        # (as ``ChunkPrefill``'s: no chunk starts inside a group)
        npu.prompt_seconds = lambda n, position=0: 0.0 if position % 4 else 0.6 + n / 40
        npu.replies = [reply(0), ["run"], reply(2), ["z"]]  # (a run ahead's prompt takes a reply too)
        s.drops_thoughts()
        messages = [user("q0")]
        pieces: list[int] = []

        def recorded(run: Callable) -> Callable:
            def call(tokens: list[int], **kw: object) -> object:
                if engine.lanes[0].ahead is not None:
                    pieces.append(len(tokens))
                return run(tokens, **kw)
            return call

        npu.prompt, npu.forward = recorded(npu.prompt), recorded(npu.forward)
        messages += [echo(ask(s, messages)), user("q1")]
        job = s.ran(1)
        assert 3 <= len(pieces) <= 4 and max(pieces) <= 16 and engine.cached == job.ids == npu.seq[:npu.position], pieces

        running, go = threading.Event(), threading.Event()

        def piece(position: int) -> None:
            if engine.lanes[0].ahead is not None and not running.is_set():
                running.set()
                assert go.wait(5)

        npu.on_piece = piece
        npu._piece = lambda size: npu.on_piece(npu.position)  # (no halt inside a chunk)
        messages += [echo(ask(s, messages)), user("q2")]
        assert running.wait(5)
        ahead = engine.lanes[0].ahead
        out: list[dict] = []
        t = threading.Thread(target=lambda: out.append(ask(s, messages)))
        t.start()
        wait_for(ahead.cancel.is_set)
        go.set()
        t.join(10)
        ids = model.chat(messages, think=True, preserve=True)
        cached = out[0]["timings"]["cache_n"]
        assert cached % 4 == 0 and ahead.kept < cached <= ahead.kept + 16 < len(ahead.ids)
        assert npu.seq[:len(ids)] == ids and engine.cached == npu.seq[:npu.position]


@pytest.mark.parametrize("when", ["before", "during"])
def test_request_before_the_renders(when: str) -> None:
    """A request that follows an answer at once, or comes while the conversation renders ahead: nothing more renders
    for that answer (a render holds Python's lock, the request's own would wait), also while the request itself still
    renders."""
    with served() as s:
        model = s.model
        renders: list[str] = []
        running, go, own, release = (threading.Event() for _ in range(4))
        chat_ids = model.chat

        def slow(messages: list[dict[str, object]], **kw: object) -> list[int]:
            last = messages[-1]["content"]
            if last in ("0", "1"):
                renders.append(last)
                if when == "during" and not running.is_set():
                    running.set()
                    assert go.wait(5)
            elif last == "q2" and when == "during":
                own.set()
                assert release.wait(5)
            return chat_ids(messages, **kw)

        model.chat = slow
        s.npu.replies = [reply(0), reply(1), reply(2)]
        s.drops_thoughts()
        messages = [user("q0")]
        with mock.patch("models.server.ahead.AHEAD_WAIT", 0.01 if when == "during" else 0.5):
            r = ask(s, messages)
            messages += [echo(r), user("q2")]
            if when == "before":
                ask(s, messages)
            else:
                assert running.wait(5)
                t = threading.Thread(target=lambda: ask(s, messages))
                t.start()
                assert own.wait(5)  # (the request renders: the engine has not heard of it)
                go.set()
                s.quiet()
                assert renders == ["0"] and not s.submitted
                release.set()
                t.join(10)
            assert s.ran(1).name == "request 2's answer"
        assert renders == (["0", "0", "1"] if when == "during" else ["0", "1"]) and len(s.submitted) == 1


def test_finished_work_not_kept() -> None:
    """A lane holds no reference to the work it ran."""
    with served() as s:
        class Result:
            pass

        r = Result()
        ref = weakref.ref(r)
        s.engine.run(lambda r=r: r).result(5)
        del r
        wait_for(lambda: gc.collect() >= 0 and ref() is None)


def test_nothing_runs() -> None:
    """``--no-cache-answer``, a request without the prompt cache and a continued message: nothing runs ahead."""
    messages = [user("q0"), {"role": "assistant", "content": "a"}, user("q1")]
    with served(app={"cache_answer": False}) as s:
        s.npu.replies = [reply(0)]
        s.drops_thoughts()
        ask(s, messages)
        s.quiet()
        assert not s.submitted
    with served() as s:
        s.npu.replies = [reply(0), words(N, "w")]
        s.drops_thoughts()
        ask(s, messages, cache_prompt=False)
        ask(s, [*messages[:2]])  # (its last message an answer: continued)
        s.quiet()
        assert not s.submitted


def test_status_and_shutdown() -> None:
    """A run ahead is no request: the status routes and the UI's Stop do not see it; the shutdown stops it."""
    with served() as s:
        engine, npu = s.engine, s.npu
        running, go = threading.Event(), threading.Event()

        def piece(position: int) -> None:
            if engine.lanes[0].ahead is not None:
                running.set()
                assert go.wait(5)

        npu.on_piece, npu.replies = piece, [reply(0)]
        s.drops_thoughts()
        r = s.client.post("/v1/chat/completions", headers={"X-Conversation-Id": "c"}, json={
            "messages": [user("q0"), {"role": "assistant", "content": "a"}, user("q1")], **THINK})
        assert r.status_code == 200 and running.wait(5)
        (slot,) = s.client.get("/slots").json()
        assert not slot["is_processing"] and slot["n_waiting"] == 0 and engine.current is None
        assert engine.job_of(r.json()["id"]) is None
        assert s.client.delete("/v1/stream", params={"conv_id": "c"}).json()["cancelled"] == 0
        ahead = engine.lanes[0].ahead
        engine.stop()
        assert ahead.cancel.is_set()
        go.set()
        engine.join(5)
        assert not engine._thread.is_alive() and npu.position < len(ahead.ids)


def test_shutdown_serves_the_queue() -> None:
    """The shutdown while an answer runs ahead on lane 1 and a request and a call wait: lane 0's worker takes both (a
    call is its alone) before it ends, and neither waits for ever."""
    with served(lanes=2) as s:
        engine, npu = s.engine, s.npu.lanes[1]
        running, go = threading.Event(), threading.Event()

        def piece(position: int) -> None:
            if engine.lanes[1].ahead is not None:
                running.set()
                assert go.wait(5)

        npu.on_piece, npu.replies = piece, [reply(0)]
        s.drops_thoughts()
        ask(s, [user("q0")], id_slot=1)
        assert running.wait(5)
        events: list[str] = []
        engine.submit(Job(ids=[50, 51, 52], emit=lambda kind, data: events.append(kind), sampling=Sampling(temp=0.0),
                          max_tokens=1))
        future = engine.run(lambda: 1)
        time.sleep(0.05)
        assert not events and not future.done()
        engine.stop()
        assert isinstance(future.exception(timeout=5), RuntimeError) and events[-1] == "cancelled"
        go.set()
        engine.join(5)
        assert not any(x.thread and x.thread.is_alive() for x in engine.lanes) and not engine._thread.is_alive()


def test_run_fails() -> None:
    """A failure while an answer runs ahead: the lane starts over and the next request runs."""
    with served() as s:
        engine, npu = s.engine, s.npu

        def piece(position: int) -> None:
            if engine.lanes[0].ahead is not None:
                raise RuntimeError("boom")

        npu.on_piece, npu.replies = piece, [reply(0), ["fine"]]
        s.drops_thoughts()
        messages = [user("q0")]
        r = ask(s, messages)
        s.ran(1)
        npu.on_piece = None
        messages += [echo(r), user("q2")]
        r = ask(s, messages, chat_template_kwargs={"enable_thinking": False})
        assert r["choices"][0]["message"]["content"] == "fine" and engine.cached == npu.seq[:npu.position]
