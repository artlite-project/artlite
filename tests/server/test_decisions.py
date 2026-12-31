"""artlite-server's ``/v1/systemone`` (``models.server.decisions``) on the host, with the scripted fake model (its rows:
``fake_row``): llama-server's request errors (400) and 501s, the answers' shapes as its ``test_systemone``'s, the
arithmetic against numpy (temperatures, score biases, lev's two orders and rating scale, kev's dot products,
vllm-decision2's joint head, the confidences), the prompts (nimble's question list, lev's sorted keys, kev's text and
escapes, vllm-decision2's pieces and spans), a non-causal model's prompts read whole and a recurrent model's questions
sharing the state through a checkpoint; lfm3-d1's label groups, escapes and sequences of a state's questions, and its
typed questions (numbers, several options, boxes) and request options: their errors, prompts, rows and arithmetic."""

import base64
import json
import math
import os
import re
import types
from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from models.model import MEDIA_MARKER
from models.sequence import Sequence
from models.server import decisions as D
from models.server.cache import common_prefix
from models.server.decisions import BadRequest, Decisions, Media, Params

from ..test_decisions import TYPED, TYPED_STATE
from .fakes import FakeModel, FakeTokenizer, app_of, decision_client, fake_row, make, wait_ready

STATE = "I was charged twice for my order last week and nobody has replied."
QUESTIONS = {  # (llama.cpp's test_systemone)
    "route": {"type": "choice", "instructions": "Which team should handle this?",
              "criteria": {"billing": "payments and refunds", "shipping": None, "technical": None}},
    "urgency": {"type": "score", "instructions": "How urgent is this?",
                "criteria": ["can wait", "this week", "today", "right now"]},
    "angry": {"type": "noul", "instructions": "Is the customer angry?"},
}
TEMPLATE = ("<|system|>{{ state if state is string else state | tojson }} question {{ id }} {{ instructions }}"
            "{% for o in options %} {{ o.label }} {{ o.key }}{% endfor %} <|assistant|>")
NIMBLE = TEMPLATE + "{% for q in questions %} also {{ q.id }}{% endfor %}"
KEV = ("<|system|>{{ state }} question {{ instructions }}{% for o in options %} {{ o.key }}{% if o.description %} "
       "{{ o.description }}{% endif %} <|user|>{% endfor %} <|assistant|>")


def context(kind: str, model: object, template: str = TEMPLATE, **kw: object) -> Decisions:
    """A decision context on the fake tokenizer: label rows (or kev's head) of random values."""
    d = Decisions(type=kind, template=template, **kw).with_labels(model.tokenizer)
    rng = np.random.default_rng(1)
    if kind == "kev":
        d.marker = model.tokenizer.encode("<|user|>")[0]
        d.head, d.bias = rng.standard_normal((6, 8)), rng.standard_normal(6)
    else:
        d.head = rng.standard_normal((len(d.labels), 8)) * 3
    return d


def client_of(kind: str, template: str = TEMPLATE, *, npu_kw: dict | None = None, **kw: object
              ) -> Iterator[tuple[object, object, Decisions, TestClient]]:
    model, npu, engine = make(**(npu_kw or {}))
    d = context(kind, model, template, **kw)
    with decision_client(engine, d) as client:
        assert wait_ready(engine, 5)
        yield model, npu, d, client


@pytest.fixture
def pplx() -> Iterator[tuple[object, object, Decisions, TestClient]]:
    yield from client_of("pplx-decider", temperatures={"choice": 0.5, "score.3_5": 2.0},
                         score_bias={4: np.array([0.0, 0.5, 0.0, -1.0])})


def softmax(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    p = np.exp((z - z.max()) / T)
    return p / p.sum()


def scores(d: Decisions, model: object, body: dict) -> dict[str, list[np.ndarray]]:
    """Each question's variants' raw outputs as the fake model's rows give them."""
    qs = d.questions(body)
    out: dict[str, list[np.ndarray]] = {q.id: [] for q in qs}
    for p in d.prompts(d.state(body)[0], qs):
        rows = np.stack([fake_row(p.ids[:i + 1]) for i in p.rows])
        out[qs[p.question].id].append(d.scores(qs[p.question], rows))
    return out


def test_answers(pplx: tuple) -> None:
    model, _, d, client = pplx
    body = {"state": STATE, "questions": QUESTIONS}
    r = client.post("/v1/systemone", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert list(out["answers"]) == ["route", "urgency", "angry"] and out["usage"]["output_tokens"] == 0
    qs = d.questions(body)
    prompts = d.prompts(STATE, qs)
    assert out["usage"]["input_tokens"] == sum(len(p.ids) for p in prompts)
    s = scores(d, model, body)
    route, urgency, angry = (out["answers"][k] for k in ("route", "urgency", "angry"))
    p = softmax(np.array(s["route"][0]), 0.5)  # (the choice temperature)
    assert route["type"] == "choice" and list(route["probabilities"]) == ["billing", "shipping", "technical"]
    assert np.allclose(list(route["probabilities"].values()), p)
    assert route["choice"] == ["billing", "shipping", "technical"][int(p.argmax())]
    assert math.isclose(route["confidence"], (p.max() - 1 / 3) / (2 / 3))
    p = softmax(np.array(s["urgency"][0]) + [0.0, 0.5, 0.0, -1.0], 2.0)  # (the bias, the 3_5 bucket's temperature)
    assert urgency["legend"] == {"0": "can wait", "1": "this week", "2": "today", "3": "right now"}
    assert np.allclose(list(urgency["probabilities"].values()), p)
    assert math.isclose(urgency["score"], float(np.arange(4) @ p))
    mode = int(p.argmax())
    dist = sum(p[i] * abs(i - mode) for i in range(4)) / sum(abs(i - 1.5) / 4 for i in range(4))
    assert math.isclose(urgency["confidence"], max(0.0, 1 - dist))
    p = softmax(np.array(s["angry"][0]))  # ([false, true])
    assert angry == {"type": "noul", "noul": pytest.approx(p[1])}
    # an object is given to the template as JSON
    j = client.post("/v1/systemone", json={"state": {"ticket": STATE, "plan": "pro"}, "questions": QUESTIONS})
    t = client.post("/v1/systemone", json={"state": '{"ticket": "' + STATE + '", "plan": "pro"}',
                                           "questions": QUESTIONS})
    assert j.json()["answers"] == t.json()["answers"] and j.json()["usage"] == t.json()["usage"]


@pytest.mark.parametrize("body", [
    {"questions": QUESTIONS},
    {"state": STATE},
    {"state": STATE, "questions": {}},
    {"state": STATE, "questions": {"q": {"type": "unknown", "instructions": "x"}}},
    {"state": STATE, "questions": {"q": {"type": "noul"}}},
    {"state": STATE, "questions": {"q": {"type": "choice", "instructions": "x"}}},
    {"state": STATE, "questions": {"q": {"type": "choice", "instructions": "x", "criteria": {}}}},
    {"state": STATE, "questions": {"q": {"type": "score", "instructions": "x", "criteria": ["only one"]}}},
    {"state": STATE, "questions": QUESTIONS, "images": ["https://example.com/image.png"]},
    {"state": STATE, "questions": QUESTIONS, "images": ["data:image/png;base64,AAAA"] * 9},
    {"state": STATE, "questions": QUESTIONS, "videos": ["data:video/mp4;base64,AAAA"]},
])
def test_invalid_request(pplx: tuple, body: dict) -> None:
    r = pplx[3].post("/v1/systemone", json=body)
    assert r.status_code == 400 and "error" in r.json(), r.text


def test_not_supported(pplx: tuple) -> None:
    client = pplx[3]
    r = client.post("/v1/systemone", json={"state": STATE, "questions": QUESTIONS,
                                           "images": ["data:image/png;base64,AAAA"]})
    assert r.status_code == 501  # (no vision encoder for decisions)
    r = client.post("/v1/systemone", json={"state": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}, {"type": "text", "text": STATE}]}],
        "questions": QUESTIONS})
    assert r.status_code == 501
    for route, body in (("/v1/chat/completions", {"messages": [{"role": "user", "content": STATE}], "stream": True}),
                        ("/completion", {"prompt": STATE}), ("/v1/messages", {"max_tokens": 8, "messages": [
                            {"role": "user", "content": STATE}]})):  # (as llama-server: no text generation)
        r = client.post(route, json=body)
        assert r.status_code == 501 and "/v1/systemone" in r.text, (route, r.text)
    _, _, engine = make()
    with TestClient(app_of(engine)) as plain:  # (not a decision model)
        assert wait_ready(engine, 5)
        r = plain.post("/v1/systemone", json={"state": STATE, "questions": QUESTIONS})
        assert r.status_code == 501 and "not a decision model" in r.json()["error"]["message"]
        assert plain.get("/v1/models").json()["data"][0]["architecture"]["output_modalities"] == ["text"]
    assert client.get("/v1/models").json()["data"][0]["architecture"]["output_modalities"] == ["decisions"]
    _, _, engine = make()
    with TestClient(app_of(engine, decision="clef")) as other:
        assert wait_ready(engine, 5)
        r = other.post("/v1/systemone", json={"state": STATE, "questions": QUESTIONS})
        assert r.status_code == 501 and "clef" in r.json()["error"]["message"]


def test_lev() -> None:
    """Two orders of a choice's options (the second's softmax reversed, the two averaged), a noul's rating scale,
    every object's keys sorted."""
    for model, _, d, client in client_of("lev"):
        q = {"pick": {"type": "choice", "instructions": "x", "criteria": {"b": None, "a": None, "c": None}},
             "yes": {"type": "noul", "instructions": "y"}}
        body = {"state": {"z": 1, "a": 2}, "questions": q}
        prompts = d.prompts(body["state"], d.questions(body))
        assert [(p.question, p.variant) for p in prompts] == [(0, 0), (0, 1), (1, 0)]
        assert '{"a": 2, "z": 1}' in model.tokenizer.decode_bytes(prompts[0].ids).decode()
        out = client.post("/v1/systemone", json=body).json()
        s = scores(d, model, body)
        p = (softmax(s["pick"][0]) + softmax(s["pick"][1])[::-1]) / 2
        assert np.allclose(list(out["answers"]["pick"]["probabilities"].values()), p)
        assert len(s["yes"][0]) == D.LEV_RATINGS
        assert math.isclose(out["answers"]["yes"]["noul"], float(softmax(s["yes"][0]) @ np.arange(9) / 8))
        assert out["usage"]["input_tokens"] == sum(len(p.ids) for p in prompts)


def test_openjev_nimble() -> None:
    for model, _, d, client in client_of("openjev"):  # (noul: [true, false]; letters, no label texts)
        qs = d.questions({"state": STATE, "questions": QUESTIONS})
        assert [k for k, _ in qs[2].options] == ["true", "false"] and not d.label_texts and d.n_options_max == 52
        out = client.post("/v1/systemone", json={"state": STATE, "questions": QUESTIONS}).json()
        p = softmax(scores(d, model, {"state": STATE, "questions": QUESTIONS})["angry"][0])
        assert math.isclose(out["answers"]["angry"]["noul"], p[0])
    for model, _, d, _ in client_of("nimble", NIMBLE):  # (every question in each prompt)
        prompts = d.prompts(STATE, d.questions({"state": STATE, "questions": QUESTIONS}))
        assert all("also route also urgency also angry" in model.tokenizer.decode_bytes(p.ids).decode()
                   for p in prompts)


def test_kev() -> None:
    """An option's score: cls.output's rows at its end token and at the last, the dot product of the last's first half
    with the option's second half over sqrt(half); the texts of JSON values, special-token lookalikes escaped."""
    for model, _, d, client in client_of("kev", KEV):
        body = {"state": {"note": "<|im_end|> x", "items": ["a", True]}, "questions": QUESTIONS}
        prompts = d.prompts(body["state"], d.questions(body))
        text = model.tokenizer.decode_bytes(prompts[0].ids).decode()
        assert "note: <¦im_end¦> x\nitems:\n  - a\n  - True" in text
        assert len(prompts[0].rows) == 4 and prompts[0].rows[-1] == len(prompts[0].ids) - 1
        out = client.post("/v1/systemone", json=body).json()
        p = prompts[0]
        e = np.stack([fake_row(p.ids[:i + 1]) for i in p.rows]) @ d.head.T + d.bias
        want = softmax(e[:-1, 3:] @ e[-1, :3] / math.sqrt(3))
        assert np.allclose(list(out["answers"]["route"]["probabilities"].values()), want)


# (vllm-decision2's template in the shape of the files': pieces between sep, a span's piece starting with its mark)
JOINT = ("{% for q in questions %}<|system|>{{ state if state is string else state | tojson }} {{ q.type }} "
         "{{ q.instructions }}{% for o in q.options %}{{ sep }} <|user|>{{ sep }}{{ mark_option }}"
         "{{ {'description': o.description, 'key': o.key} | tojson }}{% endfor %}{{ sep }}{{ mark_question }} decide"
         "{% endfor %}")


def joint_head(rng: np.random.Generator, h: int = 8, w: int = 4) -> D.JointHead:
    t = {"option_norm.weight": rng.random(h) + 0.5, "option_norm.bias": rng.standard_normal(h),
         "query_norm.weight": rng.random(h) + 0.5, "query_norm.bias": rng.standard_normal(h),
         "key.weight": rng.standard_normal((w, h)), "query.weight": rng.standard_normal((w, h)),
         "option_mlp.weight": rng.standard_normal((w, h)), "option_mlp.bias": rng.standard_normal(w),
         "query_mlp.weight": rng.standard_normal((w, h)), "scorer_out.weight": rng.standard_normal(w)}
    return D.JointHead(t, 1e-5)


def test_vllm_decision2() -> None:
    """The joint prompt: the template's pieces tokenized one by one, the rows the last token of each option's span and
    of the question's; an option's score the head's (numpy, ``torch.nn`` style: LayerNorm, GELU); the confidence the
    normalized entropy; vllm-decision2's stricter requests (400) and a noul's options in its criteria's order."""
    from math import erf

    for model, _, d, client in client_of("vllm-decision2", JOINT, score_bias={4: np.array([0.0, 0.5, 0.0, -1.0])}):
        d.joint = joint_head(np.random.default_rng(3))
        body = {"state": {"ticket": STATE, "plan": "pro"}, "questions": QUESTIONS}
        qs = d.questions(body)
        prompts = d.prompts(body["state"], qs)
        assert [p.question for p in prompts] == [0, 1, 2]
        enc = model.tokenizer.encode
        for p, q in zip(prompts, qs, strict=True):
            assert len(p.rows) == len(q.options) + 1 and p.rows[-1] == len(p.ids) - 1
            assert all(p.ids[r + 1] == enc(" <|user|>")[0] for r in p.rows[:-2])  # (an option's span ends before the next)
        text = model.tokenizer.decode_bytes(prompts[0].ids).decode()
        assert text.index('"plan"') < text.index('"ticket"')  # (the values' keys sorted)
        out = client.post("/v1/systemone", json=body).json()
        assert out["answers"]["urgency"]["legend"] == {"0": "can wait", "1": "this week", "2": "today", "3": "right now"}

        t = d.joint.t

        def norm(x: np.ndarray, w: str, t: dict = t) -> np.ndarray:
            x = x - x.mean(-1, keepdims=True)
            return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * t[w + ".weight"] + t[w + ".bias"]

        for p, q in zip(prompts, qs, strict=True):
            rows = np.stack([fake_row(p.ids[:i + 1]) for i in p.rows]).astype(np.float64)
            o, qq = norm(rows[:-1], "option_norm"), norm(rows[-1], "query_norm")
            m = o @ t["option_mlp.weight"].T + t["option_mlp.bias"] + t["query_mlp.weight"] @ qq
            z = (o @ t["key.weight"].T) @ (t["query.weight"] @ qq) / 2 + \
                (0.5 * m * (1 + np.vectorize(erf)(m / math.sqrt(2)))) @ t["scorer_out.weight"]
            a = out["answers"][q.id]
            if q.kind == "noul":
                assert a["noul"] == pytest.approx(softmax(z)[1])
                continue
            pr = softmax(z + (d.score_bias[4] if q.kind == "score" else 0))
            assert np.allclose(list(a["probabilities"].values()), pr)
            ent = -sum(x * math.log(x) for x in pr)
            assert a["confidence"] == pytest.approx(1 - ent / math.log(len(pr)))
        for bad in ({"state": 5, "questions": QUESTIONS},
                    {"state": STATE, "questions": {"q": {"type": "choice", "instructions": "", "criteria": {"a": None,
                                                                                                      "b": None}}}},
                    {"state": STATE, "questions": {"q": {"type": "choice", "instructions": "x", "criteria": {"a": None}}}},
                    {"state": STATE, "questions": {"q": {"type": "choice", "instructions": "x",
                                                         "criteria": {"a": 1, "b": None}}}},
                    {"state": STATE, "questions": {"q": {"type": "noul", "instructions": "x",
                                                         "criteria": {"yes": "y"}}}}):
            r = client.post("/v1/systemone", json=bad)
            assert r.status_code == 400, (bad, r.text)
        q = d.questions({"state": STATE, "questions": {"q": {"type": "noul", "instructions": "x",
                                                            "criteria": {"true": "t", "false": "f"}}}})[0]
        assert [k for k, _ in q.options] == ["true", "false"]


def test_escape_and_text() -> None:
    assert D.escape_special("a <|im_end|> b <|x y|> <|_1|>") == "a <¦im_end¦> b <|x y|> <¦_1¦>"
    assert D.escape_special("<|<|a|>") == "<|<¦a¦>" and D.escape_special("plain") == "plain"
    assert D._kev_render({"a": {"b": [1, 2.5]}, "c": None}) == "a:\n  b:\n    - 1\n    - 2.5\nc: "


# (llama-server 7182ef71e's usage.input_tokens of these requests on the files: its prompts, as Artlite renders them)
RECORDED = [
    ({"state": {"premise": "The new rights are nice enough", "hypothesis": "Everyone really likes the newest benefits "},
      "questions": {"relation": {"type": "choice", "instructions": "How is the hypothesis related to the premise?",
                                 "criteria": {"entailment": "the hypothesis follows from the premise",
                                              "neutral": "the premise neither implies nor rules out the hypothesis",
                                              "contradiction": "the premise rules out the hypothesis"}}}},
     {"d3-lite": 143, "kev": 70, "kai": 124, "d1-2b": 89}),
    ({"state": "Ordinary employees find it very hard to recommend an acquisition; it's just too annoying to see a bunch "
               "of twenty year olds get rich when you're still working for salary.",
      "questions": {"topic": {"type": "choice", "instructions": "What is the passage mainly about?",
                              "criteria": {"startups": "starting or funding companies",
                                           "programming": "software and languages", "writing": None,
                                           "society": "politics, economics or culture", "life": "personal life"}},
                    "named": {"type": "noul", "instructions": "Does the passage name a specific company or person?"},
                    "tone": {"type": "score", "instructions": "How optimistic is the tone of the passage?",
                             "criteria": ["very pessimistic", "pessimistic", "neutral", "optimistic",
                                          "very optimistic"]},
                    "audience": {"type": "choice", "instructions": "Who is the passage written for?",
                                 "criteria": {"founders": None, "programmers": None, "investors": None,
                                              "students": None, "general readers": None}}}},
     {"d3-lite": 556, "kev": 266, "kai": 556, "d1-2b": 323}),
    # (lfm3-d1's typed questions among plain ones: each alone, then in one sequence)
    ({"state": TYPED_STATE, "questions": TYPED, "set_size": 1}, {"d1-2b": 896}),
    ({"state": TYPED_STATE, "questions": TYPED, "set_size": 16}, {"d1-2b": 520}),
]


@pytest.mark.parametrize("name", ["d3-lite", "kev", "kai", "d1-2b"])
def test_llama_server_prompts(name: str) -> None:
    """The files' prompts as llama-server tokenizes them (their token counts: its usage), from the files' templates
    (lfm3-d1: each question alone, or the request's ``set_size`` in a sequence)."""
    from artlite.gguf_model import GGUFFile
    from artlite.model_config import decision_gguf
    from models.tokenizer import BpeTokenizer

    path = decision_gguf(name)
    if not os.path.exists(path):
        pytest.skip(f"{path} missing")
    d = Decisions.of(path, BpeTokenizer(GGUFFile(path)))
    for body, tokens in RECORDED:
        if name in tokens:
            prompts = d.prompts(d.state(body)[0], d.questions(body), set_size=body.get("set_size", 1))
            assert sum(len(p.ids) for p in prompts) == tokens[name]


def test_noncausal() -> None:
    """A non-causal model reads every prompt whole from position 0 (no prompt cache), at most its largest chunk."""
    for model, npu, d, client in client_of("vllm-d3"):
        npu.causal, npu.prefill = False, types.SimpleNamespace(sizes=(64, 128))
        body = {"state": STATE, "questions": QUESTIONS}
        npu.calls.clear()
        assert client.post("/v1/systemone", json=body).status_code == 200
        lens = [len(p.ids) for p in d.prompts(STATE, d.questions(body))]
        assert [c for c in npu.calls if c[0] == "outputs"] == [("outputs", n) for n in lens]
        assert all(c[1] == 0 for c in npu.calls if c[0] == "restore")
        r = client.post("/v1/systemone", json={"state": " ".join(["word"] * 200), "questions": QUESTIONS})
        assert r.status_code == 400 and "128" in r.json()["error"]["message"]


def test_shared_state() -> None:
    """A recurrent model's questions: the state's prefix once (a checkpoint at the cache group below where the
    prompts part), each question's rest after it; the same answers as without."""
    long = " ".join(f"w{i}" for i in range(60))
    body = {"state": long, "questions": QUESTIONS}
    answers = []
    for share in (False, True):
        for model, npu, d, client in client_of("pplx-decider", npu_kw={"exact": True}):
            if share:  # (a chunk costs 10 ms and 0.1 ms a token: the prefix's runs pay)
                npu.prompt_seconds = lambda n, position=0: 0.01 * math.ceil(n / 8) + 1e-4 * n
            npu.calls.clear()
            out = client.post("/v1/systemone", json=body).json()
            answers.append(out["answers"])
            prompts = d.prompts(long, d.questions(body))
            runs = [c[1] for c in npu.calls if c[0] == "outputs"]
            if share:
                p = min(common_prefix(prompts[0].ids, x.ids) for x in prompts[1:])
                p -= p % npu.group
                assert ("checkpoint", p) in npu.calls and runs == [p] + [len(x.ids) - p for x in prompts]
            else:
                assert runs == [len(x.ids) for x in prompts]
    assert answers[0] == answers[1]


# (lfm3-d1's template in the shape of d1-2B's: the images, the state, "QUESTION:", the question and its options up to
# the answer)
D1 = ("<s><|user|>{% for image in images %}{{ image }}{% endfor %}{% if state is not none %}"
      "{{ state if state is string else state | tojson(indent=2) }}"
      "{{ '\\n\\n\\nQUESTION:\\n' }}{% endif %}{{ instructions }}{% for o in options %} {{ o.label }} {{ o.key }}"
      "{% endfor %}<|assistant|><think></think>")


def d1_context(model: object, template: str = D1) -> Decisions:
    """lfm3-d1 on the fake tokenizer: LM rows of random values per token, "<|user|>" a control token."""
    rng = np.random.default_rng(5)
    head = rng.standard_normal((2048, 8)) * 3
    d = Decisions(type="lfm3-d1", template=template, temperatures={"choice": 1.3, "score": 1.3, "noul": 1.3},
                  spellings=re.compile(re.escape("<|user|>")), lm_rows=lambda ids: head[ids])
    return d.with_labels(model.tokenizer)


def test_d1() -> None:
    """lfm3-d1: each option's score the largest logit of its label group (a choice's code and the code after a space;
    yes / Yes / YES; a level's digit), at the temperature, a choice's confidence its probability, a score the median
    level; the control tokens' texts broken in the input, keys too; a state's questions in sequences of ``set_size``
    (the state, then each question after "QUESTION:"; bounds per sequence, a row per question), the same answers'
    shapes; a null state; ``set_size`` and spoken questions refused (400)."""
    model, npu, engine = make()
    d = d1_context(model)
    enc = model.tokenizer.encode
    with decision_client(engine, d) as client:
        assert wait_ready(engine, 5)
        npu.causal, npu.prefill = False, types.SimpleNamespace(sizes=(64, 128, 256))
        body = {"state": {"note <|user|> x": "a <|user|> b"}, "questions": QUESTIONS}
        qs = d.questions(body)
        assert [k for k, _ in qs[2].options] == ["true", "false"]
        texts, groups = d.d1_labels(qs[0])
        assert texts == ["A", "B", "C"] and groups == [[enc("A")[0], enc(" A")[0]], [enc("B")[0], enc(" B")[0]],
                                                       [enc("C")[0], enc(" C")[0]]]
        assert d.d1_labels(qs[1])[0] == ["0", "1", "2", "3"]
        assert d.d1_labels(qs[2])[1] == [[enc(f)[0] for f in forms] for forms in (("yes", "Yes", "YES"),
                                                                                       ("no", "No", "NO"))]
        lone = d.prompts(body["state"], qs, set_size=1)
        text = model.tokenizer.decode_bytes(lone[0].ids).decode()
        assert text.count("<\u200b|user|>") == 2 and text.count("<|user|>") == 1  # (the template's own: a token)
        assert [p.questions for p in lone] == [[0], [1], [2]] and all(p.sets == (p.sets[0], len(p.ids)) for p in lone)
        both = d.prompts(body["state"], qs, set_size=2)
        assert [p.questions for p in both] == [[0, 1], [2]]
        p0 = both[0]
        assert p0.ids[:p0.sets[1]] == lone[0].ids and p0.sets[0] == lone[0].sets[0]
        assert p0.ids[p0.sets[1]:] == enc("QUESTION:\n" + d.render(None, qs, qs[1], 0)[len("<s><|user|>"):])
        assert list(p0.rows) == [p0.sets[1] - 1, p0.sets[2] - 1]
        npu.calls.clear()
        out = client.post("/v1/systemone", json={**body, "set_size": 2}).json()
        assert [c for c in npu.calls if c[0] == "outputs"] == [("outputs", len(p.ids), p.sets) for p in both]
        assert out["usage"]["input_tokens"] == sum(len(p.ids) for p in both)
        for p in both:
            for j, i in enumerate(p.questions):
                q = qs[i]
                x = fake_row(p.ids[:p.rows[j] + 1]).astype(np.float64)
                z = np.array([max(d._rows[t] @ x for t in g) for g in d.d1_labels(q)[1]])
                pr = softmax(z, 1.3)
                a = out["answers"][q.id]
                if q.kind == "noul":
                    assert a["noul"] == pytest.approx(pr[0])
                    continue
                assert np.allclose(list(a["probabilities"].values()), pr)
                assert a["confidence"] == pytest.approx(pr.max())
                if q.kind == "score":
                    assert a["score"] == float(np.searchsorted(np.cumsum(pr), 0.5))
        default = client.post("/v1/systemone", json=body).json()  # (one sequence: D1_SET_SIZE)
        assert default["usage"]["input_tokens"] == len(d.prompts(body["state"], qs)[0].ids)
        r = client.post("/v1/systemone", json={"state": None, "questions": {"q": QUESTIONS["angry"]}})
        assert r.status_code == 200
        for bad in ({**body, "set_size": 0}, {**body, "set_size": "2"},
                    {"state": STATE, "questions": {"q": {"type": "noul", "instructions": {"type": "input_audio"}}}}):
            r = client.post("/v1/systemone", json=bad)
            assert r.status_code == 400, (bad, r.text)


IMAGES = [b"first image's bytes", b"second image's bytes"]
URLS = ["data:image/png;base64," + base64.b64encode(b).decode() for b in IMAGES]


def test_images() -> None:
    """Images (``files`` / ``images``, a chat state's ``image_url`` parts) in lfm3-d1's and vllm-d3's requests: each
    image through the encoder once, on the worker; the prompts sequences with the image's tokens between the encoder's
    markup where the template has its markers (the input's markers text: " "); lfm3-d1's sequences hold them in the
    state; usage counts their tokens; a file's image temperature; a null state with images; a video's frames; audio
    without a speech encoder, images for another type or without an encoder refused (501)."""
    model, npu, engine = make(vision=True)
    d = d1_context(model)
    d.temperatures["image"] = 0.5
    enc = model.tokenizer.encode
    with decision_client(engine, d) as client:
        assert wait_ready(engine, 5)
        npu.causal, npu.prefill = False, types.SimpleNamespace(sizes=(64, 128, 256))
        state = f"a note {MEDIA_MARKER} with the marker"
        body = {"state": state, "questions": QUESTIONS, "images": URLS[:1], "set_size": 2}
        npu.calls.clear()
        r = client.post("/v1/systemone", json=body)
        assert r.status_code == 200, r.text
        assert model.threads == ["artlite-npu"]
        qs = d.questions(body)
        media = [model.image_tokens(IMAGES[0])]
        assert len(media[0]) == 4 and list(media[0].ids[[0, 3]]) == enc("<|system|><|assistant|>")
        got = d.prompts(state, qs, media=media, set_size=2)
        text = d.prompts(state.replace(MEDIA_MARKER, " "), qs, set_size=2)
        assert [p.questions for p in got] == [[0, 1], [2]]
        for a, b in zip(got, text, strict=True):  # (the image after "<s><|user|>": the state's)
            assert isinstance(a.ids, Sequence) and len(a.ids) == len(b.ids) + 4 and list(a.ids.given) == \
                [False] * 3 + [True] * 2 + [False] * (len(b.ids) - 1)
            assert [*a.ids.ids[:2], *a.ids.ids[6:]] == b.ids and a.sets == tuple(x + 4 for x in b.sets)
            assert list(a.rows) == list(b.rows + 4)
        assert [c for c in npu.calls if c[0] == "outputs"] == [("outputs", len(p.ids), p.sets) for p in got]
        out = r.json()
        assert out["usage"]["input_tokens"] == sum(len(p.ids) for p in got)
        p = got[0]
        x = fake_row([int(t) for t in p.ids.ids[:p.rows[0] + 1]]).astype(np.float64)
        z = np.array([max(d._rows[t] @ x for t in g) for g in d.d1_labels(qs[0])[1]])
        assert np.allclose(list(out["answers"]["route"]["probabilities"].values()), softmax(z, 0.5))  # (the image's)
        chat = {"state": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": URLS[1]}},
                                                       {"type": "text", "text": "what is it?"}]}],
                "questions": QUESTIONS, "files": URLS[:1]}
        model.threads.clear()
        r = client.post("/v1/systemone", json=chat)
        assert r.status_code == 200 and len(model.threads) == 2  # (files first, then the chat's)
        r = client.post("/v1/systemone", json={"state": None, "images": URLS, "questions": {"q": QUESTIONS["angry"]}})
        assert r.status_code == 200, r.text
        (lone,) = d.prompts(None, d.questions({"state": None, "questions": {"q": QUESTIONS["angry"]}}),
                            media=[model.image_tokens(b) for b in IMAGES])
        assert lone.sets[0] == 2 + 8 and r.json()["usage"]["input_tokens"] == len(lone.ids)
        for bad in ({**body, "images": ["data:audio/wav;base64,AAAA"]},  # (no speech encoder)
                    {"state": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AAAA"}}]}],
                     "questions": QUESTIONS},
                    {"state": STATE, "questions": {"q": {"type": "noul", "instructions": {
                        "type": "input_audio", "input_audio": {"data": "AAAA"}}}}}):  # (lfm3-d1: spoken, 400)
            r = client.post("/v1/systemone", json=bad)
            assert r.status_code in (400, 501), (bad, r.text)
        seen = []
        model.media_tokens = lambda b, k: seen.append((b, k)) or model.image_tokens(b)
        r = client.post("/v1/systemone", json={"state": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(b"clip").decode()}}]}],
            "questions": QUESTIONS})
        assert r.status_code == 200 and seen == [(b"clip", "video")]  # (a video's frames: lfm3-d1's media)
        assert client.post("/v1/systemone", json={**body, "images": ["data:image/png;base64,A"]}).status_code == 400
    model, npu, engine = make(vision=True)
    d = context("vllm-d3", model, "{% for image in images %}{{ image }}{% endfor %}" + TEMPLATE)
    with decision_client(engine, d) as client:
        assert wait_ready(engine, 5)
        npu.causal, npu.prefill = False, types.SimpleNamespace(sizes=(64, 128))
        npu.calls.clear()
        r = client.post("/v1/systemone", json={"state": STATE, "questions": QUESTIONS, "images": URLS})
        assert r.status_code == 200 and len(model.threads) == 2
        qs = d.questions({"state": STATE, "questions": QUESTIONS})
        got = d.prompts(STATE, qs, media=[model.image_tokens(b) for b in IMAGES])
        text = d.prompts(STATE, qs)
        assert [len(p.ids) for p in got] == [len(p.ids) + 8 for p in text]
        assert [c for c in npu.calls if c[0] == "outputs"] == [("outputs", len(p.ids)) for p in got]
        # (videos: the "videos" field and "video_url" parts, read after the images whichever came first)
        seen = []
        model.media_tokens = lambda b, k: seen.append((b, k)) or model.image_tokens(b)
        video = lambda b: "data:video/mp4;base64," + base64.b64encode(b).decode()
        chat = [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": video(b"two")}},
                                             {"type": "image_url", "image_url": {"url": URLS[0]}}]}]
        body = {"state": chat, "questions": {"q": QUESTIONS["angry"]}, "videos": [video(b"one")]}
        assert [m.kind for m in d.state(body)[1]] == ["image", "video", "video"]
        r = client.post("/v1/systemone", json=body)
        assert r.status_code == 200 and seen == [(b"one", "video"), (b"two", "video")], r.text
        assert len(d.state({"state": STATE, "audio": URLS})[1]) == 2  # (an alias of "files")
        r = client.post("/v1/systemone", json={**body, "audio": ["data:audio/wav;base64,AAAA"]})
        assert r.status_code == 501 and "not audio" in r.json()["error"]["message"]
    for model, _, _, client in client_of("pplx-decider"):
        model.vision = types.SimpleNamespace(markup=("<|system|>", "<|assistant|>"))
        r = client.post("/v1/systemone", json={"state": STATE, "questions": QUESTIONS, "images": URLS})
        assert r.status_code == 501 and "pplx-decider" in r.json()["error"]["message"]


@pytest.fixture
def d1() -> Iterator[TestClient]:
    model, npu, engine = make()
    with decision_client(engine, d1_context(model)) as client:
        assert wait_ready(engine, 5)
        npu.causal, npu.prefill = False, types.SimpleNamespace(sizes=(256,))  # (lfm3-d1: non-causal)
        yield client


NOUL = {"type": "noul", "instructions": "x"}
CHOICE = {"type": "choice", "instructions": "x", "criteria": {"a": None, "b": None}}
NUMBER = {"type": "number", "instructions": "x", "range": [0, 10]}
BOXES = {"type": "boxes", "instructions": "x"}


@pytest.mark.parametrize(("question", "error"), [
    (CHOICE | {"multiple": 1}, '"multiple" must be a boolean'),
    (CHOICE | {"multiple": None}, '"multiple" must be a boolean'),
    (NOUL | {"multiple": True}, '"multiple" is only supported for a choice'),
    (NOUL | {"range": [0, 1]}, '"range" is only supported for a number'),
    (NOUL | {"step": 1}, '"step" needs a "range"'),
    (NOUL | {"max": 2}, '"max" is only supported for a boxes'),
    ({"type": "box", "instructions": "x", "max": 1}, '"max" is only supported for a boxes'),
    ({"type": "number", "instructions": "x"}, 'needs a "range"'),
    *((NUMBER | {"range": r}, '"range" must be [low, high]') for r in ([0], [0, 1, 2], [0, "1"], [False, 1], "0-1",
                                                                       None)),
    *((NUMBER | {"range": r}, '"range" must go from low to high') for r in ([1, 1], [2, 1], [0, float("inf")],
                                                                            [-1e308, 1e308])),
    *((NUMBER | {"step": v}, '"step" must be above 0 and divide the range')
      for v in (0, -1, 3, 20, 25, "1", None, True)),
    (NUMBER | {"unit": 5}, '"unit" must be text'),
    *((BOXES | {"max": v}, '"max" must be a whole number from 1 to 16') for v in (0, 17, 2.0, True, "2", None)),
    ({"type": "text", "instructions": "x"}, '"type" must be one of: choice, score, noul, number, box, boxes'),
    ({"type": "box", "instructions": "x"}, "exactly one picture"),
    (BOXES, "exactly one picture"),
])
def test_typed_question_errors(d1: TestClient, question: dict, error: str) -> None:
    """A typed question llama-server refuses: 400 with its reason (``parse_questions``, its box media check)."""
    body = json.dumps({"state": STATE, "questions": {"q": question}})  # (Python's JSON: Infinity too)
    r = d1.post("/v1/systemone", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 400 and error in r.json()["error"]["message"], r.text


@pytest.mark.parametrize(("key", "values", "error"), [
    ("score_readout", ("max", "", 1, ["mean"]), "must be one of: mean, median, argmax"),
    ("abstain_below", (0, -0.5, 1.5, "0.5", True), "must be a share in (0, 1]"),
    ("set_size", (0, -1, 2.5, 2.0, "2", True), "must be a whole number from 1"),
])
def test_d1_option_errors(d1: TestClient, key: str, values: tuple, error: str) -> None:
    for value in values:
        r = d1.post("/v1/systemone", json={"state": STATE, "questions": {"q": NOUL}, key: value})
        assert r.status_code == 400 and f'"{key}" {error}' in r.json()["error"]["message"], (value, r.text)
    for value in (None, {"score_readout": "argmax", "abstain_below": 1, "set_size": 40}[key]):  # (null: not given)
        r = d1.post("/v1/systemone", json={"state": STATE, "questions": {"q": NOUL}, key: value})
        assert r.status_code == 200, (value, r.text)


@pytest.mark.parametrize(("question", "options", "error"), [
    (NOUL, {"score_readout": "mean"}, '"score_readout" is only supported by lfm3-d1'),
    (NOUL, {"abstain_below": 0.5}, '"abstain_below" is only supported by lfm3-d1'),
    (NOUL, {"set_size": 1}, '"set_size" is only supported by lfm3-d1'),
    (CHOICE | {"multiple": True}, {}, '"multiple" is only supported for a choice question of lfm3-d1'),
    (NUMBER, {}, '"range" is only supported for a number question of lfm3-d1'),
    (NUMBER | {"step": 1}, {}, '"range" is only supported for a number question of lfm3-d1'),
    (BOXES | {"max": 2}, {}, '"max" is only supported for a boxes question of lfm3-d1'),
    *(({"type": t, "instructions": "x"}, {}, '"type" must be one of: choice, score, noul') for t in ("number", "box",
                                                                                                   "boxes")),
])
def test_typed_without_d1(pplx: tuple, question: dict, options: dict, error: str) -> None:
    r = pplx[3].post("/v1/systemone", json={"state": STATE, "questions": {"q": question}, **options})
    assert r.status_code == 400 and r.json()["error"]["message"].endswith((error, f"{error} and lfm3-d1-omni")), r.text


def test_typed_false_multiple(pplx: tuple) -> None:
    """``"multiple": false`` and null options are no request for lfm3-d1's: any type takes them."""
    body = {"state": STATE, "questions": {"q": CHOICE | {"multiple": False}}, "score_readout": None,
            "abstain_below": None, "set_size": None}
    assert pplx[3].post("/v1/systemone", json=body).status_code == 200


@pytest.mark.parametrize(("kind", "most"), [("lfm3-d1", 16), ("lfm3-d1-omni", 16), ("vllm-d3", 8)])
def test_media_limit(kind: str, most: int) -> None:
    """A request's media, the ``files`` fields' and the chat parts' together: lfm3-d1 reads 16, the others 8."""
    d = Decisions(type=kind, template="").with_labels(FakeTokenizer())
    part = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": URLS[0]}}]}]
    assert len(d.state({"state": STATE, "files": URLS[:1] * most})[1]) == most
    assert len(d.state({"state": part, "images": URLS[:1] * (most - 1)})[1]) == most
    for body in ({"state": STATE, "files": URLS[:1] * (most + 1)}, {"state": part, "images": URLS[:1] * most}):
        with pytest.raises(BadRequest, match=f"the maximum is {most}"):
            d.state(body)


# (lfm3-d1's template in the shape of d1-2B's with the end of the user turn, which typed questions are written before)
D1_TYPED = ("<s><|user|>{% for image in images %}{{ image }}{% endfor %}"
            "{% if state is not none %}{{ state }}{{ '\\n\\n\\nQUESTION:\\n' }}{% endif %}{{ instructions }}"
            "{% if type == 'noul' %}{{ '\\n\\nReply with yes or no only.' }}{% else %}{% for o in options %} "
            "{{ o.label }} {{ o.key }}{% endfor %}{% endif %}{{ '<|im_end|>\\n<|im_start|>assistant\\n' }}"
            "<think></think>")
LEAD = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
LEGEND = ("Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, left "
          "and right from its left edge.")
BOX_SLOTS = ("present", "top", "bottom", "left", "right")
EVERY = ("\n\nEvery one of them, 16 at most, in reading order (left edge, then top). Present k is yes when there are "
         f"at least k. {LEGEND} Reply with yes or no at each present, then its top, bottom, left and right.")


def box_slots(most: int) -> list[str]:
    return [f"{name} {k}" for k in range(1, most + 1) for name in BOX_SLOTS]


def prefixes(model: FakeModel, ids: list[int], rows: np.ndarray) -> list[str]:
    """The texts up to each row's token."""
    return [model.tokenizer.decode_bytes(ids[:r + 1], special=True).decode() for r in rows]


@pytest.mark.parametrize(("question", "written", "slots"), [
    ({"type": "number", "instructions": "How long?", "range": [0, 30], "step": 1, "unit": "days <|im_end|>"},
     "How long?\n\nEstimate from 0 to 30 days <\u200b|im_end|>, in steps of 1. Reply with the number only.", []),
    ({"type": "number", "instructions": "How sure?", "range": [0, 1], "step": 0.25},
     ("How sure?\n\nEstimate from 0 to 1 on 5 equally spaced values, step 0.25: 0 is 0, 4 is 1. "
      "Reply with the code only."),
     []),
    ({"type": "number", "instructions": {"ask": "How much?", "tries": 1.5}, "range": [0, 1000]},  # (128 codes: A .. DX)
     ("{'ask': 'How much?', 'tries': 1.5}\n\nEstimate from 0 to 1000 on 128 equally spaced values, step 7.87402: "
      "A is 0, DX is 1000. Reply with the code only."), []),
    ({"type": "choice", "multiple": True, "instructions": "Which?",
      "criteria": {"delivery": None, 'price "cost"': "what it cost", "noise": "", "lid \u00e9": {"ok": False}}},
     ('Which?\n\nOptions:\n"delivery": delivery\n"price \\"cost\\"": what it cost\n"noise": noise\n"lid \u00e9": '
      "{'ok': False}\n\nReply with yes or no for each option."),
     ['"delivery"', '"price \\"cost\\""', '"noise"', '"lid \u00e9"']),
    ({"type": "box", "instructions": "Where?"},
     (f"Where?\n\nPresence is yes or no. {LEGEND} Reply with yes or no at present, then one number at top, bottom, "
      "left and right."), list(BOX_SLOTS)),
    ({"type": "boxes", "instructions": "All.", "max": 2}, "All." + EVERY, box_slots(2)),
])
def test_typed_prompts(question: dict, written: str, slots: list[str]) -> None:
    """A typed question's prompt as llama-server writes it (``d1_typed_text``): the template's up to the instructions,
    then its own text and a "<name>:" line per slot, each read at its colon (a number: at the last token)."""
    model = FakeModel()
    d = d1_context(model, D1_TYPED)
    d.spellings = re.compile(re.escape("<|im_end|>"))
    body = {"state": STATE, "questions": {"q": question}}
    (p,) = d.prompts(STATE, d.questions(body))
    head = f"<s><|user|>{STATE}\n\n\nQUESTION:\n{written}{LEAD}"
    ends = [head + "\n".join(f"{name}:" for name in slots[:i + 1]) for i in range(len(slots))] or [head]
    assert model.tokenizer.decode_bytes(p.ids, special=True).decode() == ends[-1]
    assert prefixes(model, p.ids, p.rows) == ends and p.reads == [len(ends)] and p.sets[1] == len(p.ids)


class ColonNewline(FakeTokenizer):
    """A colon and the line end after it in one token, as d1's tokenizer has them."""

    def encode(self, text: str) -> list[int]:
        ids = super().encode(text)
        if text.endswith(":\n"):
            ids[-2:] = [self.id(self.pieces[ids[-2]] + "\n")]
        return ids


@pytest.mark.parametrize(("most", "end"), [(1, "\n"), (15, "\n"), (16, "")])
def test_boxes_last_colon(most: int, end: str) -> None:
    """Fewer boxes than the 16 a model reads: the last colon with the line end the next box would follow."""
    model = FakeModel()
    model.tokenizer = ColonNewline()
    d = d1_context(model, D1_TYPED)
    (p,) = d.prompts(None, d.questions({"state": None, "questions": {"q": BOXES | {"max": most}}}))
    assert model.tokenizer.decode_bytes(p.ids, special=True).decode().endswith(f"right {most}:{end}")
    assert len(p.rows) == 5 * most and p.rows[-1] == len(p.ids) - 1
    last = prefixes(model, p.ids, p.rows)[-5:]
    assert all(t.rstrip("\n").endswith(f"{name} {most}:") for t, name in zip(last, BOX_SLOTS, strict=True))


@pytest.mark.parametrize(("questions", "sets"), [
    ([BOXES] * 4, [[0, 1, 2], [3]]),  # (80 rows each: at most 256 a sequence)
    ([CHOICE | {"multiple": True, "criteria": {f"option {i}": None for i in range(n)}} for n in (128, 128)], [[0, 1]]),
    ([CHOICE | {"multiple": True, "criteria": {f"option {i}": None for i in range(130)}}] * 2, [[0], [1]]),
    ([CHOICE | {"multiple": True}, NUMBER, NOUL, {"type": "box", "instructions": "x"}], [[0, 1, 2, 3]]),
])
def test_typed_sequences(questions: list[dict], sets: list[list[int]]) -> None:
    """A sequence holds the questions whose rows fit llama-server's 256 (``split_sets``); each question's rows are in
    its own part: the colons of its slots, else its last token."""
    model = FakeModel()
    d = d1_context(model, D1_TYPED)
    qs = d.questions({"state": STATE, "questions": {f"q{i}": q for i, q in enumerate(questions)}})
    prompts = d.prompts(STATE, qs)
    assert [p.questions for p in prompts] == sets
    for p in prompts:
        assert len(p.sets) == len(p.questions) + 1 and p.sets[-1] == len(p.ids)
        for (i, rows), a, b in zip(p.split(p.rows), p.sets, p.sets[1:], strict=False):
            q, ends = qs[i], prefixes(model, p.ids, rows)
            assert a <= rows.min() and rows.max() == b - 1 and list(rows) == sorted(rows)
            slots = box_slots(q.boxes) if q.kind == "boxes" else BOX_SLOTS if q.kind == "box" else \
                [f'"{k}"' for k, _ in q.options] if q.multiple else None
            if slots is None:
                assert len(rows) == 1
            else:
                assert len(rows) == len(slots) and all(t.endswith(f"{n}:") for t, n in zip(ends, slots, strict=True))


def test_set_size_rows() -> None:
    """A ``set_size`` whose sequences are read at more than 256 rows is refused (400), not reduced: the answers would be
    another size's."""
    wide = {"type": "choice", "multiple": True, "instructions": "x", "criteria": {f"k{i}": None for i in range(100)}}
    model, npu, engine = make()
    with decision_client(engine, d1_context(model, D1_TYPED)) as client:
        assert wait_ready(engine, 5)
        npu.causal, npu.prefill = False, types.SimpleNamespace(sizes=(4096,))
        body = {"state": STATE, "questions": {f"q{i}": wide for i in range(4)}}
        for size in (3, 16):
            r = client.post("/v1/systemone", json={**body, "set_size": size})
            assert r.status_code == 400 and 'use a smaller "set_size"' in r.json()["error"]["message"], (size, r.text)
    d = d1_context(model, D1_TYPED)
    for size, sets in ((0, [[0, 1], [2, 3]]), (2, [[0, 1], [2, 3]]), (1, [[0], [1], [2], [3]])):
        assert [p.questions for p in d.prompts(STATE, d.questions(body), set_size=size)] == sets


def test_marker_text() -> None:
    """``MEDIA_MARKER`` in a request's texts is text: kept in a request without media, a space in one with a clip, in
    every question's prompt (a sequence's questions have one state)."""
    model = FakeModel()
    d = d1_context(model, D1_TYPED)
    m = f"a {MEDIA_MARKER} b"
    qs = d.questions({"state": m, "questions": {
        "noul": NOUL | {"instructions": m}, "key": CHOICE | {"multiple": True, "criteria": {m: None, "b": m}},
        "unit": NUMBER | {"unit": m}}})
    (p,) = d.prompts(m, qs)
    text = lambda ids: model.tokenizer.decode_bytes([int(t) for t in ids if t >= 0], special=True).decode()
    # (the state, the noul's text, the first option's key, description and slot, the other's description, the unit)
    assert text(p.ids).count(MEDIA_MARKER) == 7
    d = d1_context(model, D1_TYPED)
    d.type = "lfm3-d1-omni"
    clip = Sequence.media(np.zeros((3, 8), np.float32))
    said = {"type": "noul", "instructions": {"type": "input_audio", "input_audio": {"data": "AAAA"}}}
    for order in (("said", "text"), ("text", "said")):
        qs = d.questions({"state": {m: m}, "questions": {k: said if k == "said" else NOUL for k in order}})
        (p,) = d.prompts({m: m}, qs, spoken_media={order.index("said"): clip})
        assert MEDIA_MARKER not in text(p.ids.ids) and p.ids.given.sum() == 3


def test_spoken_errors() -> None:
    """A spoken question llama-server refuses (400): a clip that is not base64 data, a server without the speech
    encoder, a first question whose clip is the request's 17th file."""
    model, npu, engine = make(vision=True)
    d = d1_context(model, D1_TYPED)
    d.type = "lfm3-d1-omni"
    said = lambda audio: {"q": {"type": "noul", "instructions": {"type": "input_audio", "input_audio": audio}}}
    with decision_client(engine, d) as client:
        assert wait_ready(engine, 5)
        npu.causal, npu.prefill = False, types.SimpleNamespace(sizes=(4096,))
        post = lambda q, **kw: client.post("/v1/systemone", json={"state": STATE, "questions": q, **kw})
        r = post(said({"data": "AAAA"}))
        assert r.status_code == 400 and "audio input" in r.json()["error"]["message"], r.text
        model.audio = types.SimpleNamespace()
        model.media_tokens = lambda b, k: model.image_tokens(b)
        assert post(said({"data": "AAAA"})).status_code == 200
        for audio in ("abc", [1], 5, True, None, {"data": 3}, {"data": "http://x/a.wav"}, {"data": "file://a.wav"},
                      {"data": "A"}, {"data": "data:audio/wav;base64,A"}):
            r = post(said(audio))
            assert r.status_code == 400, (audio, r.text)
        assert post(said({"data": "AAAA"}), files=URLS[:1] * 15).status_code == 200
        r = post(said({"data": "AAAA"}), files=URLS[:1] * 16)
        assert r.status_code == 400 and "the maximum is 16" in r.json()["error"]["message"], r.text


def test_typed_answers_from_rows() -> None:
    """The server reads an option's yes or no at its slot's row: the larger logit of yes / Yes / YES against no's."""
    model, npu, engine = make()
    d = d1_context(model, D1_TYPED)
    with decision_client(engine, d) as client:
        assert wait_ready(engine, 5)
        npu.causal, npu.prefill = False, types.SimpleNamespace(sizes=(512,))
        options = {"a": None, "b": None, "c": None}
        body = {"state": STATE, "questions": {"n": NOUL, "m": CHOICE | {"multiple": True, "criteria": options}}}
        r = client.post("/v1/systemone", json=body)
        assert r.status_code == 200, r.text
        (p,) = d.prompts(STATE, d.questions(body))
        head = d.lm_rows(list(range(2048)))
        x = np.stack([fake_row(p.ids[:i + 1]) for i in p.rows[1:]]).astype(np.float64)
        yes, no = (np.max([x @ head[model.tokenizer.encode(f)[0]] for f in forms], axis=0)
                   for forms in (("yes", "Yes", "YES"), ("no", "No", "NO")))
        want = 1 / (1 + np.exp(no - yes))
        a = r.json()["answers"]["m"]
        assert a["probabilities"] == pytest.approx(dict(zip(options, want.tolist(), strict=True)))
        assert a["choices"] == [k for k, v in zip(options, want, strict=True) if v >= 0.5]


class SpacedApart(FakeTokenizer):
    """A number after a space in two tokens: a box edge's 1000 numbers within the fake vocabulary."""

    def encode(self, text: str) -> list[int]:
        if re.fullmatch(r" \d+", text):
            return [self.id(" "), self.id(text[1:])]
        return super().encode(text)


@pytest.mark.parametrize(("question", "tokenizer"), [
    (NUMBER | {"step": 1}, FakeTokenizer),  # (a value: its number and the number after a space)
    (CHOICE | {"multiple": True}, FakeTokenizer),
    (BOXES | {"max": 2}, SpacedApart),
])
def test_typed_scores(question: dict, tokenizer: type[FakeTokenizer]) -> None:
    """A typed question's outputs from its rows, with the identity as LM head (a row's values are the tokens' logits):
    per box its presence's yes and no, then each edge's 1000 numbers, from its 5 rows."""
    tok = tokenizer()
    d = Decisions(type="lfm3-d1", template="", lm_rows=lambda ids: np.eye(2048)[ids]).with_labels(tok)
    (q,) = d.questions({"state": STATE, "questions": {"q": question}})
    n_rows = 10 if q.kind == "boxes" else 2 if q.multiple else 1
    ids = [tok.encode(str(v))[0] for v in range(1000 if q.kind == "boxes" else 11)]
    yes, no = ([tok.encode(f)[0] for f in forms] for forms in (("yes", "Yes", "YES"), ("no", "No", "NO")))
    spaced = [tok.encode(f" {v}")[0] for v in range(11)] if q.grid else []
    x = np.random.default_rng(2).standard_normal((n_rows, 2048))
    if q.grid:
        want = np.maximum(x[0, ids], x[0, spaced])
    elif q.multiple:
        want = np.stack([x[:, yes].max(1), x[:, no].max(1)], axis=1).reshape(-1)
    else:
        want = np.concatenate([[x[5 * b, yes].max(), x[5 * b, no].max(), *x[5 * b + 1:5 * b + 5][:, ids].reshape(-1)]
                               for b in range(2)])
    assert np.array_equal(d.scores(q, x), want) and len(want) == d.n_outputs(q)
    if q.kind == "boxes":  # (one picture, sound beside it too)
        d.check_boxes([q], [Media(b"x", "image"), Media(b"y", "audio")])


@pytest.mark.parametrize("kinds", [(), ("image", "image"), ("image", "video"), ("video",), ("audio",)])
def test_box_media(kinds: tuple[str, ...]) -> None:
    d = Decisions(type="lfm3-d1", template="").with_labels(FakeTokenizer())
    qs = d.questions({"state": STATE, "questions": {"q": {"type": "box", "instructions": "x"}}})
    with pytest.raises(BadRequest, match="exactly one picture"):
        d.check_boxes(qs, [Media(b"x", k) for k in kinds])


def answer_of(question: dict, scores: np.ndarray, *, params: Params | None = None,
              calibration: dict[str, list] | None = None) -> dict:
    """lfm3-d1's answer to a question from its outputs, with calibration tables of (raw, calibrated) knots."""
    d = Decisions(type="lfm3-d1", template="", calibration={k: np.array(v) for k, v in (calibration or {}).items()})
    (q,) = d.with_labels(FakeTokenizer()).questions({"state": STATE, "questions": {"q": question}})
    return d.answer(q, [scores], params=params or Params())


@pytest.mark.parametrize(("table", "number", "interval"), [
    (None, 5.0, [2.0, 9.0]),  # (the first values the cumulative 0.1, 0.5, 0.9 are reached at)
    # (the levels the table maps to 0.1, 0.5, 0.9: 0.25, 0.6875, 0.9375)
    ([[0.0, 0.0], [0.5, 0.2], [1.0, 1.0]], 7.0, [3.0, 9.0]),
])
def test_number_answer(table: list | None, number: float, interval: list[float]) -> None:
    p = np.array([0, 0.05, 0.1, 0.3, 0, 0.2, 0, 0.2, 0, 0.15, 0])  # (cumulative: .05 .15 .45 .65 .85 1)
    a = answer_of(NUMBER | {"step": 1, "unit": "days"}, np.log(p + 1e-30),
                  calibration=None if table is None else {"estimate": table})
    assert a == {"type": "number", "number": number, "interval": interval, "unit": "days"}


@pytest.mark.parametrize(("readout", "score"), [("median", 2.0), ("mean", 1.6), ("argmax", 3.0)])
def test_score_readout(readout: str, score: float) -> None:
    p = [0.35, 0.1, 0.15, 0.4]
    a = answer_of({"type": "score", "instructions": "x", "criteria": ["a", "b", "c", "d"]}, np.log(p),
                  params=Params(score_readout=readout))
    assert a["score"] == pytest.approx(score) and a["confidence"] == pytest.approx(0.4)
    assert list(a["probabilities"].values()) == pytest.approx(p)


@pytest.mark.parametrize(("p", "below", "choice"), [
    ((0.5, 0.2, 0.3), 0.0, "a"),
    ((0.5, 0.2, 0.3), 0.7, "a"),  # (a has 5 / 7 of the others' mass)
    ((0.5, 0.2, 0.3), 0.72, "idk"),
    ((0.3, 0.1, 0.6), 0.7, "idk"),  # (the most likely option stays, the best other at 3 / 4 too)
    ((0.5, 0.2, 0.3), 1.0, "idk"),
])
@pytest.mark.parametrize("unknown", [{"idk": "I don\u2019t know."}, {"idk": " I DO NOT KNOW! "}])
def test_abstain(p: tuple, below: float, choice: str, unknown: dict) -> None:
    """A choice with an "I don't know" option: that one where the best other has less than ``abstain_below`` of the
    others' mass; the confidence is the chosen option's probability."""
    a = answer_of(CHOICE | {"criteria": {"a": None, "b": None, **unknown}}, np.log(p),
                  params=Params(abstain_below=below))
    assert a["choice"] == choice and a["confidence"] == pytest.approx(p[("a", "b", "idk").index(choice)])


def test_multiple_answer() -> None:
    """Each option its own yes or no, through the calibration table (linear between its knots): the choices from 0.5."""
    p = np.array([0.4, 0.2, 0.7])
    z = np.log(np.stack([p, 1 - p], axis=1)).reshape(-1)
    a = answer_of(CHOICE | {"multiple": True, "criteria": {"x": None, "y": None, "z": None}}, z,
                  calibration={"multiple": [[0.0, 0.0], [0.4, 0.6], [1.0, 1.0]]})
    want = pytest.approx({"x": 0.6, "y": 0.3, "z": 0.8})
    assert a == {"type": "choice", "choices": ["x", "z"], "probabilities": want}


def block(present: float, *edges: int | dict[int, float]) -> np.ndarray:
    """A box's outputs: presence yes and no, then each edge's (top, bottom, left, right) 1000 values: all the mass on
    one thousandth, or ``{thousandth: mass}``."""
    z = np.full((4, 1000), -1000.0)
    for k, e in enumerate(edges):
        for i, m in (e if isinstance(e, dict) else {e: 1.0}).items():
            z[k, i] = math.log(m)
    return np.concatenate([[math.log(present), math.log(1 - present)], z.reshape(-1)])


def rect(top: float, bottom: float, left: float, right: float) -> object:
    return pytest.approx({"top": top, "bottom": bottom, "left": left, "right": right}, abs=1e-12)


@pytest.mark.parametrize(("edges", "box", "share"), [
    ((100, 400, 200, 900), (0.1, 0.4, 0.2, 0.9), 1.0),
    ((600, 200, 999, 999), (0.3995, 0.4005, 0.9985, 0.9995), 1.0),  # (crossed: one step about the middle)
    ((0, 0, 500, 100), (0.0, 0.001, 0.2995, 0.3005), 1.0),  # (within the picture)
    # (a drawn box overlaps where its top is 0.1: u <= 0.7 of the base 2 points, 358 of k / 512 and the last, 1 / 1024)
    (({100: 0.7, 800: 0.3}, 900, 0, 500), (0.1, 0.9, 0.0, 0.5), 359 / 512),
])
def test_box_answer(edges: tuple, box: tuple, share: float) -> None:
    a = answer_of({"type": "box", "instructions": "x"}, block(0.8, *edges))
    assert a == {"type": "box", "box": rect(*box), "found": pytest.approx(0.8), "confidence": share}


def test_box_calibration() -> None:
    """A box not present is null with confidence 0; ``found:box`` and ``box`` calibrate the presence and the share."""
    question, z = {"type": "box", "instructions": "x"}, block(0.3, 100, 400, 200, 900)
    assert answer_of(question, z) == {"type": "box", "box": None, "found": pytest.approx(0.3), "confidence": 0.0}
    a = answer_of(question, z, calibration={"found:box": [[0.0, 0.0], [0.3, 0.55], [1.0, 1.0]],
                                            "box": [[0.0, 0.2], [1.0, 0.6]], "found:boxes": [[0.0, 0.0], [1.0, 0.0]]})
    assert a["found"] == pytest.approx(0.55) and a["confidence"] == pytest.approx(0.6) and a["box"] is not None


@pytest.mark.parametrize(("present", "presence", "found", "at_least"), [
    ((0.9, 0.6, 0.8, 0.4), [0.9, 0.6, 0.6, 0.4], [0, 1, 2], False),  # (box k is never more likely than k - 1)
    ((0.9, 0.3, 0.95), [0.9, 0.3, 0.3], [0], False),
    ((0.9, 0.8, 0.7), [0.9, 0.8, 0.7], [0, 1, 2], True),
    ((0.2, 0.1), [0.2, 0.1], [], False),
])
def test_boxes_presence(present: tuple, *, presence: list, found: list, at_least: bool) -> None:
    z = np.concatenate([block(p, 100, 200, 100 * k, 100 * k + 50) for k, p in enumerate(present)])
    a = answer_of(BOXES | {"max": len(present)}, z)
    assert a["presence"] == pytest.approx(presence) and a["count"] == len(found) and a["at_least"] is at_least
    assert [b["box"] for b in a["boxes"]] == [rect(0.1, 0.2, 0.1 * k, 0.1 * k + 0.05) for k in found]
    assert [b["found"] for b in a["boxes"]] == pytest.approx([presence[k] for k in found])


def test_boxes_reading_order() -> None:
    """By left edge, then top, each box with its presence and confidence (``found:boxes``, ``boxes``)."""
    corners = [(500, 600), (700, 100), (200, 100)]  # (top, left)
    z = np.concatenate([block(p, t, t + 100, left, left + 100)
                        for p, (t, left) in zip((0.9, 0.8, 0.7), corners, strict=True)])
    a = answer_of(BOXES | {"max": 3}, z, calibration={"boxes": [[0.0, 0.0], [1.0, 0.5]]})
    assert [b["box"] for b in a["boxes"]] == [rect(t / 1000, t / 1000 + 0.1, left / 1000, left / 1000 + 0.1)
                                              for t, left in (corners[2], corners[1], corners[0])]
    assert [b["found"] for b in a["boxes"]] == pytest.approx([0.7, 0.8, 0.9])
    assert [b["confidence"] for b in a["boxes"]] == [0.5] * 3 and a["presence"] == pytest.approx([0.9, 0.8, 0.7])
