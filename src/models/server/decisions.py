"""llama-server's ``/v1/systemone`` (TypeSafe's System One API; llama.cpp 269807115's ``server-decision.cpp``): a
decision model answers questions about a state, each in one forward pass, no token generated. A GGUF file is one when
its metadata has ``{arch}.decision.type``; its ``tokenizer.chat_template.systemone`` renders a question's prompt,
``{arch}.decision.temperature.<question type>[.<options bucket>]`` and ``{arch}.decision.score_bias.<levels>.<level>``
calibrate the answers.

A request: ``state`` (text, JSON, or chat messages), ``questions`` {id: {type choice / score / noul, instructions,
criteria}}; the answers: a choice's ``choice``, ``probabilities`` and ``confidence``, a score's expected level
``score``, ``legend``, ``probabilities``, ``confidence``, a noul's probability of true ``noul``; ``usage`` counts every
prompt's tokens. A question's prompt shows its options, in two orders for lev's choices (``n_variants``: the two
softmaxes averaged); its scores (``Decisions.scores``) come from the prompt's output rows (``NpuModel.outputs``,
output-normed) on the host:

- openjev, lev, nimble, pplx-decider, vllm-d3: the logits of the options' label tokens at the last token (the label
  tokens' rows of the LM head, dequantized once: ``Decisions.head``): openjev's letters A .. Z a .. z, the others' codes
  A .. Z, AA .. ZZ that are one token (at most 255); lev reads a noul from a rating scale (9 labels: the expected
  rating / 8), nimble's prompt lists every question of the request, vllm-d3's model is non-causal (each prompt whole,
  from position 0);
- kev: ``cls.output`` (and its bias) of the rows at each option's end token (``<|box_end|>``) and at the last token;
  an option's score is the dot product of the last token's first half with its second half over sqrt(half);
- vllm-decision2 (a qwen3 trunk): a joint head (``decision.*`` tensors, fp32: ``JointHead``) over the rows at the end of
  each option's span and of the question's; the prompt is pieces the template separates (``CLEF_SEP``), tokenized one
  by one as the model was trained, a piece that starts with ``CLEF_QUESTION`` / ``CLEF_OPTION`` a span;
- lfm3-d1 (LiquidAI's d1 on an LFM3 trunk, non-causal on its full-attention layers): per option a group of single
  tokens (its code, the code after a space; yes / Yes / YES, no / ...; a level's digit: ``d1_labels``), its score the
  group's largest logit at the question's last token; a choice's confidence is its probability, a score the median
  level; the texts of the control tokens are broken in the input (``d1_break``). Questions about a state share one
  sequence, as the model's runner and llama-server read them (its ``set`` attention, up to ``D1_SET_SIZE`` a sequence; the
  request's ``set_size``, 1: each question alone): the state, then each question after "QUESTION:\n"
  (``Decisions.prompts``); on the full-attention layers the state's tokens see every token, a question's tokens see the
  state and the question itself (``Prompt.sets``, ``NpuModel.outputs``' ``sets``).

lfm3-d1's typed questions (``Question.typed``) are read at slots of their own that the prompt writes after the
question (``Decisions.typed_text``), each slot's row the token of its colon (``_d1_rows``): a choice with ``multiple``
a yes or no per option; a ``number`` one distribution over the values of its ``range`` (``step`` apart, at most
``D1_MAX_VALUES``: a token each where they have one, else codes), answered with its 10th, 50th and 90th percentiles; a
``box`` its presence and its four edges in thousandths of the picture, ``boxes`` that for up to ``max`` of them. Their
probabilities go through the file's calibration tables (``_calibrated``) in place of the temperatures. A request's
``score_readout`` and ``abstain_below``: ``Params``.

Images (``files``, ``images``: data URLs; a chat state's ``image_url`` parts; at most ``MAX_IMAGES`` media, lfm3-d1's
``MAX_IMAGES_D1``) for lfm3-d1 and vllm-d3 (``IMAGE_TYPES``) on a server with the model's vision encoder: each runs the
encoder once (``Model.image_tokens``: its tokens between the encoder's markup), the template gets a ``MEDIA_MARKER``
per image (at the head of the user turn in both: the state's first tokens) and the prompts are sequences of ids and
embedding rows (``sequence.splice``, as llama.cpp's mtmd); a file's ``decision.temperature.image`` is the temperature
of a request with images. Both also take videos (their frames as each runner reads them: ``Lfm.media_tokens``,
``Qwen.media_tokens``; vllm-d3's after its images, also in ``videos``) and lfm3-d1-omni audio clips (also in ``audio``)
and spoken questions (a question's instructions an ``input_audio`` part: its clip where its text would be, after the
state's media: ``spoken``); a file's kind is its data URL's or part's type, else its content's (``Media``). Other types
(laya, clef, lfm2-d1, lfm2-d1-omni: other architectures or heads) and media that a type does not read (``MEDIA_KINDS``)
are refused (501). A causal model's questions share the prompt's prefix through the prompt cache (``Engine.readouts``:
the state once)."""

import base64
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, Self

import numpy as np

from artlite.gguf_model import GGUFFile
from artlite.hf_model import open_weights

from ..model import MEDIA_MARKER
from ..sequence import Sequence, data_bytes, splice
from ..templating import render_template

TYPES = ("openjev", "lev", "nimble", "pplx-decider", "vllm-d3", "kev", "vllm-decision2", "lfm3-d1",
         "lfm3-d1-omni")  # (Artlite's)
D1 = ("lfm3-d1", "lfm3-d1-omni")  # (d1 on an LFM3 trunk; -omni: with LFM3-Omni's speech encoder, audio and spoken questions)
LABEL_TYPES = ("openjev", "lev", "nimble", "pplx-decider", "vllm-d3")  # (their scores: label logits)
NULL_STATE = ("vllm-d3", *D1)  # (a null state: the question alone)
IMAGE_TYPES = ("vllm-d3", *D1)  # (images in the state; llama-server's openjev and pplx-decider too: no files here)
MEDIA_KINDS = {"vllm-d3": ("image", "video"), **dict.fromkeys(D1, ("image", "audio", "video"))}  # (what a type reads)
# (the questions' prompts share a prefix the model continues)
SHARED = ("openjev", "lev", "kev", "nimble", "pplx-decider", "vllm-decision2")
CLEF_MARKER, CLEF_SEP = "<<clef:", "<<clef:sep>>"  # (a joint prompt's pieces: ``Decisions.joint_prompt``)
CLEF_QUESTION, CLEF_OPTION = "<<clef:question>>", "<<clef:option>>"
LEV_RATINGS = 9  # lev's noul rating scale: 0 = certainly no .. 8 = certainly yes
MAX_IMAGES = 8
MAX_IMAGES_D1 = 16
D1_SET_SIZE = 16  # lfm3-d1: the questions a sequence holds after their state (d1-2B's ``d1_set_size``, its runner's default)
D1_HEADER = "QUESTION:\n"  # lfm3-d1: what opens each question after the first in a sequence (the runner's ``question_header``)
D1_POOL = ([chr(c) for c in range(65, 91)] + [f"{i:02d}" for i in range(100)] + [chr(c) for c in range(97, 123)]
           + [f"#{i}" for i in range(200)] + [a + b for a in map(chr, range(65, 91)) for b in map(chr, range(65, 91))])
D1_ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n"  # lfm3-d1: what its template writes before the answer
D1_MAX_ROWS = 256  # lfm3-d1: the rows a sequence's questions are read at (llama-server's limit: the same sequences)
D1_MAX_VALUES = 128  # lfm3-d1: the values of a number question's grid
D1_MAX_BOXES = 16  # lfm3-d1: the boxes a "boxes" question reads
D1_EDGES = ("top", "bottom", "left", "right")
D1_EDGE_GRID = (0.0, 0.999, 1000)  # lfm3-d1: a box edge's values, thousandths of the picture
D1_UNKNOWN = ("i don't know", "i do not know", "i don't know the answer", "i do not know the answer")
SENTINEL = "\x00d1\x00"  # (a text no request has: where the template writes a question's instructions)
ZWSP = "\u200b"
KINDS = ("choice", "score", "noul")
KINDS_D1 = (*KINDS, "number", "box", "boxes")


class BadRequest(ValueError):
    """A request llama-server answers with 400 (its ``std::invalid_argument``)."""


def decision_type(meta: dict[str, Any], arch: str) -> str | None:
    """A file's ``{arch}.decision.type``, or None: not a decision model."""
    t = meta.get(f"{arch}.decision.type")
    return None if t is None else str(t)


def escape_special(text: str) -> str:
    """``<|name|>`` written with U+00A6 for "|" (``server_decision_escape_special_tokens``: a text's special-token
    lookalikes are not parsed as them)."""
    out, done, i = [], 0, text.find("<|")
    while i >= 0:
        j = i + 2
        while j < len(text) and (text[j].isascii() and (text[j].isalnum() or text[j] == "_")):
            j += 1
        if j > i + 2 and text.startswith("|>", j):
            out += [text[done:i], "<¦", text[i + 2:j], "¦>"]
            done = j + 2
        i = text.find("<|", max(i + 1, done))
    return text if not done else "".join(out) + text[done:]


def d1_break(v: Any, spellings: re.Pattern | None) -> Any:
    """lfm3-d1: every string of a JSON value, keys too, with a zero-width space after the first character of each
    control token's text in it (``server_decision_context::d1_break``, the runner's ``plain``: it reads the same and is
    no longer the token), again where a break made a new one; ``spellings``: the texts, longest first."""
    if spellings is None:
        return v
    if isinstance(v, str):
        n = 1
        while n:
            v, n = spellings.subn(lambda m: m[0][0] + ZWSP + m[0][1:], v)
        return v
    if isinstance(v, list):
        return [d1_break(x, spellings) for x in v]
    if isinstance(v, dict):
        return {d1_break(k, spellings): d1_break(x, spellings) for k, x in v.items()}
    return v


def _sort_keys(v: Any) -> Any:
    """Every object's keys sorted (lev was trained so; the legends' canonical text)."""
    if isinstance(v, list):
        return [_sort_keys(x) for x in v]
    if isinstance(v, dict):
        return {k: _sort_keys(v[k]) for k in sorted(v)}
    return v


def _kev_render(v: Any, indent: int = 0) -> str:
    """kev's text of a JSON value (kev/api.py's ``render``): an object's keys as labels, a list as "- " items."""
    pad = "  " * indent
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, list):
        return "\n".join(pad + "- " + _kev_render(x, indent + 1).lstrip(" \t\n\r") for x in v)
    if isinstance(v, dict):
        out = []
        for k, x in v.items():
            nested = isinstance(x, dict | list)
            out.append(pad + k + (":\n" if nested else ": ") + _kev_render(x, indent + 1 if nested else 0))
        return "\n".join(out)
    return json.dumps(v)  # (a number as nlohmann's dump writes it)


def _kev_text(v: Any) -> str:
    return escape_special(_kev_render(v))


def _replace_text(v: Any, old: str, new: str, *, keys: bool = False) -> Any:
    """Every string value (``keys``: and key) with ``old`` replaced (``decision_replace_text``: the values)."""
    if isinstance(v, str):
        return v.replace(old, new)
    if isinstance(v, list):
        return [_replace_text(x, old, new, keys=keys) for x in v]
    if isinstance(v, dict):
        return {k.replace(old, new) if keys else k: _replace_text(x, old, new, keys=keys) for k, x in v.items()}
    return v


def clip_bytes(data: object) -> bytes:
    """An audio clip's bytes from an ``input_audio`` part's data: base64, as a data URL or alone (else BadRequest)."""
    if not isinstance(data, str) or data.startswith(("http", "file://")):
        raise BadRequest("audio must be base64 data")
    try:
        return data_bytes(data) if data.startswith("data:") else base64.b64decode(data, validate=True)
    except ValueError as e:
        raise BadRequest(f"audio: {e}") from None


def spoken(instructions: Any) -> bool:
    """A spoken question's instructions (lfm3-d1-omni, llama-server's): an ``input_audio`` part."""
    return isinstance(instructions, dict) and instructions.get("type") == "input_audio"


class Media(bytes):
    """A request's media file: its bytes and ``kind`` ("image", "audio", "video": its data URL's or part's type, else
    its content's: ``media_kind``)."""

    kind: str

    def __new__(cls, data: bytes, kind: str | None = None) -> Self:
        m = super().__new__(cls, data)
        m.kind = kind or media_kind(data)
        return m


def url_kind(url: str) -> str | None:
    """The media kind a data URL's type names (``data:image/...``, ``data:audio/...``, ``data:video/...``), or None."""
    t = url[5:url.find("/")] if url.startswith("data:") and "/" in url[:30] else ""
    return t if t in ("image", "audio", "video") else None


def media_kind(data: bytes) -> str:
    """A media file's kind by its content, as llama.cpp's mtmd helper tells them: "audio" (WAV, MP3, FLAC, Ogg), "image"
    (what Pillow opens), else "video"."""
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE" or data[:3] == b"ID3" or data[:4] in (b"fLaC", b"OggS") or \
            len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0:
        return "audio"
    import io

    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)):
            return "image"
    except (OSError, ValueError):
        return "video"


def _d1_key(q: "Question") -> tuple:
    return q.kind, tuple(k for k, _ in q.options)


def _real(v: Any) -> float | None:
    """A JSON number (None: another value, or one no double holds)."""
    try:
        return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None
    except OverflowError:
        return None


def _py_text(v: Any) -> str:
    """A JSON value as Python's ``str()`` writes it (how d1's prompt.py writes a question's values)."""
    return v if isinstance(v, str) else str(v)


def _values(grid: tuple[float, float, int]) -> np.ndarray:
    """The equally spaced values of a grid (low, high, count)."""
    low, high, n = grid
    return np.append(low + np.arange(n - 1) * ((high - low) / (n - 1)), high)


def _softmax(z: np.ndarray) -> np.ndarray:
    p = np.exp(z - z.max())
    return p / p.sum()


def _halton(n: int, base: int) -> np.ndarray:
    """The first n points of the van der Corput sequence of a base (the Halton sequence's in one dimension)."""
    out, scale, i = np.zeros(n), 1.0, np.arange(1, n + 1)
    while i.any():
        scale /= base
        out += (i % base) * scale
        i //= base
    return out


BOX_DRAWS = np.stack([_halton(512, b) for b in (2, 3, 5, 7)])


def _rectangle(edges: np.ndarray, step: float) -> np.ndarray:
    """Boxes (4, n) (top, bottom, left, right) of edges read apart: crossed ones become one step about their middle."""
    out = edges.copy()
    for a, b in ((0, 1), (2, 3)):
        crossed = edges[a] >= edges[b]
        middle = np.clip((edges[a] + edges[b]) / 2, step / 2, 1 - step / 2)
        out[a], out[b] = np.where(crossed, middle - step / 2, edges[a]), np.where(crossed, middle + step / 2, edges[b])
    return out


def _box(p: np.ndarray) -> tuple[np.ndarray, float]:
    """lfm3-d1: a box (4,) (top, bottom, left, right; fractions of the picture) from its edges' distributions (4,
    values), each edge's median, and the share of ``BOX_DRAWS`` boxes drawn from them that overlap it (an intersection of
    half the union at least): d1's box.py."""
    values, step = _values(D1_EDGE_GRID), D1_EDGE_GRID[1] / (D1_EDGE_GRID[2] - 1)
    cdf = np.cumsum(p, axis=1)
    at = lambda k, u: values[np.minimum(np.searchsorted(cdf[k], u), len(values) - 1)]
    box = _rectangle(np.array([at(k, 0.5) for k in range(4)])[:, None], step)
    t, b, l, r = _rectangle(np.stack([at(k, BOX_DRAWS[k]) for k in range(4)]), step)
    T, B, L, R = box[:, 0]
    both = np.maximum(0, np.minimum(b, B) - np.maximum(t, T)) * np.maximum(0, np.minimum(r, R) - np.maximum(l, L))
    return box[:, 0], float(np.mean(both / ((b - t) * (r - l) + (B - T) * (R - L) - both) >= 0.5))


def _unknown_option(q: "Question") -> int | None:
    """lfm3-d1: the index of a choice's "I don't know" option (its description, or its key without one)."""
    for i, (k, d) in enumerate(q.options):
        if _py_text(d or k).strip().lower().replace("\u2019", "'").rstrip(".!") in D1_UNKNOWN:
            return i
    return None


def _payload(v: Any) -> bool:
    """Text, an object or an array (``decision_is_payload``: what vllm-decision2 takes)."""
    return isinstance(v, str | dict | list)


@dataclass(frozen=True)
class JointHead:
    """vllm-decision2's head (llama.cpp's ``llama_model_vllm_decision2::graph::build_head``, fp32 tensors): the option
    rows o and the question's row q, each LayerNorm'd (``eps``); an option's score is (K o) . (Q q) / sqrt(h) + s .
    gelu(Mo o + bo + Mq q), h the head's width."""

    t: dict[str, np.ndarray]
    eps: float

    @classmethod
    def of(cls, g: GGUFFile, eps: float) -> "JointHead":
        names = ("option_norm.weight", "option_norm.bias", "query_norm.weight", "query_norm.bias", "key.weight",
                 "query.weight", "option_mlp.weight", "option_mlp.bias", "query_mlp.weight", "scorer_out.weight")
        t = {n: np.asarray(g.tensor("decision." + n).dequantize(), np.float64).reshape(g.tensor("decision." + n).rows, -1)
             for n in names}
        return cls({n: v[0] if v.shape[0] == 1 else v for n, v in t.items()}, eps)

    def _norm(self, x: np.ndarray, which: str) -> np.ndarray:
        x = x - x.mean(-1, keepdims=True)
        x = x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps)
        return x * self.t[f"{which}_norm.weight"] + self.t[f"{which}_norm.bias"]

    def scores(self, options: np.ndarray, query: np.ndarray) -> np.ndarray:
        t = self.t
        o, q = self._norm(options, "option"), self._norm(query, "query")
        k, qq = o @ t["key.weight"].T, t["query.weight"] @ q
        bilinear = k @ qq / math.sqrt(k.shape[1])
        m = o @ t["option_mlp.weight"].T + t["option_mlp.bias"] + t["query_mlp.weight"] @ q
        gelu = 0.5 * m * (1 + np.vectorize(math.erf)(m / math.sqrt(2)))
        return bilinear + gelu @ t["scorer_out.weight"]


@dataclass(frozen=True)
class Question:
    id: str
    kind: str  # choice, score, noul
    instructions: Any
    options: list[tuple[str, Any]]  # (key, description: None if not given), in the order of the model's outputs
    # lfm3-d1's typed questions:
    multiple: bool = False  # choice: each option its own yes or no
    grid: tuple[float, float, int] | None = None  # number: the range (low, high) and its equally spaced values
    unit: str | None = None  # number
    boxes: int = 1  # box, boxes: the most boxes read

    @property
    def typed(self) -> bool:
        """Read at slots of its own (``Decisions.typed_text``) and answered through a calibration table."""
        return self.multiple or self.kind in ("number", "box", "boxes")


YES_NO = Question("", "noul", "", [("true", None), ("false", None)])  # (lfm3-d1's: a slot's yes or no)


@dataclass(frozen=True)
class Params:
    """lfm3-d1's request options (llama-server's ``server_decision_params``)."""

    set_size: int = 0  # the questions a sequence holds after their state (1: each alone; 0: ``D1_SET_SIZE``, or fewer)
    score_readout: str = "median"  # a score's answer: the "median", "mean" (expected) or "argmax" level
    abstain_below: float = 0.0  # a choice is its "I don't know" option where the best other has less of their mass


PARAMS = Params()  # (a request that names none)


@dataclass
class Prompt:
    """One variant of a question: its tokens (with images: a sequence of ids and embedding rows) and the rows its
    scores read (indices into them). lfm3-d1: a sequence of the questions ``questions`` after their state (their rows
    one question after another, ``reads`` each), ``sets`` its non-causal attention's bounds (the state's end, then each
    question's: ``NpuModel.outputs``)."""

    question: int
    variant: int
    ids: list[int] | Sequence
    rows: np.ndarray
    questions: list[int] = field(default_factory=list)  # (lfm3-d1; else [question])
    reads: list[int] = field(default_factory=list)  # (the rows of each)
    sets: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not self.questions:
            self.questions, self.reads = [self.question], [len(self.rows)]

    def split(self, rows: np.ndarray) -> list[tuple[int, np.ndarray]]:
        """The output rows of ``rows`` by question: (index, its rows)."""
        return list(zip(self.questions, np.split(rows, np.cumsum(self.reads)[:-1]), strict=True))


@dataclass
class Decisions:
    """A decision model's prompts and answers (``of``: from its file and tokenizer)."""

    type: str
    template: str
    temperatures: dict[str, float] = field(default_factory=dict)  # "<kind>" or "<kind>.<options bucket>"
    score_bias: dict[int, np.ndarray] = field(default_factory=dict)  # added to a score's logits, by its levels
    calibration: dict[str, np.ndarray] = field(default_factory=dict)  # lfm3-d1: typed answers' (raw, calibrated) knots
    tokenizer: Any = None  # the model's (``with_labels``)
    labels: list[int] = field(default_factory=list)  # (label types) the label tokens
    label_texts: list[str] = field(default_factory=list)  # (codes given to the template as an option's label)
    head: np.ndarray | None = None  # label types: the labels' LM rows (labels, hidden); kev: cls.output (out, hidden)
    bias: np.ndarray | None = None  # kev: cls.output's bias
    joint: JointHead | None = None  # vllm-decision2
    marker: int = -1  # kev: the token that ends an option
    n_options_max: int = 0
    noul_true_first: bool = False
    noul_criteria_order: bool = False  # (a noul's options in its criteria's order when they name both)
    strict_payload: bool = False  # (states, instructions and descriptions: text, objects or arrays)
    canonical_legend: bool = False
    spellings: re.Pattern | None = None  # lfm3-d1: the control tokens' texts the input's are broken at (``d1_break``)
    lm_rows: Callable[[list[int]], np.ndarray] | None = None  # lfm3-d1: LM rows of tokens (fp64, (n, hidden))
    _rows: dict[int, np.ndarray] = field(default_factory=dict)  # (lfm3-d1: the LM rows read so far)
    _d1: dict[tuple, tuple[list[str], list[list[int]]]] = field(default_factory=dict)  # (lfm3-d1: ``d1_labels``)

    @classmethod
    def of(cls, path: str, tokenizer: Any) -> "Decisions | None":
        """The decision context of a model file (None: not a decision model); ``tokenizer``: the model's
        (``BpeTokenizer``). Raises ValueError for a type Artlite does not answer."""
        g = open_weights(path)
        meta, arch = g.meta, g.arch
        t = decision_type(meta, arch)
        if t is None:
            return None
        if t not in TYPES:
            raise ValueError(f"decision model type {t!r} is not supported by artlite-server (it answers "
                             f"{', '.join(TYPES)})")
        template = meta.get("tokenizer.chat_template.systemone")
        if template is None:
            raise ValueError("decision model has no \"systemone\" template")
        pre = f"{arch}.decision."
        d = cls(type=t, template=str(template))
        for k, v in meta.items():
            if k.startswith(pre + "temperature."):
                if float(v) <= 0:
                    raise ValueError(f"invalid decision temperature: {k} = {v}")
                d.temperatures[k[len(pre + "temperature."):]] = float(v)
            elif k.startswith(pre + "score_bias."):
                parts = k[len(pre + "score_bias."):].split(".")
                n, level = (int(x) if x.isdigit() else -1 for x in parts) if len(parts) == 2 else (0, 0)
                if not (2 <= n <= 255 and 0 <= level < n):
                    raise ValueError(f"invalid decision score bias: {k}")
                d.score_bias.setdefault(n, np.zeros(n))[level] = float(v)
            elif k.startswith(pre + "calibration."):
                d.calibration[k[len(pre + "calibration."):]] = np.asarray(v, np.float64).reshape(-1, 2)
        d.with_labels(tokenizer)
        lm = "output.weight" if "output.weight" in g else "token_embd.weight"
        if t in LABEL_TYPES:
            d.head = np.asarray(g.rows(lm, d.labels), np.float64)
        elif t in D1:
            types = np.asarray(meta["tokenizer.ggml.token_type"])
            texts = g.strings("tokenizer.ggml.tokens")
            ctrl = sorted((texts[i] for i in np.flatnonzero(types == 3) if len(texts[i].encode()) >= 2), key=len,
                          reverse=True)  # (stable: llama.cpp's order among equal lengths)
            d.spellings = re.compile("|".join(map(re.escape, ctrl))) if ctrl else None
            d.lm_rows = lambda ids: np.asarray(g.rows(lm, ids), np.float64)
        elif t == "vllm-decision2":
            d.joint = JointHead.of(g, float(meta.get(f"{arch}.attention.layer_norm_epsilon", 1e-5)))
        else:
            w = g.tensor("cls.output.weight")
            d.head = np.asarray(g.rows("cls.output.weight", np.arange(w.rows)), np.float64)
            d.bias = np.asarray(g.rows("cls.output.bias", [0]), np.float64).reshape(-1) \
                if "cls.output.bias" in g else np.zeros(w.rows)
        return d

    def with_labels(self, tokenizer: Any) -> "Decisions":
        """The type's label tokens (or kev's marker) and option limits from the model's tokenizer."""
        self.tokenizer, encode = tokenizer, tokenizer.encode
        if self.type == "openjev":  # (one letter per option, each one token)
            for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz":
                ids = encode(c)
                if len(ids) != 1:
                    raise ValueError(f"decision label {c!r} is not a single token")
                self.labels.append(ids[0])
            self.n_options_max, self.noul_true_first = len(self.labels), True
        elif self.type in LABEL_TYPES:  # (codes A .. Z, AA .. ZZ: those of one token)
            A = [chr(i) for i in range(ord("A"), ord("Z") + 1)]
            for code in A + [a + b for a in A for b in A]:
                ids = encode(code)
                if len(ids) == 1 and len(self.labels) < 255:
                    self.labels.append(ids[0])
                    self.label_texts.append(code)
            self.n_options_max, self.canonical_legend = len(self.labels), self.type == "vllm-d3"
        elif self.type == "vllm-decision2":
            self.n_options_max, self.noul_criteria_order, self.strict_payload, self.canonical_legend = 255, True, True, True
        elif self.type in D1:  # (labels per question: ``d1_labels``)
            self.n_options_max, self.noul_true_first = 255, True
        else:  # kev
            ids = encode("<|box_end|>")
            if len(ids) != 1:
                raise ValueError("decision model has no <|box_end|> token")
            self.marker, self.n_options_max = ids[0], 255
        return self

    @property
    def shares_prompt(self) -> bool:
        """The questions of a request start with the same tokens, which the model continues from (the state once)."""
        return self.type in SHARED

    # ------------------------------------------------------------------
    # The request
    # ------------------------------------------------------------------

    def questions(self, body: dict[str, Any]) -> list[Question]:
        """A request's questions (BadRequest: a bad one)."""
        if "state" not in body or body["state"] is None and self.type not in NULL_STATE:
            raise BadRequest("\"state\" must be provided")
        if self.strict_payload and not _payload(body["state"]):
            raise BadRequest("\"state\" must be text, an object or an array")
        qs = body.get("questions")
        if not isinstance(qs, dict) or not qs:
            raise BadRequest("\"questions\" must be a non-empty object")
        out = []
        for qid, q in qs.items():
            def err(msg: str, qid: str = qid) -> BadRequest:
                return BadRequest(f"questions.{qid}: {msg}")

            if not isinstance(q, dict):
                raise err("must be an object")
            instructions = q.get("instructions")  # (vllm-d3's prompt has a default question)
            if instructions is None and self.type != "vllm-d3":
                raise err("\"instructions\" must be provided")
            if self.strict_payload and (not _payload(instructions) or instructions == ""):
                raise err("\"instructions\" must be non-empty text, an object or an array")
            if spoken(instructions) and self.type != "lfm3-d1-omni":
                raise err("spoken instructions need a model with audio input")
            if spoken(instructions) and not (isinstance(clip := instructions.get("input_audio"), dict)
                                             and isinstance(clip.get("data"), str)):
                raise err("spoken instructions: an input_audio part's \"data\" (base64 audio)")
            kind = q.get("type") if isinstance(q.get("type"), str) else ""
            crit = q.get("criteria")
            fields = self._typed_fields(q, kind, err)
            if kind == "choice":
                if not isinstance(crit, dict) or not crit:
                    raise err("\"criteria\" must be a non-empty object")
                options = list(crit.items())
                if self.strict_payload and any(not k or not (d is None or _payload(d)) for k, d in options):
                    raise err("option keys must be non-empty, descriptions must be null, text, an object or an array")
                if self.strict_payload and len(options) < 2:
                    raise err("\"criteria\" must have at least 2 options")
            elif kind == "score":
                if not isinstance(crit, list) or not 2 <= len(crit) <= 10:
                    raise err("\"criteria\" must be an array of 2 to 10 levels")
                if self.strict_payload and not all(_payload(c) for c in crit):
                    raise err("level descriptions must be text, an object or an array")
                options = [(str(i), c) for i, c in enumerate(crit)]
            elif kind == "noul":
                if crit is not None and not isinstance(crit, dict):
                    raise err("\"criteria\" must be an object")
                if self.strict_payload and crit and any(k not in ("false", "true") or not _payload(d)
                                                        for k, d in crit.items()):
                    raise err("\"criteria\" may only describe \"false\" and \"true\" with text, an object or an array")
                options = [(k, crit.get(k) if crit else None) for k in ("false", "true")]
                if self.noul_true_first or self.noul_criteria_order and crit and len(crit) == 2 and \
                        next(iter(crit)) == "true":
                    options.reverse()
            elif kind in KINDS_D1 and self.type in D1:
                options = []
            else:
                raise err(f"\"type\" must be one of: {', '.join(KINDS_D1 if self.type in D1 else KINDS)}")
            if len(options) > self.n_options_max:
                raise err(f"too many options ({len(options)}), this model supports at most {self.n_options_max}")
            out.append(Question(qid, kind, instructions, options, **fields))
        return out

    def _typed_fields(self, q: dict[str, Any], kind: str, err: Callable[[str], BadRequest]) -> dict[str, Any]:
        """The fields of lfm3-d1's typed questions from a request's question (``Question``'s; ``err``: its error)."""
        multiple = q.get("multiple", False)
        if not isinstance(multiple, bool):
            raise err("\"multiple\" must be a boolean")
        if "step" in q and "range" not in q:
            raise err("\"step\" needs a \"range\"")
        for key, of, given in (("multiple", "choice", multiple), ("range", "number", "range" in q),
                               ("max", "boxes", "max" in q)):
            if given and (kind != of or self.type not in D1):
                raise err(f"\"{key}\" is only supported for a {of} question of lfm3-d1 and lfm3-d1-omni")
        if self.type not in D1:
            return {}
        if kind == "boxes":
            most = q.get("max", D1_MAX_BOXES)
            if isinstance(most, bool) or not isinstance(most, int) or not 1 <= most <= D1_MAX_BOXES:
                raise err(f"\"max\" must be a whole number from 1 to {D1_MAX_BOXES}")
            return {"boxes": most}
        if kind != "number":
            return {"multiple": multiple}
        if "range" not in q:
            raise err("a number question needs a \"range\", reading a number from the state is not supported")
        ends = q["range"] if isinstance(q["range"], list) else []
        low, high = map(_real, ends) if len(ends) == 2 else (None, None)
        if low is None or high is None:
            raise err("\"range\" must be [low, high]")
        if not math.isfinite(high - low) or low >= high:
            raise err("\"range\" must go from low to high")
        n = D1_MAX_VALUES
        if "step" in q:  # (a finer step: read on the most values)
            step = _real(q["step"])
            steps = (high - low) / step if step else 0.0
            if not math.isfinite(steps) or round(steps) < 1 or not math.isclose(steps, round(steps)):
                raise err("\"step\" must be above 0 and divide the range")
            n = min(n, round(steps) + 1)
        unit = q.get("unit")
        if unit is not None and not isinstance(unit, str):
            raise err("\"unit\" must be text")
        return {"grid": (low, high, n), "unit": unit}

    def params(self, body: dict[str, Any]) -> Params:
        """A request's options (lfm3-d1's: BadRequest for the other types)."""
        given = {k: body[k] for k in ("score_readout", "abstain_below", "set_size") if body.get(k) is not None}
        if given and self.type not in D1:
            raise BadRequest(f"\"{next(iter(given))}\" is only supported by lfm3-d1 and lfm3-d1-omni")
        if given.get("score_readout", "mean") not in ("mean", "median", "argmax"):
            raise BadRequest("\"score_readout\" must be one of: mean, median, argmax")
        share = _real(given.get("abstain_below", 1.0))
        if share is None or not 0 < share <= 1:
            raise BadRequest("\"abstain_below\" must be a share in (0, 1]")
        n = given.get("set_size", 1)
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise BadRequest("\"set_size\" must be a whole number from 1")
        return Params(**given)

    def check_boxes(self, questions: list[Question], media: list[Media]) -> None:
        """lfm3-d1: a box or boxes question reads the one picture of its request (BadRequest)."""
        n = sum(m.kind == "image" for m in media)
        if not any(q.kind in ("box", "boxes") for q in questions):
            return
        if n != 1 or any(m.kind == "video" for m in media):
            raise BadRequest(f"a box or boxes question reads exactly one picture and no video, this request has {n} "
                             f"picture{'s' * (n != 1)}")
        self._edges  # noqa: B018 (its error: a model whose tokenizer has no such numbers)

    def state(self, body: dict[str, Any]) -> tuple[Any, list[Media]]:
        """A request's state without its media, and its media (``Media``: bytes and kind), in order (``files`` and its
        aliases ``images``, ``audio``, (vllm-d3) ``videos``, then a chat message's ``image_url``, ``input_audio`` and
        (lfm3-d1, vllm-d3) ``video_url`` parts; vllm-d3's images before its videos; BadRequest: a bad one or too
        many)."""
        media: list[Media] = []
        videos = self.type == "vllm-d3"
        most = MAX_IMAGES_D1 if self.type in D1 else MAX_IMAGES

        def take(data: bytes, kind: str | None) -> None:
            if len(media) >= most:
                raise BadRequest(f"too many media files, the maximum is {most}")
            media.append(Media(data, kind))

        def image(url: object, kind: str | None = None) -> None:
            if not isinstance(url, str) or not url.startswith("data:"):
                raise BadRequest("media must be data URLs (data:image/..., data:audio/... or data:video/...;base64,...)")
            try:
                data = data_bytes(url)
            except ValueError as e:
                raise BadRequest(str(e)) from None
            take(data, url_kind(url) or kind)

        def audio(data: object) -> None:
            take(clip_bytes(data), "audio")

        if body.get("videos") and not videos:
            raise BadRequest("\"videos\" is not supported")
        for key in ("files", "images", "audio", "videos"):
            if body.get(key) is None:
                continue
            if not isinstance(body[key], list):
                raise BadRequest(f"\"{key}\" must be an array")
            for url in body[key]:
                image(url)
        state = body["state"]
        wrapped = isinstance(state, dict) and "messages" in state
        messages = state["messages"] if wrapped else state
        order = lambda: sorted(media, key=lambda m: m.kind != "image") if videos else media
        if not isinstance(messages, list):
            return state, order()
        kept = []
        for msg in messages:
            if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
                kept.append(msg)
                continue
            content = []
            for part in msg["content"]:
                kind = part.get("type") if isinstance(part, dict) and isinstance(part.get("type"), str) else ""
                if kind == "image_url" and "image_url" in part:
                    u = part["image_url"]
                    image(u["url"] if isinstance(u, dict) and "url" in u else u)
                elif kind == "input_audio" and "input_audio" in part:
                    a = part["input_audio"] if isinstance(part["input_audio"], dict) else {}
                    audio(a["data"] if "data" in a else a.get("url"))
                elif kind == "video_url" and "video_url" in part and (videos or self.type in D1):  # (llama-server's media)
                    u = part["video_url"]
                    image(u["url"] if isinstance(u, dict) and "url" in u else u, "video")
                else:
                    content.append(part)
            kept.append({**msg, "content": content})
        return ({**state, "messages": kept} if wrapped else kept), order()

    # ------------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------------

    def n_variants(self, q: Question) -> int:
        """Prompts of a question (lev shows a choice's options in two orders: its preference for the first label
        cancels)."""
        return 2 if self.type == "lev" and q.kind == "choice" and len(q.options) > 1 else 1

    def n_outputs(self, q: Question) -> int:
        if q.kind in ("box", "boxes"):  # (per box: its presence yes, no, then each edge's values)
            return q.boxes * (2 + 4 * D1_EDGE_GRID[2])
        if q.multiple:  # (yes, no per option)
            return 2 * len(q.options)
        if q.grid is not None:
            return q.grid[2]
        return LEV_RATINGS if self.type == "lev" and q.kind == "noul" else len(q.options)

    def _options(self, q: Question, variant: int) -> list[dict[str, Any]]:
        n = len(q.options)
        out = []
        for i in range(n):
            key, desc = q.options[i if variant == 0 else n - 1 - i]
            o = {"key": key, "description": desc}
            if self.type == "kev":
                o = {"key": _kev_text(key), "description": None if desc is None else _kev_text(desc)}
            if self.label_texts:
                o["label"] = self.label_texts[i]
            if self.type in D1:
                o["label"] = self.d1_labels(q)[0][i]
            out.append(o)
        return out

    def d1_labels(self, q: Question) -> tuple[list[str], list[list[int]]]:
        """lfm3-d1: each option's code (the template's label) and its group of single tokens, whose largest logit is
        the option's score (llama-server's ``d1_labels``, the runner's ``readout_ids``): a level's digit, a noul's yes /
        Yes / YES (no / ...), a choice's code and the code after a space; the codes are the options' keys when each is
        a letter, else A .. Z, then AA, AB ..; a code of several tokens or one taken: the first free of ``D1_POOL``."""
        encode = self.tokenizer.encode
        key = _d1_key(q)
        if key in self._d1:
            return self._d1[key]

        def singles(forms: list[str]) -> list[int]:
            out: list[int] = []
            for f in forms:
                ids = encode(f)
                if len(ids) == 1 and ids[0] not in out:
                    out.append(ids[0])
            return out

        texts: list[str] = []
        groups: list[list[int]] = []
        if q.kind != "choice":
            for k, _ in q.options:
                g = singles([k] if q.kind == "score" else ["yes", "Yes", "YES"] if k == "true" else ["no", "No", "NO"])
                if not g:
                    raise RuntimeError(f"decision label is not a single token: {k}")
                texts.append(k)
                groups.append(g)
        else:
            keys = [k for k, _ in q.options]
            n = len(keys)
            if all(len(k.encode()) == 1 and k.isalpha() for k in keys):
                codes = keys
            else:
                codes = [chr(65 + i) if i < 26 else chr(65 + (i - 26) // 26) + chr(65 + (i - 26) % 26) for i in range(n)]
            used: set[int] = set()

            def take(code: str) -> bool:
                ids = encode(code)
                if len(ids) != 1 or ids[0] in used:
                    return False
                used.add(ids[0])
                texts.append(code)
                groups.append([ids[0]] + [t for t in singles([" " + code]) if t != ids[0]])
                return True

            for code in codes:
                if not take(code) and not any(take(c) for c in D1_POOL):
                    raise BadRequest(f"no single-token label left for {n} options")
        self._d1[key] = (texts, groups)
        return texts, groups

    def _number_groups(self, grid: tuple[float, float, int], scale: float = 1.0) -> list[list[int]] | None:
        """lfm3-d1: per value of a grid, times ``scale``, the tokens of its number and of the number after a space
        (``d1_number_groups``); None: a value is no whole number of one token."""
        encode, out = self.tokenizer.encode, []
        for v in _values(grid) * scale:
            n = float(np.rint(v))
            ids = encode(str(int(n))) if abs(n) <= 1e15 and math.isclose(n, v, abs_tol=1e-6) else []
            if len(ids) != 1:
                return None
            spaced = encode(f" {int(n)}")
            out.append(ids + (spaced if len(spaced) == 1 and spaced != ids else []))
        return out

    def _grid_labels(self, grid: tuple[float, float, int]) -> tuple[list[str], list[list[int]]]:
        """lfm3-d1: a number question's values as label tokens: the numbers themselves (no codes: []), else the codes
        of a score's levels (up to 10 values) or of a choice's options."""
        groups = self._number_groups(grid)
        if groups is not None:
            return [], groups
        n = grid[2]
        return self.d1_labels(Question("", "score" if n <= 10 else "choice", "", [(str(i), None) for i in range(n)]))

    @cached_property
    def _edges(self) -> list[list[int]]:
        """lfm3-d1: the label tokens of a box edge's values (the numbers 0 to 999)."""
        groups = self._number_groups(D1_EDGE_GRID, 1000.0)
        if groups is None:
            raise BadRequest("this model does not support box questions")
        return groups

    @cached_property
    def _noul_tail(self) -> str:
        """lfm3-d1: what the template writes after a noul question's instructions (no criteria) up to the answer."""
        text = self.render(None, [], replace(YES_NO, instructions=SENTINEL), 0)
        return text[text.index(SENTINEL) + len(SENTINEL):]

    def typed_text(self, q: Question, media: bool) -> tuple[str, list[int]]:
        """lfm3-d1: a typed question's text after its instructions, to the prompt's end (d1's prompt.py, llama-server's
        ``d1_typed_text``: the template writes no typed question), and the ends of its slots in it, "<name>:" lines
        after the assistant's header, each read at its colon (a number: none, the last token). ``media``: the prompt
        has media (their markers in the request's texts become " ")."""
        def user(v: Any) -> str:
            return d1_break(_replace_text(_py_text(v), MEDIA_MARKER, " ") if media else _py_text(v), self.spellings)

        lead = D1_ASSISTANT + self._noul_tail.rpartition(D1_ASSISTANT)[2]
        if q.grid is not None:
            low, high, n = q.grid
            step, unit = (high - low) / (n - 1), "" if q.unit is None else " " + user(q.unit)
            codes, _ = self._grid_labels(q.grid)
            if not codes:
                return (f"\n\nEstimate from {low:g} to {high:g}{unit}, in steps of {step:g}. Reply with the number only."
                        + lead), []
            return (f"\n\nEstimate from {low:g} to {high:g}{unit} on {n} equally spaced values, step {step:g}: "
                    f"{codes[0]} is {low:g}, {codes[-1]} is {high:g}. Reply with the code only." + lead), []
        legend = ("Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, "
                  "left and right from its left edge.")
        if q.kind == "box":
            text = (f"\n\nPresence is yes or no. {legend} Reply with yes or no at present, then one number at top, "
                    "bottom, left and right.")
            names = ["present", *D1_EDGES]
        elif q.kind == "boxes":
            text = (f"\n\nEvery one of them, {D1_MAX_BOXES} at most, in reading order (left edge, then top). Present k is "
                    f"yes when there are at least k. {legend} Reply with yes or no at each present, then its top, bottom, "
                    "left and right.")
            names = [f"{name} {k}" for k in range(1, q.boxes + 1) for name in ("present", *D1_EDGES)]
        else:
            names = [user(json.dumps(k, ensure_ascii=False)) for k, _ in q.options]
            text = "\n\nOptions:\n" + "\n".join(f"{name}: {user(d or k)}" for name, (k, d) in
                                               zip(names, q.options, strict=True))
            text += "\n\nReply with yes or no for each option."
        text += lead
        ends = []
        for i, name in enumerate(names):
            text += "\n" * (i > 0) + name + ":"
            ends.append(len(text))
        # (fewer boxes than the model was trained to read: the last colon with the line end the next box would follow,
        # where one token holds both)
        if q.kind == "boxes" and q.boxes < D1_MAX_BOXES and \
                self._pieces(text[text.rindex(D1_ASSISTANT):] + "\n")[-1].strip(b" \t\n").endswith(b":"):
            text += "\n"
        return text, ends

    def _pieces(self, text: str) -> list[bytes]:
        """The texts of a text's tokens."""
        out = [self.tokenizer.decode_bytes([t], special=True) for t in self.tokenizer.encode(text)]
        if b"".join(out) != text.encode():
            raise RuntimeError("unexpected tokens of the decision prompt")
        return out

    def _d1_rows(self, q: Question, media: bool) -> np.ndarray:
        """lfm3-d1: the places of a question's rows from its last token (0: the last): a slot's is the token that holds
        its colon (``typed_text``; the rest of the token white space)."""
        text, slots = self.typed_text(q, media) if q.typed else ("", [])
        if not slots:
            return np.zeros(1, np.int64)
        start = text.rindex(D1_ASSISTANT)
        tail = text[start:]
        ends = np.cumsum([len(x) for x in self._pieces(tail)])
        raw = tail.encode()
        at = []
        for e in slots:
            i = len(tail[:e - start].encode())
            j = int(np.searchsorted(ends, i))  # (the token of byte i - 1, the colon)
            if raw[i:ends[j]].strip(b" \t\n"):
                raise RuntimeError("unexpected tokens of the decision prompt")
            at.append(j - (len(ends) - 1))
        return np.array(at)

    def render(self, state: Any, questions: list[Question], q: Question, variant: int, n_images: int = 0) -> str:
        """The prompt text of a question's variant (the template takes the raw JSON values: it serializes those that
        are not strings), with ``n_images`` images: a ``MEDIA_MARKER`` each where the template puts them (none in the
        input's values: llama-server's)."""
        if q.typed:  # (the template writes the prompt up to the instructions)
            whole = self.render(state, questions, replace(YES_NO, instructions=q.instructions), 0, n_images)
            if not whole.endswith(self._noul_tail):
                raise RuntimeError("unexpected layout of the decision prompt")
            return whole[:-len(self._noul_tail)] + self.typed_text(q, n_images > 0 or spoken(q.instructions))[0]
        inp: dict[str, Any] = {"id": q.id, "type": q.kind, "instructions": q.instructions, "state": state,
                               "options": self._options(q, variant)}
        if self.type == "nimble":  # (its prompt lists all the questions)
            inp["questions"] = [{"id": x.id, "type": x.kind, "instructions": x.instructions,
                                 "options": self._options(x, 0)} for x in questions]
        if self.type == "lev":
            inp = _sort_keys(inp)
        if self.type == "kev":  # (text only)
            inp["state"], inp["instructions"] = _kev_text(state), _kev_text(q.instructions)
        if self.type in D1:  # (JSON values as Python's str() writes them, a choice's empty ones as its key)
            if not spoken(q.instructions):
                inp["instructions"] = _py_text(q.instructions)
            for o in inp["options"]:
                d = o["description"]
                o["description"] = _py_text(d) if d or d is not None and q.kind != "choice" else d
            inp = d1_break(inp, self.spellings)
        if n_images or spoken(q.instructions):
            inp = _replace_text(inp, MEDIA_MARKER, " ", keys=True)
        inp["images"] = [MEDIA_MARKER] * n_images
        if spoken(q.instructions):  # (heard where its text would be, after the state's media: llama-server's)
            inp["instructions"] = MEDIA_MARKER
        return render_template(self.template, **inp)

    def joint_prompt(self, state: Any, q: Question) -> tuple[list[int], np.ndarray]:
        """vllm-decision2's prompt of a question (``fill_task_joint``): the template's text (the values with sorted keys,
        none of them a piece marker) split into its pieces, each tokenized alone; the rows: the last token of each
        option's span, then of the question's."""
        inp = {"state": state, "questions": [{"id": q.id, "type": q.kind, "instructions": q.instructions,
                                              "options": [{"key": k, "description": d} for k, d in q.options]}]}
        inp = _replace_text(_sort_keys(inp), CLEF_MARKER, "<<clef ")
        text = render_template(self.template, **inp, images=[], sep=CLEF_SEP, mark_question=CLEF_QUESTION,
                               mark_option=CLEF_OPTION)
        ids: list[int] = []
        options: list[int] = []
        question = -1
        for piece in text.split(CLEF_SEP):
            mark = next((m for m in (CLEF_QUESTION, CLEF_OPTION) if piece.startswith(m)), None)
            toks = self.tokenizer.encode(piece[len(mark):] if mark else piece)
            if mark and not toks:
                raise BadRequest("the instructions and the options of a question must not be empty")
            ids += toks
            if mark == CLEF_OPTION:
                options.append(len(ids) - 1)
            elif mark == CLEF_QUESTION:
                if question >= 0:
                    raise RuntimeError("unexpected layout of the decision prompt")
                question = len(ids) - 1
        if question < 0 or len(options) != len(q.options):
            raise RuntimeError("unexpected layout of the decision prompt")
        return ids, np.array([*options, question])

    def prompts(self, state: Any, questions: list[Question], *, media: list[Sequence] | tuple[()] = (),
                set_size: int = 0, max_tokens: int = 0,
                spoken_media: dict[int, Sequence] | None = None) -> list[Prompt]:
        """Every question's variants as prompts (``media``: the request's media as the model reads them,
        ``Model.image_tokens`` / ``media_tokens``: the prompts are then sequences; ``spoken_media``: a spoken question's
        clip by its index, lfm3-d1-omni); lfm3-d1: sequences of ``set_size`` questions after their state
        (``_d1_prompts``; 0: up to ``D1_SET_SIZE``, of at most ``max_tokens`` (0: any) where a question alone fits)."""
        if self.type in D1:
            return self._d1_prompts(state, questions, media=list(media), set_size=set_size, max_tokens=max_tokens,
                                    spoken=spoken_media or {})
        encode, out = self.tokenizer.encode, []
        for i, q in enumerate(questions):
            if self.joint is not None:
                out.append(Prompt(i, 0, *self.joint_prompt(state, q)))
                continue
            for v in range(self.n_variants(q)):
                ids = splice(self.render(state, questions, q, v, len(media)), MEDIA_MARKER, list(media), encode)
                if self.type == "kev":  # (an option read at its end token, the question at the last)
                    marks = [j for j, t in enumerate(ids) if t == self.marker]
                    if len(marks) != len(q.options):
                        raise RuntimeError("unexpected layout of the decision prompt")
                    rows = np.array(marks + [len(ids) - 1])
                else:
                    rows = np.array([len(ids) - 1])
                out.append(Prompt(i, v, ids, rows))
        return out

    def _d1_prompts(self, state: Any, questions: list[Question], *, media: list[Sequence], set_size: int,
                    max_tokens: int, spoken: dict[int, Sequence]) -> list[Prompt]:
        """lfm3-d1's sequences (the runner's ``pack_set``): the prompt of a sequence's first question as the template
        writes it (the images, the state, "QUESTION:\\n", the question up to its answer), then each further question's
        part after ``D1_HEADER``, tokenized alone; the state is the tokens before the first question's own (its part's
        tokens alone: the images are the state's, as the runner's media). A question's part is its prompt after the
        template's head (its text with no state). Every sequence holds ``set_size`` questions (BadRequest: read at more
        than ``D1_MAX_ROWS`` rows), without one ``D1_SET_SIZE``, or as many fewer as all of them need to stay within
        ``max_tokens`` tokens and those rows (llama-server's ``split_sets``: the answers are the runner's at that set
        size). A spoken question's clip (``spoken``) is its part's media marker."""
        n = len(media)
        if spoken:  # (the state's text is the same in every question's prompt)
            state = _replace_text(state, MEDIA_MARKER, " ", keys=True)
        head = self.render(None, [], replace(YES_NO, instructions=SENTINEL), 0, n)
        head = head[:head.find(SENTINEL)]
        parts, prefix = [], None
        for i, q in enumerate(questions):
            whole, alone = self.render(state, questions, q, 0, n), self.render(None, questions, q, 0, n)
            part = alone[len(head):]
            if not alone.startswith(head) or not whole.endswith(part) or prefix not in (None, whole[:-len(part)]) \
                    or (n or i in spoken) and part.count(MEDIA_MARKER) != (i in spoken):
                raise RuntimeError("unexpected layout of the decision prompt")
            prefix = whole[:-len(part)]
            parts.append(part)
        header = "" if state is None else D1_HEADER
        if prefix is None or not prefix.endswith(header):
            raise RuntimeError("unexpected layout of the decision prompt")

        def tokens(text: str, i: int, before: list[Sequence] | tuple[()] = ()) -> list[int] | Sequence:
            return splice(text, MEDIA_MARKER, [*before, *([spoken[i]] if i in spoken else [])], self.tokenizer.encode)

        rows = [self._d1_rows(q, n > 0 or i in spoken) for i, q in enumerate(questions)]
        first = [len(tokens(p, i)) for i, p in enumerate(parts)]
        more = [tokens(header + p, i) for i, p in enumerate(parts)]
        S = len(tokens(prefix + parts[0], 0, media)) - first[0]
        N = len(questions)

        def fits(size: int, max_tokens: int) -> bool:
            sets = [range(i, min(N, i + size)) for i in range(0, N, size)]
            return all(sum(len(rows[j]) for j in s) <= D1_MAX_ROWS and
                       (not max_tokens or S + first[s[0]] + sum(len(more[j]) for j in s[1:]) <= max_tokens) for s in sets)

        if set_size > 1 and not fits(set_size, 0):
            raise BadRequest(f"the questions of a set are read at more than {D1_MAX_ROWS} positions, use a smaller "
                             "\"set_size\"")
        size = set_size or next((k for k in range(min(D1_SET_SIZE, N), 1, -1) if fits(k, max_tokens)), 1)
        out: list[Prompt] = []
        for i in range(0, N, size):
            ids, ends = tokens(prefix + parts[i], i, media), []
            qs = list(range(i, min(N, i + size)))
            for j in qs:
                if j > i:
                    ids = ids + more[j]
                ends.append(len(ids))
            out.append(Prompt(i, 0, ids, np.concatenate([e - 1 + rows[j] for e, j in zip(ends, qs, strict=True)]),
                              questions=qs, reads=[len(rows[j]) for j in qs], sets=(S, *ends)))
        return out

    # ------------------------------------------------------------------
    # Answers
    # ------------------------------------------------------------------

    def _largest(self, groups: list[list[int]], x: np.ndarray) -> np.ndarray:
        """lfm3-d1: per row of ``x`` each group's largest logit (rows, groups)."""
        tokens = [t for g in groups for t in g]
        missing = sorted(set(tokens) - self._rows.keys())
        if missing:
            assert self.lm_rows is not None  # (a D1 type's: ``of``)
            self._rows.update(zip(missing, self.lm_rows(missing), strict=True))
        z = x @ np.stack([self._rows[t] for t in tokens]).T
        return np.maximum.reduceat(z, np.cumsum([0, *(len(g) for g in groups[:-1])]), axis=1)

    def scores(self, q: Question, rows: np.ndarray) -> np.ndarray:
        """A variant's raw outputs from its question's rows (``Prompt.split``, output-normed)."""
        x = np.asarray(rows, np.float64)
        if self.type in D1:
            if q.kind in ("box", "boxes"):
                x = x.reshape(q.boxes, 5, -1)
                edges = self._largest(self._edges, x[:, 1:].reshape(4 * q.boxes, -1)).reshape(q.boxes, -1)
                return np.concatenate([self._largest(self.d1_labels(YES_NO)[1], x[:, 0]), edges], axis=1).reshape(-1)
            groups = self.d1_labels(YES_NO if q.multiple else q)[1] if q.grid is None else self._grid_labels(q.grid)[1]
            return self._largest(groups, x).reshape(-1)
        if self.joint is not None:
            return self.joint.scores(x[:-1], x[-1])
        if self.type == "kev":
            e = x @ self.head.T + self.bias  # (rows, out)
            half = e.shape[1] // 2
            return e[:-1, half:] @ e[-1, :half] / math.sqrt(half)
        assert self.head is not None  # (the other types': ``of``)
        return self.head[:self.n_outputs(q)] @ x[-1]

    def temperature(self, q: Question) -> float:
        """A question's temperature: by kind and number of options (the buckets its fit used), else by kind, else 1."""
        n = len(q.options)
        if self.type == "lev":
            bucket = "small" if n <= 8 else "mid" if n <= 26 else "large"
        else:
            bucket = "2" if n <= 2 else "3_5" if n <= 5 else "6_10" if n <= 10 else "11"
        return self.temperatures.get(f"{q.kind}.{bucket}", self.temperatures.get(q.kind, 1.0))

    def confidence(self, kind: str, p: np.ndarray) -> float:
        """TypeSafe's confidence formulas (vllm-d3, vllm-decision2: the normalized entropy)."""
        n = len(p)
        if n < 2:
            return 1.0
        if self.type in ("vllm-d3", "vllm-decision2"):
            h = -sum(float(x) * math.log(x) for x in p if x > 0)
            return max(0.0, min(1.0, 1.0 - h / math.log(n)))
        if self.type in D1:  # (the answer's probability: d1's api.py)
            return float(p.max())
        if kind == "choice":
            return max(0.0, (float(p.max()) - 1 / n) / (1 - 1 / n))
        mode = int(np.argmax(p))
        dist = sum(float(p[i]) * abs(i - mode) for i in range(n))
        uniform = sum(abs(i - (n - 1) / 2) / n for i in range(n))
        return max(0.0, 1.0 - dist / uniform)

    def _calibrated(self, name: str, p: float) -> float:
        """lfm3-d1: a probability through a calibration table (linear between its knots, flat past them)."""
        table = self.calibration.get(name)
        return p if table is None or not len(table) else float(np.interp(p, table[:, 0], table[:, 1]))

    def _typed_answer(self, q: Question, s: np.ndarray) -> dict[str, Any]:
        """lfm3-d1: a typed question's answer from its outputs, at no temperature, through its calibration table (d1's
        api.py): a number's median and its interval from the quantiles 0.1 to 0.9; the options that are a yes; a box
        where it is present, each edge its median, with the share of the boxes drawn from the edges' distributions that
        overlap it (``_box_confidence``); boxes in reading order, those up to the first that is not present."""
        if q.grid is not None:
            values, cdf = _values(q.grid), np.cumsum(_softmax(s))
            table = self.calibration.get("estimate", np.zeros((0, 2)))
            levels = np.interp([0.1, 0.5, 0.9], table[:, 1], table[:, 0]) if len(table) else np.array([0.1, 0.5, 0.9])
            low, mid, high = values[np.minimum(np.searchsorted(cdf, levels), len(values) - 1)].tolist()
            return {"type": "number", "number": mid, "interval": [low, high], "unit": q.unit}
        if q.multiple:
            p = {k: self._calibrated("multiple", float(_softmax(z)[0]))
                 for (k, _), z in zip(q.options, s.reshape(-1, 2), strict=True)}
            return {"type": "choice", "choices": [k for k, v in p.items() if v >= 0.5], "probabilities": p}
        presence: list[float] = []
        found: list[tuple[np.ndarray, dict[str, Any]]] = []
        for z in s.reshape(q.boxes, -1):  # (box k is present where there are at least k: never more likely than k - 1)
            presence.append(min([*presence[-1:], self._calibrated(f"found:{q.kind}", float(_softmax(z[:2])[0]))]))
            if presence[-1] >= 0.5:
                box, share = _box(np.stack([_softmax(e) for e in z[2:].reshape(4, -1)]))
                found.append((box, {"box": dict(zip(D1_EDGES, box.tolist(), strict=True)), "found": presence[-1],
                                    "confidence": self._calibrated(q.kind, share)}))
        if q.kind == "box":
            return {"type": "box", **(found[0][1] if found else {"box": None, "found": presence[0], "confidence": 0.0})}
        found.sort(key=lambda b: (b[0][2], b[0][0]))
        return {"type": "boxes", "boxes": [b for _, b in found], "count": len(found), "at_least": len(found) == q.boxes,
                "presence": presence}

    def answer(self, q: Question, scores: list[np.ndarray], *, media: bool = False, params: Params = PARAMS
               ) -> dict[str, Any]:
        """A question's answer from its variants' scores (each softmaxed at the question's temperature, or with
        ``media`` the file's ``image`` one where it has it, the second variant's in reverse order, then averaged);
        ``params``: lfm3-d1's request options."""
        n = self.n_outputs(q)
        if len(scores) != self.n_variants(q) or any(len(s) != n for s in scores):
            raise RuntimeError("decision result does not match the number of options")
        if q.typed:
            return self._typed_answer(q, np.asarray(scores[0], np.float64))
        T = self.temperatures["image"] if media and "image" in self.temperatures else self.temperature(q)
        probs = np.zeros(n)
        for v, s in enumerate(scores):
            z = np.asarray(s, np.float64)
            if q.kind == "score" and n in self.score_bias:
                z = z + self.score_bias[n]
            p = np.exp((z - z.max()) / T)
            p /= p.sum()
            probs += (p if v == 0 else p[::-1]) / len(scores)
        out: dict[str, Any] = {"type": q.kind}
        if q.kind == "noul":
            if self.type == "lev":
                out["noul"] = float(sum(probs[i] * i / (n - 1) for i in range(n)))
            else:
                out["noul"] = float(probs[[k for k, _ in q.options].index("true")])
            return out
        pr = {k: float(p) for (k, _), p in zip(q.options, probs, strict=True)}
        if q.kind == "choice":
            best, confidence = int(np.argmax(probs)), self.confidence(q.kind, probs)
            unknown = _unknown_option(q) if params.abstain_below > 0 else None
            if unknown is not None:  # (d1's api.py: ``choice_index``)
                others = np.delete(probs, unknown)
                if others.sum() <= 0 or others.max() < params.abstain_below * others.sum():
                    best = unknown
                confidence = float(probs[best])
            out |= {"choice": q.options[best][0], "probabilities": pr, "confidence": confidence}
        else:
            legend = {k: json.dumps(_sort_keys(d), ensure_ascii=False, separators=(",", ":"))
                      if self.canonical_legend and not isinstance(d, str) else d for k, d in q.options}
            score = float(sum(i * p for i, p in enumerate(probs)))
            if self.type in D1 and params.score_readout == "median":  # (the first level the cumulative half is reached at)
                score = float(min(int(np.searchsorted(np.cumsum(probs), 0.5)), n - 1))
            elif self.type in D1 and params.score_readout == "argmax":
                score = float(np.argmax(probs))
            out |= {"score": score, "legend": legend, "probabilities": pr, "confidence": self.confidence(q.kind, probs)}
        return out


__all__ = ["D1", "IMAGE_TYPES", "TYPES", "BadRequest", "Decisions", "JointHead", "Params", "Prompt", "Question",
           "d1_break", "decision_type", "escape_special", "spoken"]
