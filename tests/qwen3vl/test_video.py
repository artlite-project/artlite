"""Videos for Qwen3-VL's mmproj (``models.qwen3vl.host.video_plan``; frames in pairs, one temporal patch each): the app's
prompt (``Qwen.chat``, a decision's ``Qwen.media_tokens``) against llama.cpp's (libmtmd): the token ids, the media rows'
places and every piece's M-RoPE position; the float64 encoder of a pair (``ref.Encoder``: kernel t on frame t; an odd
last frame alone, both kernels on it) against llama.cpp's embeddings, on a BF16 tower (llama.cpp's CPU runs a Q8_0
file's matmuls on 8-bit activations); the NPU's pairs against the float64 encoder."""

import os
import types
from collections.abc import Iterable

import numpy as np
import pytest

from artlite.gguf_model import GGUFFile
from artlite.model_config import MODELS_DIR, QwenConfig, decision_gguf, decision_mmproj, qwen_gguf
from models import video as VD
from models.overlay_model import OverlayModel
from models.qwen3vl import host as Q
from models.qwen3vl.npu import NpuVision
from models.qwen35.qwen import NpuQwen, Qwen
from models.sequence import MEDIA, Sequence, load_image
from models.tokenizer import BpeTokenizer
from models.video_plan import Videos

from ..common import ASTRONAUT, normalized, video_file, video_frames
from ..goldens.media import golden
from ..model_files import require
from ..numerics import kl_agree, rel_rows
from . import ref as V

CHAT = (qwen_gguf("Q4_K_M", "9B"), os.path.join(MODELS_DIR, "lmstudio-community", "Qwen3.5-9B-GGUF",
                                               "mmproj-Qwen3.5-9B-BF16.gguf"))
MARKER = "<__media__>"
ANSWER = ("The video shows an astronaut in a white spacesuit riding a brown horse. The camera slowly pans across the "
          "picture, so the astronaut and the horse move through the frame while the background stays the same.")


class _Vision(NpuVision):
    """The encoder's token counts, zero rows (no weights, no NPU)."""

    def __init__(self, hidden: int):
        self.hidden = hidden

    def sequence(self, image: str) -> Sequence:
        px = Q.image_pixels(load_image(image))
        g = Q.Grid(px.shape[0] // 32, px.shape[1] // 32)
        return g.sequence(np.zeros((g.tokens, self.hidden), np.float32))

    def pairs(self, frames: Iterable[np.ndarray]) -> list[np.ndarray]:
        fr = list(frames)
        return [np.zeros((fr[0].shape[0] // 32 * (fr[0].shape[1] // 32), self.hidden), np.float32)
                for _ in range(0, len(fr), 2)]


def _host(model: str) -> Qwen:
    """The model's host side with a stand-in encoder."""
    m = object.__new__(Qwen)
    m.gguf = GGUFFile(model)
    m.cfg = QwenConfig.from_gguf(m.gguf)
    m.tokenizer = BpeTokenizer(m.gguf)
    m.vision, m._image_prompt, m._videos = _Vision(m.cfg.hidden_size), Q.image_prompt, Videos()
    return m


def _same_as_llama(seq: Sequence, chunks: list[dict]) -> None:
    """The ids, the media rows' places and the position each chunk starts at are llama.cpp's."""
    assert [int(t) for t in seq.ids] == [t for c in chunks for t in c.get("text", [MEDIA] * c.get("image", 0))]
    at, pos = 0, 0
    for c in chunks:
        n = len(c["text"]) if "text" in c else c["image"]
        assert int(seq.pos[at, 0]) == pos and (n == 1 or "image" not in c or int(seq.pos[at + n - 1, 0]) == pos), (at, c)
        at, pos = at + n, pos + (n if "text" in c else c["n_pos"])


def test_chat_tokens() -> None:
    """A conversation with an image and three videos (one with an odd last frame, one cut inside a pair), text around
    them."""
    require(*CHAT)
    m = _host(CHAT[0])
    parts = [("text", "Three files:"), ("image", ASTRONAUT), ("video", "odd-25fps"), ("text", "and"), ("video", "short"),
             ("video", "cut"), ("text", "What happens?")]
    path = lambda k, what: video_file(what) if k == "video" else what
    seq = m.chat([{"role": "user", "content": [{"type": k, k: path(k, what)} for k, what in parts]}])
    text = m.chat_text([{"role": "user", "content": "".join(what if k == "text" else MARKER for k, what in parts)}])
    _same_as_llama(seq, golden(*CHAT, [path(k, what) for k, what in parts if k != "text"], text).chunks)


@pytest.mark.parametrize("name", ["odd-25fps", "big-1080p", "astronaut-silent"])
def test_decision_tokens(name: str) -> None:
    """vllm-d3's videos: at most 32 frames of at most 196 tokens."""
    model, mmproj = decision_gguf("d3-lite"), decision_mmproj("d3-lite")
    require(model, mmproj)
    m, path = _host(model), video_file(name)
    seq = m.tokenizer.encode("State:\n") + m.media_tokens(VD.read(path), "video") + m.tokenizer.encode(" the end")
    _same_as_llama(seq, golden(model, mmproj, path, f"State:\n{MARKER} the end").chunks)


def test_stopped_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    """A prompt stopped after any of its tokens (a chunk's end inside a pair's grid too), then the rest of it as the
    prompt cache continues it: every slot's M-RoPE position and the next one as those of the whole prompt."""
    grid = Q.Grid(10, 18)
    rows = np.zeros((grid.tokens, 4), np.float32)
    seq = Sequence.join([list(range(10)), grid.sequence(rows), [1, 2], grid.sequence(rows), list(range(5))])

    def prompt(self: NpuQwen, tokens: Sequence, **_: object) -> None:
        self.position += stop.pop() if stop else len(tokens)
        if self.position < len(seq):
            raise KeyboardInterrupt

    monkeypatch.setattr(OverlayModel, "prompt", prompt)
    monkeypatch.setattr(NpuQwen, "capacity", 512)
    ropes = {}
    for cut in (None, *range(len(seq))):
        m = object.__new__(NpuQwen)
        m._rounds, m.position, m.rope_next = None, 0, 0
        m.overlay = types.SimpleNamespace(rope=np.zeros((512, 3), np.int64))
        stop = [] if cut is None else [cut]
        if cut is not None:
            with pytest.raises(KeyboardInterrupt):
                m.prompt(seq)
        m.prompt(seq[cut or 0:])
        ropes[cut] = np.vstack([m.overlay.rope[:len(seq)], [[m.rope_next] * 3]])
    assert [c for c, r in ropes.items() if not np.array_equal(r, ropes[None])] == []


def _pairs(path: str, *, d3: bool) -> tuple[np.ndarray, list[np.ndarray]]:
    """A video's frames as the app reads them, and its pairs as the float64 encoder's inputs."""
    data = VD.read(path)
    info = VD.probe(data)
    plan = Q.video_plan(info.n_frames, info.fps, info.width, info.height, d3=d3)
    fr = video_frames(data, info, plan.indices, (plan.width, plan.height))
    out = [np.stack([normalized(fr[f]) for f in p]) for p in plan.pairs(len(fr))]
    return fr, [x if len(x) == 2 else x[0] for x in out]


def test_pair_reference() -> None:
    """Each pair's (and the odd last frame's) float64 embeddings within 3% of llama.cpp's."""
    require(*CHAT)
    path = video_file("odd-25fps")
    g = golden(*CHAT, path, f"<|im_start|>user\n{MARKER}Describe the video.<|im_end|>\n")
    enc, (_, pairs) = V.Encoder(CHAT[1]), _pairs(path, d3=False)
    images = [k for k, c in enumerate(c for c in g.chunks if "text" not in c)]
    assert len(images) == len(pairs) == 3
    errs = [float(np.linalg.norm(enc.forward(x).numpy() - g.embd(k)) / np.linalg.norm(g.embd(k)))
            for k, x in zip(images, pairs, strict=True)]
    print(f"pairs vs llama.cpp {[round(e, 4) for e in errs]}")
    assert max(errs) < 3e-2


@pytest.mark.parametrize("name", ["9B", "d3-lite", "d3-nano"])
def test_npu_pairs(name: str) -> None:
    """The NPU's pairs of a video with an odd last frame (the pair's patch GEMM, KP 1600, then the image program's layers)
    as far from the float64 encoder as a still image of the same size: the median per merged token within 1.3x of the
    first frame's as an image."""
    mmproj = CHAT[1] if name == "9B" else decision_mmproj(name)
    require(mmproj)
    v, enc = NpuVision(mmproj), V.Encoder(mmproj)
    fr, pairs = _pairs(video_file("odd-25fps"), d3=name != "9B")
    med = lambda got, x: float(np.median(rel_rows(np.asarray(got, np.float64), enc.forward(x).numpy())))
    still = med(v.pairs(fr[:1])[0], normalized(fr[0]))
    errs = [med(e, x) for e, x in zip(v.pairs(fr), pairs, strict=True)]
    print(f"{name}: median per token {[round(e, 4) for e in errs]}, a still image {still:.4f}")
    assert max(errs) < 1.3 * still



@pytest.mark.slow
def test_app_video() -> None:
    """Qwen3.5 9B with a video of 14 s, teacher-forced over a description: the prompt is llama.cpp's, and the KL against
    llama.cpp's run (its CPU encoder and language model) near that of the NPU's language model on llama.cpp's own media
    rows."""
    require(*CHAT)
    path = video_file("astronaut-silent")
    m = Qwen(CHAT[0], mmproj=CHAT[1], spec_type="none")
    msgs = [{"role": "user", "content": [{"type": "video", "video": path}, {"type": "text", "text": "What happens?"}]}]
    seq, answer = m.chat(msgs), m.encode(ANSWER)
    text = m.chat_text([{"role": "user", "content": MARKER + "What happens?"}])
    gold = golden(*CHAT, path, text, answer=answer)
    _same_as_llama(seq + answer, gold.chunks)
    rows = np.concatenate([gold.embd(i) for i in range(sum("image" in c for c in gold.chunks))])
    want = np.asarray(gold.logits, np.float32)[-len(answer) - 1:-1]
    npu = m.load(capacity=8192)
    kls = []
    for s in (Sequence(seq.ids, seq.given, rows, seq.pos, seq.next), seq):
        npu.reset()
        kls.append(kl_agree(want, np.stack([npu.forward(s)] + [npu.step(t) for t in answer[:-1]])))
    print(f"{len(seq)} tokens: KL vs llama.cpp {kls[1][0]:.5f} (agree {kls[1][1]:.3f}), on its media rows {kls[0][0]:.5f}")
    assert kls[1][0] < 2 * kls[0][0] + 0.005 and kls[1][1] > 0.9
