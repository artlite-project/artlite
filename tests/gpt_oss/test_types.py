"""The attention and LM head types of the published gpt-oss files besides Q4_K_M's (``FILES``; every file's experts are MXFP4)
on the NPU, as random weights in Q4_K_M's header: two layers (a sliding-window one, a full one) and the head against the
numpy reference (``ref``, fp32 weights), in decode steps and as a chunk of the prefill. The experts are zeros, so the
layers' output is their attention's: the projections with their biases, which each type's tiles hold in their own way."""

import numpy as np
import pytest

from artlite.gguf_model import GGUFFile
from artlite.model_config import GptOssConfig, gpt_oss_gguf
from models.gpt_oss.image import GptOssImage
from models.gpt_oss.overlay import GptOssOverlay
from models.gpt_oss.prefill import GptOssPrefill

from ..common import sized
from ..numerics import rel
from ..random_model import random_gguf
from . import ref

VOCAB = 1024
STEPS = (1, 2, 4, 3, 4, 4, 2, 4)
# (q and k, v, the output of layer 0, of layer 1, the LM head)
FILES = {"Q4_0": ("Q4_0", "Q4_0", "Q4_0", "Q4_0", "Q8_0"), "Q4_1": ("Q4_1", "Q4_1", "Q4_1", "Q4_1", "Q8_0"),
         "Q4_K_S": ("Q5_0", "Q5_1", "Q4_K", "Q4_K", "Q8_0"), "Q5_K_M": ("Q5_1", "Q8_0", "Q5_K", "Q5_K", "Q8_0"),
         "Q5_K_S": ("Q5_1", "Q5_1", "Q5_K", "Q5_K", "Q8_0"), "Q6_K": ("Q8_0", "Q8_0", "Q6_K", "Q6_K", "Q8_0"),
         "UD-Q4_K_XL": ("Q5_0", "Q8_0", "Q4_K", "Q6_K", "Q8_0"), "UD-Q8_K_XL": ("Q8_0", "Q8_0", "Q8_0", "Q8_0", "F16")}
REFUSED = {"IQ4_NL": ("IQ4_NL", "IQ4_NL", "Q3_K", "Q3_K", "Q8_0"), "F16": ("F16", "F16", "F16", "F16", "F16"),
           "Q3_K": ("Q5_0", "Q5_0", "Q3_K", "Q3_K", "Q8_0")}
# (the attention norm's weights by q's type: q and k of ~1.5)
NORM = {"Q5_0": 0.3, "Q5_1": 0.3, "Q8_0": 0.04, "Q4_0": 1.0, "Q4_1": 0.5, "IQ4_NL": 1.0, "F16": 1.0}


def _file(types: tuple[str, ...]) -> GGUFFile:
    qk, v, o0, o1, head = types
    return GGUFFile(random_gguf(gpt_oss_gguf(), types={
        r"attn_[qk]\.weight": qk, r"attn_v\.weight": v, r"^blk\.1\.attn_output\.weight": o1, r"attn_output\.weight": o0,
        r"^output\.weight": head}, fill=r"^blk\.[01]\.(attn_|post_attention_norm)|^output", around={"attn_norm": NORM[qk], "norm": 1.0}))


@pytest.mark.parametrize("name", REFUSED)
def test_gpt_oss_types_refused(name: str) -> None:
    """Types whose tiles do not hold the biases, before anything is packed (host only)."""
    with pytest.raises(NotImplementedError, match=rf"attn_\w+\.weight: no tiles of type {name}"):
        GptOssImage(_file(REFUSED[name]), layers=[0, 1], vocab=VOCAB)


@pytest.mark.parametrize("name", ["gate", "up", "down"])
def test_gpt_oss_experts_refused(name: str) -> None:
    """Experts of another type than MXFP4 (host only)."""
    g = GGUFFile(random_gguf(gpt_oss_gguf(), types={rf"ffn_{name}_exps\.weight": "Q4_0"}, fill="^$"))
    with pytest.raises(NotImplementedError, match=rf"ffn_{name}_exps\.weight: experts of type Q4_0"):
        GptOssImage(g, layers=[0], vocab=VOCAB)


@pytest.mark.parametrize("name", FILES)
def test_gpt_oss_types(name: str) -> None:
    """Each token's logits (decode) and its residual after the two layers (prefill)."""
    g = _file(FILES[name])
    cfg, n = GptOssConfig.from_gguf(g), 300
    x = np.random.default_rng(1).standard_normal((n, cfg.hidden_size)).astype(np.float32)
    want = {}
    for q8 in (False, True):
        h = x
        for L in (0, 1):
            h = ref.layer(g, L, h, cfg=cfg, positions=np.arange(n), q8=q8)["l_out"]
        want[q8] = h, ref.head_logits(g, h, cfg=cfg, rows=np.arange(VOCAB), q8=q8)[1]
    ov = GptOssOverlay(g, layers=[0, 1], vocab=VOCAB, max_positions=1024)
    ov.load()
    got: list[np.ndarray] = []
    while len(got) < 40:
        S = min(STEPS[len(got) % len(STEPS)], 40 - len(got))
        got += list(np.asarray(ov.step(x[len(got):len(got) + S], len(got)), np.float32).copy())
    pf = sized(GptOssPrefill, (512,))(ov).compile().bind()
    pf.run(x, 0, 512)
    rows = pf.hidden(0, n)[:, :cfg.hidden_size]
    (h, lg), (h8, lg8) = want[False], want[True]
    dec, dec8 = ([rel(a, b) for a, b in zip(z, lg[:40], strict=True)] for z in (got, lg8[:40]))
    pre, pre8 = ([rel(a, b) for a, b in zip(z, h, strict=True)] for z in (rows, h8))
    print(f"{name}: {ov.op.paged}; decode: median {np.median(dec):.4f}, max {np.max(dec):.4f} (llama.cpp's activations "
          f"{np.median(dec8):.4f}, {np.max(dec8):.4f}); prefill: {np.median(pre):.4f}, {np.max(pre):.4f} "
          f"({np.median(pre8):.4f}, {np.max(pre8):.4f})")
    # (the prefill's operands are single bfp16 blocks: about twice llama.cpp's rounding; the attention of random q and k is
    # flat, which adds up more of it than a model's)
    assert np.median(dec) < np.median(dec8) and np.median(pre) < 2.3 * np.median(pre8)
