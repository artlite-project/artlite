"""MOSS-Image's text encoder (models.moss_image.text_encoder): the official prompt ids (the chat template with thinking
enabled, the pipeline's tokenizer, the right truncation) and, on the NPU (slow: the checkpoint's Qwen3.5-9B as bfp16
tiles, 7.9 GB; a Qwen3.5-9B Q4_K_M GGUF's weights), the rows of the study's prompts against llama.cpp's (``result_norm``
of the checkpoint written as a BF16 GGUF: ``goldens.paro.PseudoGguf``, its fp32 accumulation closer to exact arithmetic
than the official bf16 encoder's 1.1-1.9%), a prompt's rows whatever it is encoded with, the rows kept for a prompt
seen again."""

import gigatoken
import numpy as np
import pytest

from artlite.hf_model import HfModel
from artlite.model_config import moss_image_dir, qwen_gguf
from models.moss_image.text_encoder import MAX_SEQUENCE_LENGTH, TextEncoder, prompt_ids
from models.templating import file_template
from models.tokenizer import BpeTokenizer

from ..common import essays
from ..goldens.paro import PseudoGguf
from ..goldens.text import golden
from ..model_files import require

PROMPTS = {  # (the precision study's: Chinese handwriting, an English title, a tag list, the empty negative prompt)
    "fridge": "A wide view of a refrigerator beside a kitchen counter with a fruit bowl. A small sticky note on the "
              "refrigerator door is handwritten in Chinese:“\n记得买牛奶和鸡蛋！\n牛奶两盒，鸡蛋一打。\n顺便带一袋面包。”",
    "poster": "A vintage travel poster with the bold title \"VISIT MARS\" at the top, a red desert landscape with two "
              "small moons in a dusty orange sky, a lone astronaut walking toward a domed colony, flat illustration style.",
    "portrait": "best quality, highres, 1girl, silver hair, blue eyes, school uniform, cherry blossoms, wind, looking at "
                "viewer, soft lighting",
    "neg": "",
}
OFFICIAL = {  # (the official pipeline's ids: encode_prompt's tokenizer, transformers 5.24)
    "neg": [248045, 846, 198, 248046, 198, 248045, 74455, 198, 248068, 198],
    "portrait": [248045, 846, 198, 15395, 4131, 11, 1496, 408, 11, 220, 16, 27620, 11, 14527, 6655, 11, 6105, 6213, 11,
                 2812, 13398, 11, 39531, 48050, 6724, 11, 9662, 11, 3221, 506, 24890, 11, 8153, 17188, 248046, 198,
                 248045, 74455, 198, 248068, 198],
}


def test_prompt_ids() -> None:
    """The official ids of two prompts; any prompt's as the checkpoint's tokenizer.json encodes its chat template,
    cut at max_length (a 4096-token one too)."""
    path = f"{moss_image_dir()}/text_encoder"
    require(path)
    hf = HfModel(path)
    tok, template = BpeTokenizer(hf), file_template(hf)
    for name, ids in OFFICIAL.items():
        assert prompt_ids(tok, template, PROMPTS[name], MAX_SEQUENCE_LENGTH) == ids, name
    with open(f"{moss_image_dir()}/tokenizer/tokenizer.json", "rb") as f:
        ref = gigatoken.Tokenizer.from_json(f.read())
    long = essays()[:30_000]
    for prompt, n in [(PROMPTS["fridge"], 4096), (PROMPTS["poster"], 20), (long, 4096), (long, 17)]:
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        want = ref.encode(text).tolist()[:n]
        assert prompt_ids(tok, template, prompt, n) == want and len(want) == min(n, len(ref.encode(text)))


@pytest.fixture(scope="module")
def encoder() -> TextEncoder:
    path = moss_image_dir()
    require(f"{path}/text_encoder")
    return TextEncoder(path)


def check_rows(encoder: TextEncoder, rows: list[np.ndarray], *, rel: float, median: float, worst: float) -> None:
    """The rows of ``PROMPTS`` (in order) against llama.cpp's: relative L2 error <= rel, the median row's cosine >=
    median, every row's >= worst."""
    pg = PseudoGguf(f"{moss_image_dir()}/text_encoder", bf16=True)
    for name, got in zip(PROMPTS, rows, strict=True):
        ids = encoder.ids(PROMPTS[name])
        want = np.asarray(golden(pg, ids, layers=("g",), names="result_norm")["result_norm"],
                          np.float32).reshape(len(ids), -1)
        assert got.shape == want.shape, name
        cos = (got * want).sum(1) / np.linalg.norm(got, axis=1) / np.linalg.norm(want, axis=1)
        e = float(np.linalg.norm(got - want) / np.linalg.norm(want))
        print(f"{name}: rel-L2 {e:.4f}, row cosines median {np.median(cos):.5f} min {cos.min():.4f}")
        assert e <= rel and np.median(cos) >= median and cos.min() >= worst, name


@pytest.mark.slow
def test_gguf_weights() -> None:
    """The encoder on a Qwen3.5-9B Q4_K_M GGUF's weights (no LM head on the NPU), the checkpoint's ids: its rows within
    the quantization's error (13.8-26.7% from llama.cpp's BF16 rows, the median row's cosine 0.971-0.994; its images
    within the official's)."""
    path, weights = moss_image_dir(), qwen_gguf("Q4_K_M", "9B")
    require(f"{path}/text_encoder", weights)
    enc = TextEncoder(path, weights=weights)
    assert not enc.model.generates and enc.npu.overlay.image.nbytes < 4.5e9
    check_rows(enc, enc(list(PROMPTS.values())), rel=0.3, median=0.96, worst=0.9)


@pytest.mark.slow
def test_rows(encoder: TextEncoder) -> None:
    """The rows against llama.cpp's: relative L2 error <= 7% (the NPU's bfp16 weights and operands: 3.3-6.2%; the
    official's own 1.1-1.9%), the median row's cosine >= 0.998 (0.9985-0.9996) and every row's >= 0.97 (the worst ones
    are the template's tail, ``<|im_start|>assistant\\n<think>\\n``: 0.981-0.997); a prompt's rows the same bit for bit
    in a call with others as alone, a prompt seen again from the kept rows."""
    names = list(PROMPTS)
    together = encoder([PROMPTS[n] for n in names])
    check_rows(encoder, together, rel=0.07, median=0.998, worst=0.97)
    encoder._rows.clear()
    for name, rows in zip(names, together, strict=True):
        (alone,) = encoder([PROMPTS[name]])
        assert np.array_equal(alone, rows), name
    again = encoder([PROMPTS["neg"], PROMPTS["poster"]])
    assert again[0] is encoder._rows[tuple(encoder.ids(""))] and again[1] is encoder([PROMPTS["poster"]])[0]


def test_other_weights() -> None:
    """Weights of another network are refused before anything loads."""
    path, other = moss_image_dir(), qwen_gguf("Q4_K_M", "27B")
    require(f"{path}/text_encoder", other)
    with pytest.raises(ValueError, match="not the network"):
        TextEncoder(path, weights=other)
