"""The prefill GEMMs (prefill/gemm.py: GemmQ / GemmQd) on the models' decode images (Llama's ``LlamaImage``,
qwen35's ``QwenImage``, Gemma 4's ``GemmaImage``: slices of a few layers, read in place): each phase's GEMMs as the
model's prefill plans them, with random bfp16 activations, against the dequantized GGUF rows: input projections at
their column-slice layout, output projections at d_pitch (K parts: the parts' sum), gate/up's act(gate) up panels.
The files cover the tile formats: Q4_K (tile-major GemmQ), Q5_K / Q6_K (planar GemmQd, 13 / 11 / 12-row tiles), Q4_0 /
Q4_1 (planar at 1024 columns; Gemma's at 512), Q4_1_64 (tile-major: Flint's), P4_128 (tile-major: Qwen3-0.6B-PARO's), P5_128 (planar: Qwen3.8-27B-PARO-int5's, 13-row tiles), Q2_K / Q3_K (word-major planar), BFP16 (tile-major, 8-row tiles of a BF16
file), Q8_0 (super-block units: Occamy's GDN z; vllm-d3's d3-lite: GDN in, attn in, gate/up in half groups, down; Gemma's
16-row copy of the per-layer projection), F32 rows as BFP16 plane pairs (Occamy's GDN alpha: fp32 sums); LFM3's conv layers'
in / out and its qkv with a gate block of one tile (two rows a column). The GEMMs
run in a library program as the prefill's do, paced (``gemm.pacing``) at level 0 and at ``LEVEL``, and as unpaced
twins: their outputs bit-identical. GEMMs whose token chunks come from the chunk's T (``CHUNK_T``) share one device
across T and match their twins of each T bit for bit."""


from collections.abc import Callable

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16

import artlite
from artlite.formats import FORMATS
from artlite.gemm.gemm_q import GemmQOperator
from artlite.gemm.gemm_qd import GemmQdOperator
from artlite.gemm.pacing import PACE, pace_word
from artlite.gguf_model import GGUFFile
from artlite.hf_model import open_weights
from artlite.model_config import (
    checkpoint,
    decision_gguf,
    flint_gguf,
    gemma_gguf,
    gpt_oss_gguf,
    inkling_gguf,
    lfm3_gguf,
    llama_gguf,
    occamy_gguf,
    qwen3_gguf,
    qwen4_gguf,
    qwen_gguf,
    spark_gguf,
    swift_gguf,
)
from artlite.operators import bfp16
from artlite.operators.design import COLS
from artlite.operators.fused import Library
from artlite.operators.fused.design import without_sequences
from artlite.prefill import gemm as PG
from artlite.prefill.chunks import CHUNK_T

from ..common import to_numpy, to_torch
from ..decode.image_checks import pack_rows
from ..model_files import require
from ..numerics import rel_native, to_panels
from ..random_model import random_gguf

LEVEL = 3  # (a paced level: the paced copy of each worker body)

# (model, GGUF quantization, size, layers to pack, the layer and phase tested, tokens)
CASES = [("llama", "Q4_K_M", "1B", (0, 3), 3, "qkv", 64), ("llama", "Q4_K_M", "1B", (0, 3), 3, "gate_up", 256),
         ("llama", "Q4_K_M", "3B", (0, 3), 3, "down", 512), ("llama", "Q4_K_S", "8B", (0,), 0, "gate_up", 256),
         ("llama", "Q5_K_M", "1B", (0, 3), 3, "qkv", 192), ("llama", "Q5_K_M", "1B", (0, 3), 3, "o", 64),
         ("llama", "Q6_K", "1B", (0,), 0, "gate_up", 192), ("llama", "Q6_K", "1B", (0,), 0, "down", 64),
         ("llama", "Q4_0", "1B", (0,), 0, "gate_up", 256),
         ("llama", "Q2_K", "3B", (0,), 0, "down", 64), ("llama", "Q3_K_M", "3B", (0,), 0, "qkv", 64),
         ("llama", "BF16", "1B", (0,), 0, "down", 64), ("llama", "Q4_1", "1B", (0,), 0, "gate_up", 256),
         ("qwen35", "Q4_K_M", "9B", (0, 3, 4), 0, "gdn_in", 64), ("qwen35", "Q4_K_M", "9B", (0, 3, 4), 0, "gdn_out", 64),
         ("qwen35", "Q4_K_M", "9B", (0, 3, 4), 0, "gate_up", 64), ("qwen35", "Q4_K_M", "9B", (0, 3, 4), 4, "down", 256),
         ("qwen35", "Q4_K_M", "9B", (0, 3, 4), 3, "attn_in", 256), ("qwen35", "Q4_K_M", "9B", (0, 3, 4), 3, "attn_out", 64),
         ("qwen35", "Q4_K_M", "27B", (0, 3, 8), 0, "gdn_in", 256), ("qwen35", "Q4_K_M", "27B", (0, 3, 8), 0, "down", 256),
         ("qwen35", "Q4_K_M", "35B-A3B", (0, 3), 0, "gdn_in", 256),
         # gate / up in two formats, "<gate>+<up>" (layer 0 of random weights): two weight streams, over a resident A
         # strip (the 9B's K 4096) and in turns of a K chunk (the 27B's 5120: ``Dataflow.turns``)
         ("qwen35", "Q4_K+Q6_K", "9B", (0,), 0, "gate_up", 256), ("qwen35", "Q3_K+IQ3_XXS", "9B", (0,), 0, "gate_up", 64),
         ("qwen35", "Q4_K+Q6_K", "27B", (0,), 0, "gate_up", 256), ("qwen35", "IQ2_XS+IQ3_S", "27B", (0,), 0, "gate_up", 64),
         ("gemma4", "Q4_0", "E4B", (0, 5), 0, "qkv", 256), ("gemma4", "Q4_0", "E4B", (0, 5), 5, "o", 256),
         ("gemma4", "Q4_0", "E4B", (0, 5), 0, "gate_up", 256), ("gemma4", "Q4_0", "E4B", (0, 5), 0, "down", 288),
         ("gemma4", "Q4_0", "E4B", (0, 5), 0, "gate", 256), ("gemma4", "Q4_0", "E4B", (0, 5), 0, "proj", 256),
         ("gemma4", "Q4_0", "E4B", (0, 5), 0, "gate_up", 1024), ("gemma4", "Q4_0", "E4B", (0, 5), 5, "qkv", 1024),
         ("gemma4", "Q4_0", "E4B", (0, 5), -1, "ple", 256), ("gemma4", "Q4_0+Q8_0", "E4B", (0,), 0, "gate_up", 256),
         ("occamy", "", "", (0, 3), 0, "gdn_in", 256), ("occamy", "", "", (0, 3), 0, "gdn_out", 256),
         ("occamy", "", "", (0, 3), 3, "attn_in", 256),
         ("d3-lite", "", "", (0, 3), 0, "gdn_in", 256), ("d3-lite", "", "", (0, 3), 0, "gate_up", 256),
         ("d3-lite", "", "", (0, 3), 0, "down", 256), ("d3-lite", "", "", (0, 3), 3, "attn_in", 64),
         ("qwen3", "", "embedding-4B", (0, 4), 4, "down", 256), ("qwen3", "", "embedding-4B", (0, 4), 4, "gate_up", 256),
         ("qwen3", "", "embedding-0.6B", (0,), 0, "down", 256),
         ("swift", "", "", (0, 16), 0, "gate_up", 256), ("swift", "", "", (0, 16), 0, "gdn_in", 256),
         ("lfm", "QAD-Q4_0", "", (0, 2), 0, "in", 256), ("lfm", "QAD-Q4_0", "", (0, 2), 0, "out", 256),
         ("lfm", "QAD-Q4_0", "", (0, 2), 2, "qkv", 256), ("lfm", "QAD-Q4_0", "", (0, 2), 0, "gate_up", 256),
         ("lfm", "Q4_K_M", "", (1, 2), 1, "down", 256), ("lfm", "Q8_0", "", (0, 2), 2, "qkv", 256),
         ("lfm", "BF16", "", (0, 2), 0, "in", 256),
         # Spark-X: the gate rows (BFP16, or the F32 gate's BF16 copy) after q, k, v; the 4B's hidden 2560 and the 1.7B's
         # ffn 6656 padded to whole K chunks (3072, 7168); gate / up with GELU's erf form (GemmQ, GemmQd)
         ("spark", "Q4_K_M", "4B", (0, 3), 0, "attn_in", 256), ("spark", "Q4_K_M", "4B", (0, 3), 0, "gate_up", 256),
         ("spark", "Q4_K_M", "4B", (0, 3), 0, "down", 256), ("spark", "Q4_K_M", "1.7B", (0, 3), 3, "down", 1024),
         ("spark", "Q8_0", "4B", (0,), 0, "gate_up", 256), ("spark-bartowski", "Q4_0", "4B", (0,), 0, "gate_up", 256),
         # (the image's regions of half a chunk short, ``SparkImage``'s: their tail tiles' halves; gate / up's
         # Q4_K and Q4_0 blocks in pairs of row tiles: pass pairs)
         ("spark-tails", "Q4_K_M", "4B", (0, 4), 0, "gate_up", 256), ("spark-tails", "Q8_0", "4B", (0,), 0, "gate_up", 256),
         ("spark-bartowski-tails", "Q4_0", "4B", (0,), 0, "gate_up", 256),
         # (16-row Q4_1 tiles: a file of that type alone, random weights)
         ("qwen3-tails", "Q4_1", "embedding-4B", (0,), 0, "gate_up", 256),
         # (gate Q4_K and up Q5_K with GELU's erf form: two weight streams)
         ("spark-bartowski-tails", "Q4_K_M", "4B", (0, 3), 3, "gate_up", 256),
         # (the Qwen3-4B family's and Kev-4B's half regions: "-halves" a readout model's image (every tail tile read for
         # its first half), "-tails" a decoding model's (gate / up in pass pairs); qkv's Q4_K and planar Q6_K, gdn_in's
         # planar Q8_0)
         ("qwen3-halves", "", "embedding-4B", (0, 4), 0, "qkv", 256),
         ("qwen3-halves", "", "embedding-4B", (0, 4), 4, "gate_up", 1024),
         ("qwen3-tails", "", "embedding-4B", (0, 4), 4, "gate_up", 256),
         ("kev-halves", "", "", (0, 3), 0, "gdn_in", 256), ("kev-tails", "", "", (0, 3), 0, "gate_up", 1024),
         # (down half a chunk short in one K group: MiniCPM-V 1B's and d3-lite's ffn 3584, unpaired; gate / up's rows
         # of 3584)
         ("qwen35-halves", "Q4_K_M", "1B", (0, 3), 0, "down", 256), ("qwen35-halves", "Q4_K_M", "1B", (0, 3), 0, "gate_up", 256),
         ("d3-lite-halves", "", "", (0, 3), 0, "gate_up", 256),
         # Flint's official file: Q4_1_64 (tile-major, the compact header); o's K 4096, down's 6144
         ("flint", "int4", "", (0, 2), 0, "qkv", 256), ("flint", "int4", "", (0, 2), 0, "o", 256),
         ("flint", "int4", "", (0, 2), 0, "gate_up", 256), ("flint", "int4", "", (0, 2), 0, "down", 256),
         # P4_128 (a PARO checkpoint's linears: tile-major GemmQ, the K of each group in its rotation's storage order)
         ("qwen3-paro", "P4_128", "0.6B", (0, 3), 0, "q", 64), ("qwen3-paro", "P4_128", "0.6B", (0, 3), 3, "gate", 256),
         ("qwen3-paro", "P4_128", "0.6B", (0, 3), 0, "down", 256), ("qwen3-paro", "P4_128", "0.6B", (0, 3), 3, "o", 64),
         # P5_128 (int5: GemmQd, Q5_K's dequant; 13-row tiles of a qwen35 image): Qwen3.8-27B-PARO-int5's
         ("qwen35-paro5", "P5_128", "27B", (0, 3), 0, "gin_q", 256), ("qwen35-paro5", "P5_128", "27B", (0, 3), 0, "gdn_out", 256),
         ("qwen35-paro5", "P5_128", "27B", (0, 3), 0, "gate", 128), ("qwen35-paro5", "P5_128", "27B", (0, 3), 3, "down", 256),
         # Inkling 2 Mini (``decode.image.Region.qt``: the hidden 2304, a quarter tail shared by groups of 4 row tiles):
         # q (Q8_0 q, gate, r: passes of a group, r's partial last group; the sink's F32 rows as BFP16 planes), a full
         # layer's k (the tap deltas' planes), a controller's down half (planes: fp32 panels of one pass of 16 rows,
         # ``plan_phase``'s ``panels``), o (K 3072); the blocks of a few planes in passes of 32 rows (``short``; the
         # router: tests/moe/test_prefill.py); q past
         # 256 tokens as a whole chunk's: passes of two tail groups (``two_groups``: q and gate as one block, r a GEMM
         # of its own)
         ("inkling", "UD-Q4_K_XL", "", (0, 5, 11), 0, "q", 256), ("inkling", "UD-Q4_K_XL", "", (0, 5, 11), 5, "k", 256),
         ("inkling", "UD-Q4_K_XL", "", (0, 5, 11), 11, "dqa", 256), ("inkling", "UD-Q4_K_XL", "", (0, 5, 11), 11, "dqa", 1024),
         ("inkling", "UD-Q4_K_XL", "", (0, 5, 11), 0, "o", 256),
         ("inkling", "UD-Q4_K_XL", "", (0, 5, 11), 0, "q", 1024),
         # gpt-oss (hidden 2880 padded to 3072: the panels ones past it, the rows' biases in the weights' columns there,
         # ``decode.image.Block.digits``): q, k Q5_0 with v Q8_0 or Q5_0; o (Q4_K, K 4096) without
         ("gpt-oss", "Q4_K_M", "", (0, 3), 0, "qkv", 256), ("gpt-oss", "Q4_K_M", "", (0, 3), 3, "qkv", 64),
         ("gpt-oss", "Q4_K_M", "", (0, 3), 0, "o", 256)]

_images: dict[tuple, tuple] = {}


def _mixed(model: str, formats: str) -> str:
    """The file ``model`` with random gate and up weights in layer 0, in the formats "<gate>+<up>"."""
    gate, up = formats.split("+")
    return random_gguf(model, fill=r"^blk\.0\.ffn_(gate|up)\.",
                       types={r"^blk\.0\.ffn_gate\.": gate, r"^blk\.0\.ffn_up\.": up})


def _all(model: str, fmt: str) -> str:
    """The file ``model`` with every weight matrix of the format ``fmt``, layer 0's random."""
    names = r"\.(ffn|attn)_(gate|up|down|q|k|v|output)\.weight|^(token_embd|output)\.weight"
    return random_gguf(model, fill=r"^blk\.0\.", types={names: fmt})


def _base(model: str) -> str:
    """A case's model without its layout suffix ("-tails": half regions and the image's pairs; "-halves": without
    pairs)."""
    return model.removesuffix("-tails").removesuffix("-halves")


def _image(model: str, quant: str, size: str, layers: tuple[int, ...]) -> tuple[GGUFFile, object, np.ndarray]:
    """The model's image of the layers (a truncated vocabulary), packed; its half regions as the suffix says (none
    without one: padded to whole chunks)."""
    base = _base(model)
    mixed = "+" in quant
    path = {"llama": lambda: llama_gguf(quant, size),
            "qwen35": lambda: _mixed(qwen_gguf("Q4_K_M", size), quant) if mixed else qwen_gguf(quant, size),
            "gemma4": lambda: _mixed(gemma_gguf("Q4_0"), quant) if mixed else gemma_gguf(quant), "occamy": occamy_gguf,
            "d3-lite": decision_gguf, "swift": swift_gguf, "kev": lambda: decision_gguf("kev"), "lfm": lambda: lfm3_gguf(quant),
            "qwen3": lambda: _all(qwen3_gguf(size), quant) if quant else qwen3_gguf(size),
            "spark": lambda: spark_gguf(size, quant), "spark-bartowski": lambda: spark_gguf(size, quant, "bartowski"),
            "flint": lambda: flint_gguf(quant), "qwen3-paro": lambda: checkpoint("qwen3-0.6B-paro"),
            "inkling": lambda: inkling_gguf(quant), "qwen4": qwen4_gguf, "gpt-oss": gpt_oss_gguf,
            "qwen35-paro5": lambda: checkpoint("qwen3.8-27B-paro-int5")}[base]()
    require(path)
    key = (path, layers, model)
    if key not in _images:
        _images.clear()
        g = open_weights(path)
        layout = {"tails": model != base}

        def padded(module: object, cls: type) -> Callable[..., object]:
            """(the image of ``cls``; without half regions unless the case has them: the module's ``TAILS`` empty)"""
            def Image(g: GGUFFile, *, layers: list[int], vocab: int, tails: bool, **kw: bool) -> object:
                with pytest.MonkeyPatch.context() as mp:
                    if not tails:
                        mp.setattr(module, "TAILS", frozenset())
                    return cls(g, layers=layers, vocab=vocab, **kw)
            return Image

        if base in ("llama", "qwen3", "qwen3-paro"):
            from models.llama import image as LI
            Image = padded(LI, LI.LlamaImage)
        elif base in ("qwen35", "qwen4", "occamy", "d3-lite", "swift", "kev", "qwen35-paro5"):
            from models.qwen35 import image as QI
            Image = padded(QI, QI.QwenImage)
        elif base == "lfm":
            from models.lfm.image import LfmImage as Image
        elif base.startswith("spark"):
            from models.spark import image as SI
            Image = padded(SI, SI.SparkImage)
        elif base == "flint":
            from models.flint.image import FlintImage as Image
        elif base == "gpt-oss":
            from models.gpt_oss.image import GptOssImage as Image
        elif base == "inkling":
            from models.inkling2.image import InklingImage

            def Image(g: GGUFFile, *, layers: list[int], vocab: int) -> object:
                from artlite.model_config import InklingConfig
                return InklingImage(g, InklingConfig.from_gguf(g), layers=layers, vocab=vocab)
        else:
            from models.gemma4.image import GemmaImage as Image
        if base in ("llama", "qwen3", "qwen3-paro", "qwen35", "qwen4", "occamy", "d3-lite", "swift", "kev"):
            layout["pairs"] = model.endswith("-tails")
        elif not base.startswith("spark"):
            layout = {}
        img = Image(g, layers=list(layers), vocab=COLS * 64, **layout)
        W = np.zeros(img.nbytes, np.uint8)
        img.pack(W)
        _images[key] = (g, img, W)
    return _images[key]


def _plan(model: str, img: object, region: object, T: int) -> PG.PhasePlan:
    """The phase's GEMMs with the model's prefill options (Gemma: GELU, down in K parts)."""
    pitch = PG.d_pitch(img, T) if region.name in PG.OUT else 0
    if model == "gemma4":
        from models.gemma4.prefill import plan_gemm
    elif _base(model) in ("llama", "qwen3", "qwen3-paro"):
        from models.llama.prefill import plan_gemm
    elif model == "lfm":
        from models.lfm.prefill import plan_gemm
    elif model.startswith("spark"):
        from models.spark.prefill import plan_gemm
    else:
        ink = model == "inkling" and region.name not in PG.OUT
        return PG.plan_phase(img, region, T, pitch=pitch, short=ink, two_groups=ink and region.name == "q" and T > 256,
                             panels=ink and region.name[0] == "d")
    return plan_gemm(img, region, T, pitch=pitch)


def _tensor(img: object, name: str) -> object:
    """The image's tensor (Gemma's Q8_0 copy of the per-layer projection: made again, a packed image has dropped it)."""
    t = img.tensor(name)
    if not t.raw.size:
        img._ple()
        t = img.tensor(name)
    return t


def _rows(img: object, tensors: tuple[str, ...], rows: np.ndarray, K: int = 0) -> torch.Tensor:
    """Dequantized rows of the stacked tensors as the image holds them (Llama's Q / K rows in rotate-half order, Gemma's
    proj in its slotted copy; K: zero columns past the tensors' up to K, a K padded to whole chunks)."""
    w = torch.cat([torch.from_numpy(_tensor(img, t).dequantize()).reshape(img.tensor(t).rows, -1) for t in tensors])
    w = w[torch.from_numpy(rows)]
    return torch.nn.functional.pad(w, (0, max(K - w.shape[1], 0)))


def _biases(img: object, tensors: tuple[str, ...], rows: np.ndarray) -> torch.Tensor | float:
    """The biases of rows of the stacked tensors that the image holds in the weights' padding columns (none: 0)."""
    names = img.digits(tensors)
    return torch.from_numpy(np.concatenate([img.digit_vector(n) for n in names])[rows]) if names else 0.0


def _twin(op: object) -> object:
    """The operator unpaced (its constructor's arguments, pace None)."""
    args, kwargs = op._ctor
    return type(op)(*args, **{**kwargs, "pace": None})


def _run(lib: Library, op: object, A: torch.Tensor, W: np.ndarray, w_off: int, a_off: int = 0,
         C: torch.Tensor | None = None) -> torch.Tensor:
    """One GEMM of the library: A (op.M, K) as panels from element a_off on (a K part's columns), the W argument from
    the image (zeros outside it), C (bf16 (M, N); default zeros: the columns another GEMM of the phase writes; given:
    the phase's output so far, at least op.M rows, which this one's writes overwrite)."""
    dev = artlite.Device()
    w = np.zeros(op.w_bytes, np.uint8)
    a, b = max(w_off, 0), min(w_off + op.w_bytes, W.size)
    w[a - w_off:b - w_off] = W[a:b]
    init = to_numpy(C) if C is not None else np.zeros((op.M * op.N * 9 // 16,) if op.silu else (op.M, op.N), bfloat16)
    out = artlite.from_numpy(init, dev)
    pan = to_panels(to_numpy(A))
    bufs = [artlite.from_numpy(np.concatenate([pan[a_off:], np.zeros(a_off, bfloat16)]), dev),
            artlite.from_numpy(w.view(bfloat16), dev), out]
    lib.run(lib.items([(op, "A", "W", "C")], dict(zip("AWC", (x._raw for x in bufs)))), bufs=[x._raw for x in bufs])
    out.sync_from_device()
    c = out.numpy()
    return to_torch(bfp16.from_panels(c, op.M, op.N) if op.silu else c.copy())


def _tol(K: int) -> float:
    """C rounded to bf16 after each 64-k tile: ~2^-9 sqrt(K / 64); the weights dequantized to bfp16 panels: a floor
    whatever K (Q4_K: ~1.1% at K = 1024, MiniCPM-V's input projections), the bound's at K = 2048."""
    return 1.35 * 2 ** -9 * (max(K, 2048) / 64) ** 0.5


@pytest.mark.parametrize(("model", "quant", "size", "layers", "layer", "phase", "T"), CASES,
                         ids=[f"{m}-{s}-{q}-L{L}-{p}-T{T}" for m, q, s, _, L, p, T in CASES])
def test_prefill_gemm(model: str, quant: str, size: str, layers: tuple[int, ...], layer: int, phase: str,
                      T: int) -> None:
    _, img, W = _image(model, quant, size, layers)
    cfg = img.cfg
    region = img.region(layer, phase)
    pp = _plan(model, img, region, T)
    ops = list(dict.fromkeys(gm.op for gm in pp.gemms))
    twins = {id(op): _twin(op) for op in ops}
    lib = Library("t_prefill_gemm", [*ops, *twins.values()]).compile().load()
    M, K = max(gm.op.M for gm in pp.gemms), region.K_in  # (GemmQd pads the tokens to whole passes)
    A = (torch.randn(M, K, generator=torch.Generator().manual_seed(T + K)) * 0.5).bfloat16()
    if any(img.digits(b.tensors) for b in region.blocks):  # (the panels of a padded hidden size)
        A[:, cfg.hidden_size:] = 1
    Aq = to_torch(bfp16.from_panels(to_panels(to_numpy(A)), M, K))  # (the GEMM's operand values)

    def outputs(level: int | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """C (T rows, fp32) and an input projection's whole bf16 output Cb: paced at ``level`` (None: the twins)."""
        lib.set_params({PACE: pace_word({op.pace: level or 0 for op in ops})})
        run = (lambda op: twins[id(op)]) if level is None else (lambda op: op)
        if pp.layout is not None:  # (an input projection's GEMMs write one output in turn, as the prefill's: M rows)
            Cb = torch.zeros((M, pp.gemms[0].op.N), dtype=torch.bfloat16)
            for gm in pp.gemms:
                Cb = _run(lib, run(gm.op), A[:gm.op.M], W, gm.w_off, gm.a_off, Cb)
            return Cb[:T].float(), Cb
        Cs: list[torch.Tensor | None] = [None] * pp.parts
        for gm in pp.gemms:  # (the GEMMs of a part write disjoint columns)
            C = _run(lib, run(gm.op), A[:gm.op.M], W, gm.w_off, gm.a_off)[:T].float()
            Cs[gm.part] = C if Cs[gm.part] is None else Cs[gm.part] + C
        return sum(Cs), None

    variants = {level: outputs(level) for level in (0, None, LEVEL)}
    C, Cb = variants[0]
    if model != _base(model):  # (the padded image's GEMMs on A's columns and zeros: bit for bit, the k-tiles less
        # exact zeros)
        _, pimg, PW = _image(_base(model), quant, size, layers)
        ppp = _plan(model, pimg, pimg.region(layer, phase), T)
        pops = list(dict.fromkeys(gm.op for gm in ppp.gemms))
        plib = Library("t_prefill_gemm_pad", [*pops, *map(_twin, pops)]).compile().load()
        Ap = torch.nn.functional.pad(A, (0, pimg.region(layer, phase).K - K))
        if ppp.layout is not None:  # (the blocks' valid rows: a pass's rows past its block read other tiles)
            assert ppp.layout == pp.layout
            Pb = torch.zeros((M, ppp.gemms[0].op.N), dtype=torch.bfloat16)
            for gm in ppp.gemms:
                Pb = _run(plib, gm.op, Ap[:gm.op.M], PW, gm.w_off, gm.a_off, Pb)
            cols = np.concatenate([pp.layout.pitch * c + pp.layout.off[b.name] + np.arange(int((b.rows[c] >= 0).sum()))
                                   for b in region.blocks for c in range(COLS)])
            assert torch.equal(Pb[:T, cols].view(torch.int16), Cb[:T, cols].view(torch.int16)), "the padded image's"
        else:
            P = sum(_run(plib, gm.op, Ap[:gm.op.M], PW, gm.w_off, gm.a_off)[:T].float() for gm in ppp.gemms)
            n = C.shape[1]  # (gate / up's rows: down's K, a half region's of fewer columns; the padded image's zero past)
            assert torch.equal(P[:, :n].view(torch.int32), C.view(torch.int32)), "the padded image's output"
            assert not P[:, n:].any()
        _image(model, quant, size, layers)

    def agree(f: object) -> None:
        """The values checked (``f(C, Cb)``) bit-identical in every variant (as bits: fp32 halves can be NaN)."""
        def bits(x: torch.Tensor) -> torch.Tensor:
            return x.contiguous().view(torch.int16 if x.element_size() == 2 else torch.int32)

        ref = bits(f(C, Cb))
        for level, out in variants.items():
            assert torch.equal(bits(f(*out)), ref), f"{'unpaced' if level is None else f'paced at {level}'} != level 0"

    if phase == "gate_up":
        (b,) = region.blocks
        ffn = cfg.intermediate_size // COLS
        idx = np.concatenate([ffn * c + np.arange(ffn) for c in range(COLS)])
        gt, up = (_rows(img, (t,), idx, K) for t in b.tensors)
        y_g, y_u = Aq[:T] @ gt.T, Aq[:T] @ up.T
        act = (lambda y: torch.nn.functional.gelu(y, approximate="tanh")) if model == "gemma4" else \
            torch.nn.functional.gelu if model.startswith("spark") else torch.nn.functional.silu
        want = act(y_g.bfloat16().float()) * y_u
        assert rel_native(C[:, idx], want) < 3.5e-2  # (and the bfp16 C panels)
        agree(lambda C, Cb: C[:, idx])
        return
    if phase in PG.OUT:
        (b,) = region.blocks
        cols = np.concatenate([PG.d_pitch(img, T) * c + np.flatnonzero(b.rows[c] >= 0) for c in range(COLS)])
        rows = np.concatenate([b.rows[c][b.rows[c] >= 0] for c in range(COLS)])
        want = Aq[:T] @ _rows(img, b.tensors, rows, K).T
        assert rel_native(C[:, cols], want) < _tol(K)
        agree(lambda C, Cb: C[:, cols])
        return
    lay = pp.layout

    def pair_rows(Cb: torch.Tensor, o: int, n: int) -> torch.Tensor:
        """The first T tokens' n units from column o on (panels: [T / 8][column][token 8][n])."""
        if not ops[0].c_panels:
            return Cb[:T, o:o + n]
        return Cb[:T].reshape(T // 8, COLS, 8, n)[:, o // n].reshape(T, n)

    for b in region.blocks:
        for c in range(COLS):
            rows = b.rows[c][b.rows[c] >= 0]
            o = lay.pitch * c + lay.off[b.name]
            if b.pairs:  # (fp32 sums of the planes: the F32 rows times the norm's w / bf16(w), as the image packs them;
                # Inkling's normed image: the F32 rows)
                got = pair_rows(Cb, o, rows.size).contiguous().view(torch.float32).float()
                ratio = 1 if model == "inkling" else _ratio(img, region)[None]
                want = Aq[:T] @ (_rows(img, b.tensors, rows[0::2] // 2) * ratio).T
                assert rel_native(got, want) < 5e-5, (b.name, c, rel_native(got, want))  # (hi + lo: ~2^-16 of a row)
                agree(lambda C, Cb, o=o, n=rows.size: pair_rows(Cb, o, n))
                continue
            got = C[:, o + np.arange(rows.size)]
            want = Aq[:T] @ _rows(img, b.tensors, rows, K).T + _biases(img, b.tensors, rows)
            assert rel_native(got, want) < _tol(K), (b.name, c)
            agree(lambda C, Cb, o=o, n=rows.size: C[:, o:o + n])


def _ratio(img: object, region: object) -> torch.Tensor:
    """The norm weight's w / bf16(w) of a region's input (the factor F32 rows are packed with: ``QwenImage.pack``)."""
    w = torch.from_numpy(img.gguf.tensor(f"blk.{region.layer}.attn_norm.weight").dequantize()).reshape(-1)
    bw = w.bfloat16().float()
    return torch.where(bw != 0, w / torch.where(bw != 0, bw, 1), 1)


# (format, tiles per pass): super-block unit formats in passes no test file holds (IQ3_S and IQ4 outside gate / up, IQ2;
# NVFP4: random blocks, every scale byte; MXFP4; Q2_0: word-major planar, Qwen4-35B-A3B-GSQ-RCO's experts only; Q5_0, Q5_1:
# Q5_K's planar path with their own header kernel; Q4_1: 14-row tiles, planar), and Q5_K's and P5_128's dequant at 64 and at 96 rows of the MMUL
UNIT = [("IQ3_S", 6), ("IQ4_NL", 8), ("IQ4_XS", 4), ("IQ2_XXS", 6), ("IQ2_XS", 3), ("IQ2_S", 6), ("IQ1_S", 4),
        ("IQ1_M", 3), ("NVFP4", 8), ("NVFP4", 3), ("Q2_0", 3), ("Q5_K", 4), ("Q5_K", 7), ("P5_128", 4),
        ("MXFP4", 4), ("MXFP4", 3), ("Q5_0", 4), ("Q5_0", 7), ("Q5_1", 4), ("Q5_1", 7), ("Q4_1", 4)]


@pytest.mark.parametrize(("fmt", "tiles"), UNIT, ids=[f"{f}-t{t}" for f, t in UNIT])
def test_unit_gemm(fmt: str, tiles: int) -> None:
    """GemmQd on tiles of random GGUF blocks (super-block units, Q5_K's planes; P5_128: a random PARO linear), packed C of
    two passes per column, K of two chunks, 3 and 2 MAC rows, against the product of the dequantized weights."""
    from ..tensors import random_tensor
    from ..test_paro import random_paro

    S, kc, K, T, passes = 9280, 1024, 2048, 192, 2
    R = FORMATS[fmt].rows(S, kc // 256)
    n_rt, w = passes * tiles, tiles * R + tiles * R % 2
    paro = fmt == "P5_128"
    t = random_paro(K, COLS * n_rt * R, bits=5, seed=7)[0] if paro else random_tensor(fmt, COLS * n_rt * R, K, 7)
    src = t.blocks() if paro else t
    W = np.concatenate([pack_rows([src], np.arange(c * n_rt * R, (c + 1) * n_rt * R), fmt, R, S, K // kc, kc=kc).reshape(-1)
                        for c in range(COLS)])
    pitch = passes * w

    def gemm(mac_rows: int) -> GemmQdOperator:
        return GemmQdOperator(fmt=fmt, rows=R, M=T, K=K, N=COLS * pitch, tile_bytes=S, col_bytes=n_rt * (K // kc) * S,
                              passes=passes, out_cols=[[c * pitch + w * p for p in range(passes)] for c in range(COLS)],
                              kc=kc, kc_group=K // kc, tiles=tiles, c_pack=True, region_rt=n_rt,
                              blocks=((0, passes),), mac_rows=mac_rows)

    ops = [gemm(3), gemm(2)]  # (a library holds two designs at least)
    lib = Library("t_unit_gemm", ops).compile().load()
    A = (torch.randn(max(op.M for op in ops), K, generator=torch.Generator().manual_seed(1)) * 0.5).bfloat16()  # (padded M)
    Aq = to_torch(bfp16.from_panels(to_panels(to_numpy(A)), A.shape[0], K))
    want = Aq[:T] @ torch.from_numpy(t.dequantize()).T
    for op in ops:
        C = _run(lib, op, A, W, -op.w_skip)[:T].float()
        cols = np.concatenate([c * pitch + w * p + np.arange(tiles * R) for c in range(COLS) for p in range(op.passes)])
        rows = np.concatenate([c * n_rt * R + np.arange(op.passes * tiles * R) for c in range(COLS)])
        assert rel_native(C[:, cols], want[:, rows]) < _tol(K), (op.passes, rel_native(C[:, cols], want[:, rows]))


def test_gate_up_pair_tails() -> None:
    """A PARO Gemma's gate and up (K 2560 of tiles of 1024 columns, their row tiles in pairs sharing the tail tile,
    ``Block.pt``): ``plan_gate_up_pair``'s GEMMs of the pairs' even and odd row tiles (``GemmSpec.ptail_part``) into GU
    as [gate | up] halves of bf16 panels of 64: every row of both against the dequantized rows (the operand's
    values)."""
    path = checkpoint("gemma-4-E4B-paro")
    require(path)
    from models.gemma4.image import GemmaImage

    g = open_weights(path)
    img = GemmaImage(g, layers=[0], vocab=COLS * 64)
    W = np.zeros(img.nbytes, np.uint8)
    img.pack(W)
    gate, up = img.region(0, "gate"), img.region(0, "up")
    assert gate.blocks[0].pt
    T, K, ffn = 256, gate.K_in, img.cfg.intermediate_size
    pp = PG.plan_gate_up_pair(img, gate, up, T, {})
    ops = list(dict.fromkeys(gm.op for gm in pp.gemms))
    assert len(pp.gemms) == 4
    lib = Library("t_gate_up_pairs", ops).compile().load()
    A = (torch.randn(T, K, generator=torch.Generator().manual_seed(5)) * 0.5).bfloat16()
    Aq = to_torch(bfp16.from_panels(to_panels(to_numpy(A)), T, K))
    GU = torch.zeros((T * 2 * ffn,), dtype=torch.bfloat16)
    for gm in pp.gemms:
        dev = artlite.Device()
        w = np.zeros(gm.op.w_bytes, np.uint8)
        a, b = max(gm.w_off, 0), min(gm.w_off + gm.op.w_bytes, W.size)
        w[a - gm.w_off:b - gm.w_off] = W[a:b]
        bufs = [artlite.from_numpy(to_panels(to_numpy(A)), dev), artlite.from_numpy(w.view(bfloat16), dev),
                artlite.from_numpy(to_numpy(GU), dev)]
        lib.run(lib.items([(gm.op, "A", "W", "C")], dict(zip("AWC", (x._raw for x in bufs)))), bufs=[x._raw for x in bufs])
        bufs[2].sync_from_device()
        GU = to_torch(bufs[2].numpy().copy())
    got = GU.view(T // 8, 2, ffn // 8, 8, 8).permute(1, 0, 3, 2, 4).reshape(2, T, ffn).float()  # ([gate | up][t][row])
    for i, r in enumerate((gate, up)):
        want = Aq @ _rows(img, r.blocks[0].tensors, np.arange(ffn), K).T
        err = rel_native(got[i], want)
        print(r.name, f"{err:.2e}")
        assert err < _tol(K), (r.name, err)


def test_gate_up_dual() -> None:
    """The same gate and up in GEMMs of both (``plan_gate_up_pair``'s ``act``, ``GemmSpec.dual``: per parity a pass
    pair, gate's tiles on A's first K columns, up's on the next K) whose epilogue forms h = gelu(bf16(gate)) up, bf16
    panels of 64: against the dequantized rows on the two inputs (the operands' values)."""
    path = checkpoint("gemma-4-E4B-paro")
    require(path)
    from models.gemma4.image import GemmaImage

    g = open_weights(path)
    img = GemmaImage(g, layers=[0], vocab=COLS * 64)
    W = np.zeros(img.nbytes, np.uint8)
    img.pack(W)
    gate, up = img.region(0, "gate"), img.region(0, "up")
    T, K, ffn = 256, gate.K_in, img.cfg.intermediate_size
    pp = PG.plan_gate_up_pair(img, gate, up, T, {}, 2 * K, act="gelu")
    assert len(pp.gemms) == 2
    lib = Library("t_gate_up_dual", [gm.op for gm in pp.gemms]).compile().load()
    A = (torch.randn(T, 2 * K, generator=torch.Generator().manual_seed(6)) * 0.5).bfloat16()
    Aq = to_torch(bfp16.from_panels(to_panels(to_numpy(A)), T, 2 * K))
    H = torch.zeros((T * ffn,), dtype=torch.bfloat16)
    for gm in pp.gemms:
        dev = artlite.Device()
        w = np.zeros(gm.op.w_bytes, np.uint8)
        a, b = max(gm.w_off, 0), min(gm.w_off + gm.op.w_bytes, W.size)
        w[a - gm.w_off:b - gm.w_off] = W[a:b]
        bufs = [artlite.from_numpy(to_panels(to_numpy(A)), dev), artlite.from_numpy(w.view(bfloat16), dev),
                artlite.from_numpy(to_numpy(H), dev)]
        lib.run(lib.items([(gm.op, "A", "W", "C")], dict(zip("AWC", (x._raw for x in bufs)))), bufs=[x._raw for x in bufs])
        bufs[2].sync_from_device()
        H = to_torch(bufs[2].numpy().copy())
    got = H.view(T // 8, ffn // 8, 8, 8).permute(0, 2, 1, 3).reshape(T, ffn).float()
    yg = (Aq[:, :K] @ _rows(img, gate.blocks[0].tensors, np.arange(ffn), K).T).bfloat16().float()
    yu = Aq[:, K:] @ _rows(img, up.blocks[0].tensors, np.arange(ffn), K).T
    want = torch.nn.functional.gelu(yg, approximate="tanh") * yu
    err = rel_native(got, want)
    print(f"h {err:.2e}")
    assert err < 2 * _tol(K), err


# (a PARO checkpoint's hidden size, ffn: Qwen3-0.6B's, Llama-3.1-8B's, Qwen3.8-27B's; the dual GEMM at every size)
PAIRS = [(1024, 3072, True), (4096, 14336, False), (5120, 17408, False)]


@pytest.mark.parametrize(("K", "ffn", "dual"), PAIRS, ids=[f"K{k}-ffn{f}" for k, f, _ in PAIRS])
def test_gate_up_pair_sizes(K: int, ffn: int, dual: bool) -> None:
    """``plan_gate_up_pair``'s plans (host only) of P4_128 gate and up regions at a prefill's sub-chunk sizes with its
    largest as ``dual_T``: of one kind at every size (one down rotation), the dual GEMM where both copies' A strip stays
    in the memtile at the largest (K 4096's at 128 tokens, not 256); the 27B's at 128 tokens alone: 68 passes, 34 pass
    pairs per BD."""
    from types import SimpleNamespace

    from artlite.decode.image import Block, Region
    from artlite.operators.design import MAX_BD_ITER, MAX_CHAIN_BDS

    n_kc, groups = K // 1024, ffn // COLS // 64
    rows = np.arange(ffn, dtype=np.int32).reshape(COLS, ffn // COLS)
    gate, up = (Region(0, n, [Block(n, (n,), rows, "P4_128", 16)], n_kc, n_kc, 9280, 1024) for n in ("gate", "up"))
    gate.col_stride = up.col_stride = 2 * gate.col_bytes
    up.offset = COLS * gate.col_bytes
    img = SimpleNamespace(cfg=SimpleNamespace(intermediate_size=ffn))
    for T in (128, 256, 1024):
        pp = PG.plan_gate_up_pair(img, gate, up, T, {}, 2 * K, act="silu", dual_T=1024)
        assert [(bool(g.op.dual), g.op.passes) for g in pp.gemms] == ([(True, 2 * groups)] if dual else
                                                                      [(False, groups)] * 2), T
    op = PG.plan_gate_up_pair(img, gate, up, 128, {}, 2 * K, act="silu").gemms[0].op
    assert op.dual and op.passes // 2 <= MAX_BD_ITER and len(op.flow.b_chain(0)[0]) == 2 * n_kc <= MAX_CHAIN_BDS


def _chunk_t_kw(K: int = 1024, rows: int = 8, tiles: int = 8) -> dict[str, object]:
    """A BFP16 GEMM's arguments: K of one chunk, ``tiles`` row tiles of ``rows`` a column in one pass."""
    S = rows * K // 8 * 9
    return {"fmt": "BFP16", "rows": rows, "K": K, "N": COLS * rows * tiles, "kc": K, "tile_bytes": S,
            "col_bytes": tiles * S, "passes": 1, "out_cols": [[rows * tiles * c] for c in range(COLS)]}


def test_chunk_t_devices() -> None:
    """GemmQ and GemmQd with ``mc_param`` ``CHUNK_T`` in token units: one device for every T (GemmQd's MAC steps of 192
    tokens dividing none of them: ``ceildiv_i32``), each item reading its T."""
    kw = _chunk_t_kw() | {"mc_param": CHUNK_T, "mc_unit": 1}
    sizes = (256, 512, 1024)
    for make in (lambda T: GemmQOperator(M=T, **kw), lambda T: GemmQdOperator(M=T, mac_rows=3, m=64, **kw)):
        ops = [make(T) for T in sizes]
        assert len({without_sequences(op.design_text()) for op in ops}) == 1, type(ops[0]).__name__
        assert [op.item_params() for op in ops] == [{CHUNK_T: T} for T in sizes]


def test_chunk_t_gemm() -> None:
    """GemmQd with ``mc_param`` ``CHUNK_T`` (``test_chunk_t_devices``) at T = 256 and 512 in one library: bit-identical
    to the GemmQd of each T without it."""
    K, rows = 1024, 8
    kw = _chunk_t_kw(K, rows)
    rng = np.random.default_rng(7)
    w = (rng.standard_normal((kw["N"], K)) * 0.2).astype(np.float32)
    W = np.concatenate([to_panels(t).view(np.uint8).reshape(-1) for t in w.reshape(-1, rows, K)])
    ops = {(T, shared): GemmQdOperator(M=T, mac_rows=3, m=64, **kw, **({"mc_param": CHUNK_T, "mc_unit": 1} if shared
                                                                         else {}))
           for T in (256, 512) for shared in (False, True)}
    lib = Library("t_chunk_t_gemm", list(ops.values())).compile().load()
    A = (torch.randn(max(op.M for op in ops.values()), K, generator=torch.Generator().manual_seed(1)) * 0.5).bfloat16()
    for T in (256, 512):
        C = {}
        for shared in (False, True):
            op = ops[T, shared]
            lib.set_params(op.item_params())
            C[shared] = _run(lib, op, A[:op.M], W, -op.w_skip)
        assert torch.equal(C[True].view(torch.int16), C[False].view(torch.int16)), T
