"""The DiT block's seven segments' dispatch arguments, hand-computed from `MossImage`'s regions (no `plan_phase`,
no `TileImage`).

`plan_phase` derives an operator's `w_off` from the weight image's tensor stack — the DiT's synthetic image has no
such stack, so the driver computes each operator's runtime arguments directly: the W argument's byte offset in the
image (a projection's region), the A and C buffers' offsets within the token stream, the side buffer's slots (the
step's fold and gates) and the command count. Assertions keep every address inside the image or the buffers it names.

`chain()` is the block as it is dispatched: seven segments,

    patch_embed -> norm1 (+ shift) -> qkv -> [attention: an input] -> o (+ gate, + res)
    -> norm2 (+ shift) -> gate_up (+ SiTU) -> down (+ gate, + res)

where the attention is the prefill overlay's own operator and enters the chain as an input (its C, Q3b, is the o's
A). The residual adds are the host's (`adaln.gate_res`: the gate is the GEMM's epilogue, the add is one bf16
rounding), because the prefill GEMMs' gate multiplies only (``GemmSpec.gate``); each segment is one dispatch, the C
handed to the next segment's A (`moss_chain` builds and runs them).

The stream is the chain's buffers in bf16 elements per token: the latents' panels (``X``, 576), the patch embed's C
(``H1``, 3 072 — the block's residual), norm 1's panels (``H2``, 1 728), the qkv's rows (``Q3``, 9 216 = q | k | v),
the attention's panels (``Q3b``, 1 728), the o's rows (``H3``, 3 072 — the residual sum, written in place), norm 2's
panels (``H4``, 1 728), the gate up's panels (``GU``, 4 608 = the down's K) and the down's rows (``H5``, 3 072 — the
block's output, the residual sum in place).
"""

from dataclasses import dataclass

from . import moss_image as MI
from . import moss_plan as P

# (the chain's buffers, bf16 elements per token; the pads of the model's 80-channel blocks are not in the device's
# stream: every GEMM's K and N are the model's own, only the weights' rows pad)
STRIDE = {"X": 576, "H1": 3072, "H2": 1728, "Q3": 9216, "Q3b": 1728, "H3": 3072, "H4": 1728, "GU": 4608,
          "H5": 3072}

# (the segments' passes (a column's 64-row passes) and the side buffer's gate rows)
PASSES = {"patch_embed": P.PATCH_EMBED.passes_per_col, "qkv": P.QKV.passes_per_col,
          "o": P.O_PROJ.passes_per_col, "gate_up": P.GATE_UP.n_per_col // P.PASS, "down": P.DOWN.passes_per_col}
GATE_SLOT = {"o": 2 * P.DP * 2, "down": 5 * P.DP * 2}  # (the gate's row in the side buffer, bytes)


def stream_layout(tokens: int) -> dict[str, int]:
    """The token stream's buffers, in the order the chain writes them, as bf16 element offsets: X (the latents'
    panels), H1 (the patch embed's C), H2 (norm 1's panels), Q3 (the qkv's rows: q | k | v), Q3b (the attention's
    panels), H3 (the o's rows: the residual sum), H4 (norm 2's panels), GU (the gate up's panels), H5 (the down's
    rows: the block's residual output), end."""
    out = {"X": 0}
    at = 0
    for name, n in STRIDE.items():
        out[name] = at
        at += tokens * n
    out["end"] = at
    return out


def span(tokens: int, name: str) -> tuple[int, int]:
    """(byte offset, bytes) of a stream buffer."""
    return 2 * stream_layout(tokens)[name], 2 * tokens * STRIDE[name]


@dataclass(frozen=True)
class OpArgs:
    """One projection's dispatch arguments: its weight's byte range in the image, its A and C byte ranges in the
    token stream's buffers, and its commands (passes)."""

    name: str
    w_off: int
    w_bytes: int
    a_off: int
    a_bytes: int
    c_off: int
    c_bytes: int
    commands: int

    def check(self, image_bytes: int, stream_bytes: int) -> None:
        assert 0 <= self.w_off and self.w_off + self.w_bytes <= image_bytes, self.name
        assert 0 <= self.a_off and self.a_off + self.a_bytes <= stream_bytes, self.name
        assert 0 <= self.c_off and self.c_off + self.c_bytes <= stream_bytes, self.name


def patch_embed(image: MI.MossImage, tokens: int) -> OpArgs:
    """The patch embed's arguments: the image's shared region, the latents' A (the 128 channels padded to a kc
    chunk), the model's C (H1, the block's residual)."""
    off, size = image.at("patch_embed")
    return OpArgs("patch_embed", off, size, *span(tokens, "X"), *span(tokens, "H1"),
                  PASSES["patch_embed"])


def block(image: MI.MossImage, tokens: int, layer: int = 0) -> list[OpArgs]:
    """The block's four weight-bearing projections' arguments (layer `layer` of the model's image): each region's
    offset, its A and C in the stream — the norms' folds are the side buffer's, not regions."""
    regions = MI.model_regions()
    return [OpArgs(name, *regions[f"L{layer}.{name}"], *span(tokens, a), *span(tokens, c), PASSES[name])
            for name, a, c in (("qkv", "H2", "Q3"), ("o", "Q3b", "H3"), ("gate_up", "H4", "GU"),
                               ("down", "GU", "H5"))]


@dataclass(frozen=True)
class NormArgs:
    """A norm's dispatch arguments: its A and C in the token stream and the step's side buffer's slots — the fold's
    gamma' (the operator's weight argument) and its post-norm shift (#9)."""

    name: str
    a_off: int
    a_bytes: int
    c_off: int
    c_bytes: int
    gamma_off: int
    shift_off: int

    def check(self, stream_bytes: int, side_bytes: int = P.MOD_SLOTS * P.DP * 2) -> None:
        for o, b in ((self.a_off, self.a_bytes), (self.c_off, self.c_bytes)):
            assert 0 <= o and o + b <= stream_bytes, self.name
        for o in (self.gamma_off, self.shift_off):
            # (a DP row's front: the model's 3 072 values, the pads after them)
            assert 0 <= o and o % (P.DP * 2) == 0 and o + P.D_MODEL * 2 <= side_bytes, self.name


def side_buffer() -> int:
    """The step's side buffer's bytes (`MOD_SLOTS` rows of the padded width: the fold's shift and gamma' and the gate
    of each sub-block, 38 400 B)."""
    return P.MOD_SLOTS * P.DP * 2


def norm_args(name: str, tokens: int, a_off: int, c_off: int, *, which: int) -> NormArgs:
    """`which` 0: norm 1's slots (row 0 the shift, row 1 the scale folded into gamma); 3: norm 2's."""
    assert which in (0, 3), which
    return NormArgs(name, a_off, *span(tokens, "H1")[1:], c_off, span(tokens, "H2")[1],
                    (which + 1) * P.DP * 2, which * P.DP * 2)  # (gamma, shift)


def attention_args(tokens: int, keys: int, stream: dict[str, int]) -> OpArgs:
    """The attention reads Q3's q (and the keys' k / v of the joint sequence) and writes Q3b; its KV is the
    sequence's own cache, not an image region (its length the draft's)."""
    return OpArgs("attention", 0, keys * P.COLS * 2 * P.DP * 2, stream["Q3"], 3 * 2 * tokens * P.D_MODEL * 2,
                  2 * stream["Q3b"], 2 * tokens * STRIDE["Q3b"], 2)


@dataclass(frozen=True)
class Step:
    """One dispatched segment of the chain: the GEMM's W / A / C spans and its gate's side-buffer row, or the norm's
    A / C spans and its fold slots (gamma', shift), the passes, and the host's residual add (the stream buffer at
    `res_off` added to the operator's C, in place, one bf16 rounding)."""

    name: str
    kind: str  # "gemm" | "norm"
    w_bytes: int  # (the W argument: a region's bytes, or a norm's 3 072 gamma' (bf16) view of the side buffer)
    a_off: int
    a_bytes: int
    c_off: int
    c_bytes: int
    gamma_off: int = -1  # (the side buffer's byte offsets of bf16(gamma * (1 + scale)) and bf16(shift))
    shift_off: int = -1
    gate_off: int = -1  # (the gate's row in the side buffer: the GEMM's 4th argument, ``gate_bytes`` packs it)
    res_off: int = -1  # (the host's residual: the stream buffer added to the operator's C, in place)
    passes: int = 0

    def check(self, image_bytes: int, stream_bytes: int, side_bytes: int | None = None) -> None:
        side = side_buffer() if side_bytes is None else side_bytes
        assert 0 <= self.w_bytes <= image_bytes, self.name
        for o, b in ((self.a_off, self.a_bytes), (self.c_off, self.c_bytes)):
            assert 0 <= o and o + b <= stream_bytes, self.name
        for o in (self.gamma_off, self.shift_off):
            # (a DP row's front: the model's 3 072 values, the pads after them)
            assert o == -1 or (0 <= o and o % (P.DP * 2) == 0 and o + P.D_MODEL * 2 <= side), (self.name, o)
        assert self.gate_off == -1 or (0 <= self.gate_off and self.gate_off % (P.DP * 2) == 0
                                       and self.gate_off + P.D_MODEL * 2 <= side), (self.name, self.gate_off)
        if self.res_off != -1:
            assert 0 <= self.res_off and self.res_off + self.c_bytes <= stream_bytes, self.name


def chain(tokens: int, image: MI.MossImage | None = None) -> list[Step]:
    """The block's seven dispatched segments, in the chain's order (`patch_embed` ... `down`), as the arguments each
    dispatch takes. The attention is not a segment (an input: its C, Q3b, is the o's A); the residual adds are the
    host's, at H1 (the o) and H3 (the down). Each projection's W is the image's region; the norms' W / shift are the
    side buffer's folded rows; the gates' the side buffer's gate rows."""
    image = image or MI.MossImage()
    steps = [
        Step("patch_embed", "gemm", image.at("patch_embed")[1], *span(tokens, "X"), *span(tokens, "H1"),
             passes=PASSES["patch_embed"]),
        Step("norm1", "norm", P.D_MODEL * 2, *span(tokens, "H1"), *span(tokens, "H2"),
             gamma_off=P.DP * 2, shift_off=0),
        Step("qkv", "gemm", image.at("qkv")[1], *span(tokens, "H2"), *span(tokens, "Q3"), passes=PASSES["qkv"]),
        Step("o", "gemm", image.at("o")[1], *span(tokens, "Q3b"), *span(tokens, "H3"), gate_off=GATE_SLOT["o"],
             res_off=span(tokens, "H1")[0], passes=PASSES["o"]),
        Step("norm2", "norm", P.D_MODEL * 2, *span(tokens, "H3"), *span(tokens, "H4"),
             gamma_off=4 * P.DP * 2, shift_off=3 * P.DP * 2),
        Step("gate_up", "gemm", image.at("gate_up")[1], *span(tokens, "H4"), *span(tokens, "GU"),
             passes=PASSES["gate_up"]),
        Step("down", "gemm", image.at("down")[1], *span(tokens, "GU"), *span(tokens, "H5"),
             gate_off=GATE_SLOT["down"], res_off=span(tokens, "H3")[0], passes=PASSES["down"]),
    ]
    return steps
