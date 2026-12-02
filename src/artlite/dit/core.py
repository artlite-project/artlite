"""The cores' program of the DiT overlay (``design``): a C++ main reading commands from the row's B stream.

A command is one B slot: the header words ``C_*`` (the core copies the first ``CMD_WORDS`` into its workspace). Kinds:
- ``K_NOP``: nothing (the host's parity filler);
- ``K_GEMM``: C_NPASS passes of 128 output channels (C_F32: 64, the C tile fp32) for the column's tiles: a pass p below
  the column's phase (C_PHASE + the column, the word ``WS_COL`` of the workspace) is the last passes' of its previous
  tile of C_NBRLO bands, the others are its tile's of C_NBR bands (m = 16 bands tokens; ``gemm.Gemm.phase``). Per pass:
  C_JUNK0 (the first pass) / C_JUNK (the others) junk A objects taken and given back (the host's A / B parity: ``seq``),
  C_HDR header B slots (the pass's vectors: bias, gate, the next norm's factors, bf16 [3][128], copied to the workspace
  after the command words), the C tile := the bias (C_BIAS) or 0 (without a bias the epilogue zeroes each band once its
  chunk is given, while the output slots drain, so that a pass of as many bands as the last one finds it zeroed; not in
  a 64-channel ``O_RES``, whose bf16 values overlay the fp32 ones), per k-tile (C_NKT; C_KPO of them an A object, C_NBW
  bands each: the first C_NBR the tile's) an A object and a B slot (C_F32: a B slot's half, C_NKB halves a pass: the
  k-tiles and junk ones to a multiple of 4) -> the MAC (``gemm/mac.py``), then the epilogue (C_OUT):
  - ``O_BF16``: the C tile as bf16 row blocks, one output chunk each (two halves of 1152 B: [block 4][cb 2][token 8]
    [ch 8], the pass's channel 64 half + 16 block + 8 cb + ch, then 128 B of padding; C_F32: a band a chunk, its two
    row blocks of 64 channels the halves);
  - ``O_BFP16``: its bfp16 panels, a band an output chunk ([k-step 16][half 2]: the next GEMM's A layout; C_F32: two
    bands a chunk, [k-step 8][half 2] each);
  - ``O_RES``: the residual update x' = bf16(x + bf16(C) gate) with x the pass's residual (C_NRES A objects after the
    k-tiles: three row blocks an object, each as an ``O_BF16`` chunk; C_F32: six row blocks of 64 channels, with
    C_PART three, each followed by its partial P, the other K part's bf16 C: x' = bf16(x + bf16(C + P) gate)), as
    ``O_BF16`` chunks; the per-token sums of x'^2 into the statistics record; then the bfp16 panels of bf16(x' times the
    next norm's factors) (``O_BFP16`` chunks: the two roundings of the official forward's bf16 norm output and of the
    GEMM operand).
  With C_STATS the record (fp32 per token, summed over the passes so far) is an output chunk after every pass.

The C tile: bf16 [h 2][rb][block 4][cb 2][64] (h: the 16-channel block's parity, ``design.C_HALF`` bytes apart; a row
block 1 KB), or fp32 of a 64-channel pass: [h 2][band][rb 2][block 4][cb 2][64] (h: the token half, its band pairs, a
row block 2 KB), as the MAC's 48 x 128 tile (a block of h 1 is the block of the band pair's second band). The MAC's
walks (``C_WALKS``: three dims_3d_t, A's, B's, C's) are the host's (``gemm.walks``).
"""

import functools

from ..gemm.mac import render_mac
from ..operators import templating
from ..operators.kernel_source import kernel_prefix
from ..operators.words import WordMap

CMD_WORDS = 64
CMD = WordMap("dit command", CMD_WORDS, objects=True)
_H = CMD.common
(C_KIND, C_NBR, C_KPO, C_NPASS, C_NKT, C_OUT, C_F32, C_NRES, C_JUNK0, C_JUNK, C_HDR, C_STATS, C_BIAS, C_NBW, C_NKB,
 C_PART, C_NBRLO) = _H.words("C_KIND C_NBR C_KPO C_NPASS C_NKT C_OUT C_F32 C_NRES C_JUNK0 C_JUNK C_HDR C_STATS C_BIAS "
                             "C_NBW C_NKB C_PART C_NBRLO", at=0)
K_NOP, K_GEMM = _H.values("K_NOP K_GEMM", of="kind", start=1)
O_BF16, O_BFP16, O_RES = _H.values("O_BF16 O_BFP16 O_RES", of="out")
GEMM = CMD.kind("gemm")
C_WALKS = GEMM.block("C_WALKS", 21, at=32)
C_PHASE = GEMM.block("C_PHASE", 8, at=53)
VEC_WORDS = 192  # (the pass's vectors in the workspace, after the command: bias, gate, factors, bf16 [3][128])
WS_COL = CMD_WORDS + VEC_WORDS  # (the workspace word holding the core's column: the transaction writes it, ``seq``)


def consts() -> dict[str, int]:
    """The command words and values the core's kernels take."""
    return CMD.consts(GEMM)


P = kernel_prefix("dit")  # (the kernels' names: ``kernel_source``)
WINS = ("mac", "macl", "epi", "pass", "pass0", "passl", "gemm", "nomac")  # (pass0 / passl: a tile's first / last
# pass, macl: the last pass's MAC calls; nomac: no MAC, an ablation)

_SRC = templating.load("artlite/dit/core.cc.jinja")


@functools.cache
def _macs() -> tuple[str, str]:
    from . import design as d
    return (render_mac(name=f"{P}_macb", k=d.KT, nbr_arg=True, pats=True, c_row=512),
            render_mac(name=f"{P}_macf", k=d.KT, f32=True, nbr_arg=True, pats=True, c_row=512))


def source(*, win: str = "") -> str:
    from . import design as d
    assert win in ("",) + WINS, win
    macb, macf = _macs()
    return _SRC.render(p=P, macb=macb, macf=macf, win=win, CMD_WORDS=CMD_WORDS, VEC_WORDS=VEC_WORDS, A_OBJ=d.A_OBJ,
                       Q=d.Q, OCH=d.OCH, NO=d.NO, M_BF16=d.M_BF16, C_HALF=d.C_HALF, AB=d.AB,
                       R2=d.L1["r2"], WS_COL=WS_COL, **consts())
