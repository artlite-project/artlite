"""The cores' program of the DiT overlay (``design``): a C++ main reading commands from the row's B stream.

Program memory holds the main loop (resident) and a page (``paging``, self-DMA): the code of a command kind, ``PAGES``
(the GEMMs', the attention's: a page's code streams in two B slots, at most ~12 KB), entered through the pager's state
words (the ext buffer: page id, entry). A page arrives in the B stream (``device.Dispatch``: B slots 0 and 1, its first
word ``paging.header()``): the core holds both slots, its MM2S 1 streams their four halves into its program memory
while it sleeps in ``dit_pg_self``, then gives them back.

A command is one B slot: the header words ``C_*`` (the core copies the first ``CMD_WORDS`` into its workspace). Kinds:
- ``K_NOP``: N_JUNK junk A objects taken and given back (the host's parity fillers: ``device.Dispatch``);
- ``K_GEMM`` (with C_F32 ``K_GEMMF``, with ``O_QKV`` ``K_QKV``: each kind its page): C_NPASS passes of 128 output
  channels (C_F32: 64, the C tile fp32) for the column's tiles: a pass p below the column's phase (C_PHASE + the
  column, the word ``WS_COL`` of the workspace) is the last passes' of its previous tile of C_NBRLO bands, the others
  are its tile's of C_NBR bands (m = 16 bands tokens; ``gemm.Gemm.phase``). Per pass:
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
  - ``O_RES``: the residual update x' = bf16(x + bf16(C) gate) with x the pass's residual (``gemm.Gemm.nres`` A objects
    after the k-tiles: three row blocks an object, each as an ``O_BF16`` chunk; C_F32: six row blocks of 64 channels,
    with C_PART three, each followed by its partial P, the other K part's bf16 C: x' = bf16(x + bf16(C + P) gate)), as
    ``O_BF16`` chunks; the per-token sums of x'^2 into the statistics record; then the bfp16 panels of bf16(x' times the
    next norm's factors) (``O_BFP16`` chunks: the two roundings of the official forward's bf16 norm output and of the
    GEMM operand);
  - ``O_QKV`` (the attention's Q, K and V^T, ``gemm.Out.QKV``): per the pass's kind (its header's word ``H_KIND``) Q or
    K (``QKV_QK``): each token's RMS norm over the pass's 128 channels (a head) in place, n = bf16(bf16(c r) w) with w
    the header's first vector and r = 1 / sqrt(mean c^2 + ``QKN_EPS``) times the pass's scale (``H_SCALE``: Q's
    log2(e) / sqrt(128), the scores in log2 units), then the rotation of the pairs (i, i + 64) by the tokens' cos and
    sin (bf16 tables in C_NKR A objects after the k-tiles: ``gemm.rope_pieces``) as bf16, then ``O_BFP16`` chunks; or V
    (``QKV_V``): the C_NKR objects given back, the 8 x 8 sub-blocks' transposes as bfp16 chunks, a band a chunk [d-band
    8][key panel 2][half 2] (blocks of 8 tokens a channel: ``attn``'s V^T panels).
  With C_STATS the record (fp32 per token, summed over the passes so far) is an output chunk after every pass.

- ``K_ATTN``: A_NPASS executions of an attention (``attn``: a pass of one head, the core's 48 queries) over A_NKB key
  blocks of 64. A_ROLE 0 (core rows 0, 2): the core's B slots hold the key blocks; 1 (rows 1, 3): the V^T blocks; each
  core reads the other operand in its partner's slot (rows 0 and 1, 2 and 3: the slot at the same address in the
  neighbour's memory), handed over by core locks 6 (R: its block landed; the partner's taken before reading) and 7 (D:
  the partner's given once read; its own taken before its slot is given back). Per execution Q (an A object: 3 pairs of
  row blocks, ``design.ATT_QP`` bytes apart) and a junk A object, the scratch (``design.ATT``: a pair's fp32 S, its P
  panels, l); O fp32 in the C tile, the rows' references -m bf16 in the workspace after the command words. Per block and
  pair: S = Q K^T (fp32), in the last block (A_MASKED) A_MASK's offsets (``attn.MASKED`` past the sequence) added, P =
  kmath's chord2 of S - m as bfp16 blocks of 8 keys; where a vexp2(S - m) reaches 2^ATT_T (and in each pass's first
  block) the pair's references rise to the rows' maxima of bf16(S) rounded to integers plus 1 (O and l times 2^(m -
  m'), exactly, on the MMUL) and P is computed again; l += P's row sums, O += P V. Then per pair an output chunk: O / l
  as bfp16 panels [d-block 16] [row block 2] (the o GEMM's A layout).

The C tile: bf16 [h 2][rb][block 4][cb 2][64] (h: the 16-channel block's parity, ``design.C_HALF`` bytes apart; a row
block 1 KB), or fp32 of a 64-channel pass: [h 2][band][rb 2][block 4][cb 2][64] (h: the token half, its band pairs, a
row block 2 KB), as the MAC's 48 x 128 tile (a block of h 1 is the block of the band pair's second band). The MAC's
walks (``C_WALKS``: three dims_3d_t, A's, B's, C's) are the host's (``gemm.walks``).
"""

import functools

from ..gemm.mac import render_mac
from ..operators import paging, templating
from ..operators.kernel_source import kernel_prefix
from ..operators.kmath.exponent import CHORD2_C
from ..operators.words import WordMap

CMD_WORDS = 64
CMD = WordMap("dit command", CMD_WORDS, objects=True)
_H = CMD.common
C_KIND = _H.word("C_KIND", at=0)
K_NOP, K_GEMM, K_ATTN, K_QKV, K_GEMMF = _H.values("K_NOP K_GEMM K_ATTN K_QKV K_GEMMF", of="kind", start=1)
GEMM = CMD.kind("gemm")
(C_NBR, C_KPO, C_NPASS, C_NKT, C_OUT, C_F32, C_JUNK0, C_JUNK, C_HDR, C_STATS, C_BIAS, C_NBW, C_NKB, C_PART,
 C_NBRLO, C_NKR) = GEMM.words("C_NBR C_KPO C_NPASS C_NKT C_OUT C_F32 C_JUNK0 C_JUNK C_HDR C_STATS C_BIAS C_NBW C_NKB "
                              "C_PART C_NBRLO C_NKR", at=1)
O_BF16, O_BFP16, O_RES, O_QKV = GEMM.values("O_BF16 O_BFP16 O_RES O_QKV", of="out")
H_KIND, H_SCALE = 64, 65  # (O_QKV: words of the pass's vectors, in the second: the pass's kind, its scale (fp32))
QKV_QK, QKV_V = 1, 2
QKN_EPS = 1e-6  # (the heads' norms: MOSS-Image's q_norm / k_norm)
C_WALKS = GEMM.block("C_WALKS", 21, at=32)
C_PHASE = GEMM.block("C_PHASE", 8, at=53)
ATTN = CMD.kind("attn")
A_ROLE, A_NPASS, A_NKB, A_MASKED = ATTN.words("A_ROLE A_NPASS A_NKB A_MASKED", at=1)
A_MASK = ATTN.block("A_MASK", 32, at=32)
NOP = CMD.kind("nop")
N_JUNK = NOP.word("N_JUNK", at=1)
PAGES = {K_GEMM: "gemm", K_GEMMF: "gemmf", K_QKV: "qkv", K_ATTN: "attn"}  # (the page whose entry
# ``{P}_ext_<name>`` runs a command kind)
ATT_T = 8  # (K_ATTN raises a pair's references where a vexp2(S - m) reaches 2^ATT_T: chord2's P is accurate to 3.6%
# for |S - m| <= 8, ``kmath.exponent``, and few scores pass the references, so MOSS-Image's attention outputs are as
# accurate as with a threshold of 2 (1.2%); a raise (~1200 cycles, which the other cores of its key blocks wait for)
# comes in 0.2% of a pair's blocks instead of 11% (random scores))
VEC_WORDS = 192  # (the pass's vectors in the workspace, after the command: bias, gate, factors, bf16 [3][128])
WS_COL = CMD_WORDS + VEC_WORDS  # (the workspace word holding the core's column: the transaction writes it, ``seq``)


def consts() -> dict[str, int]:
    """The command words and values the core's kernels take."""
    return CMD.consts(GEMM, ATTN, NOP)


P = kernel_prefix("dit")  # (the kernels' names: ``kernel_source``)
WINS = ("mac", "macl", "epi", "pass", "pass0", "passl", "gemm", "nomac", "attn", "ablk", "apair", "apre", "aout",
        "noatt", "noraise", "araise")  # (pass0 / passl: a tile's first / last pass, macl: the last pass's MAC calls;
# nomac: no MAC, an ablation; attn: an attention command, ablk: its key blocks, apair: a block's arithmetic (no lock
# waits), apre: a pass's start to its first block's data, aout: its epilogue, araise: a pair's raises (their count and
# cycles); noatt: the whole command without the blocks' arithmetic, noraise: without raises after a pass's first block,
# ablations)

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
    assert paging.header() not in (K_NOP, K_GEMM, K_ATTN, K_QKV, K_GEMMF), "a command kind reads as a page"
    return _SRC.render(p=P, macb=macb, macf=macf, win=win, CMD_WORDS=CMD_WORDS, VEC_WORDS=VEC_WORDS, Q=d.Q,
                       pager=paging.source(P, wake=d.L_WAKE, send=d.L_SEND, nslots=4), header=paging.header(),
                       lock_base=paging.LOCK_BASE, L_DONE=d.L_DONE, PAGES=PAGES,
                       OCH=d.OCH, M_BF16=d.M_BF16, C_HALF=d.C_HALF, AB=d.AB, R2=d.L1["r2"], WS_COL=WS_COL,
                       ATT_P=d.ATT["p"], ATT_L=d.ATT["l"], ATT_QP=d.ATT_QP, ATT_T=ATT_T, ch2c=CHORD2_C, H_KIND=H_KIND,
                       H_SCALE=H_SCALE, QKV_V=QKV_V, QKN_EPS=QKN_EPS, **consts())
