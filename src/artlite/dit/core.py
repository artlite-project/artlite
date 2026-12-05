"""The cores' program of the DiT overlay (``design``): a C++ main reading commands from the row's B stream.

Program memory holds the main loop (resident) and a page (``paging``, self-DMA): the code of a command kind, ``PAGES``
(the GEMMs', the attention's: a page's code streams in two B slots, at most ~12 KB), entered through the pager's state
words (the ext buffer: page id, entry). A page arrives in the B stream (``device.Dispatch``: B slots 0 and 1, its first
word ``paging.header()``): the core holds both slots, its MM2S 1 streams their four halves into its program memory
while it sleeps in ``dit_pg_self``, then gives them back.

A command is one B slot: the header words ``C_*`` (the core copies the first ``CMD_WORDS`` into its workspace). Kinds:
- ``K_NOP``: N_JUNK junk A objects taken and given back (the host's parity fillers: ``device.Dispatch``);
- ``K_GEMM`` (with C_F32 ``K_GEMMF``, with ``O_QKV`` ``K_QKV``, with ``O_SITU`` ``K_SITU``: each kind its page): C_NPASS
  passes of 128 output channels (C_F32: 64, the C tile fp32) for the column's tiles: a pass p below the column's phase
  (C_PHASE + the column, the word ``WS_COL`` of the workspace) is the last passes' of its previous tile of C_NBRLO
  bands, the others are its tile's of C_NBR bands (m = 16 bands tokens; ``gemm.Gemm.phase``). Per pass:
  C_JUNK0 (the first pass) / C_JUNK (the others) junk A objects taken and given back (the host's A / B parity: ``seq``),
  C_HDR header B slots (the pass's vectors, copied to the workspace after the command words: bf16 [3][128] (a bias or
  norm weights; a gate or Q / K's kind and scale; the next norm's factors or K's mean key c), then fp32 [128] (C_NORM's
  v)), with C_NORM (not ``K_GEMM``) at the pass starting the command and at the column's phase the tile's statistics
  object (an A object: per band [row block 2][core row 4][token 8] fp32, the residual GEMM's four core rows' sums of
  x^2, ``gemm.Gemm.issue``) and a junk one: r = 1 / sqrt(sum / K + ``EPS``) per token (C_INVN: 1 / K) into the
  record; the C tile := the bias (C_BIAS) or 0 (without a bias the epilogue zeroes each band once its chunk is given,
  while the output slots drain, so that a pass of as many bands as the last one finds it zeroed; not in a 64-channel
  ``O_RES``, whose bf16 values overlay the fp32 ones), per k-tile (C_NKT; C_KPO of them an A object, C_NBW bands each:
  the first C_NBR the tile's) an A object and a B slot (C_F32: a B slot's half, C_NKB halves a pass: the k-tiles and
  junk ones to a multiple of 4) -> the MAC (``gemm/mac.py``); with C_NORM C := bf16(r C + v) (the RMS norm's scale and
  the modulation's shift through the weights, v = shift W^T, or a bias); then the epilogue (C_OUT):
  - ``O_BF16``: the C tile as bf16 row blocks, one output chunk each (two halves of 1152 B: [block 4][cb 2][token 8]
    [ch 8], the pass's channel 64 half + 16 block + 8 cb + ch, then 128 B of padding; C_F32: a band a chunk, its two
    row blocks of 64 channels the halves);
  - ``O_BFP16``: its bfp16 panels, a band an output chunk ([k-step 16][half 2]: the next GEMM's A layout; C_F32: two
    bands a chunk, [k-step 8][half 2] each);
  - ``O_RES``: the residual update x' = bf16(x + bf16(C) gate) with x the pass's residual (``gemm.Gemm.nres`` A objects
    after the k-tiles: three row blocks an object, each as an ``O_BF16`` chunk; C_F32: six row blocks of 64 channels,
    with C_PART three, each followed by its partial P, the other K part's bf16 C: x' = bf16(x + bf16(C + P) gate)), as
    ``O_BF16`` chunks, each row block's sums of x'^2 so far (over the core's passes of the tile: the record) in its
    chunk's last 128 B of padding (fp32 [8]; the last pass's are the core row's sums, which a C_NORM GEMM reads); then
    the bfp16 panels of bf16(x' times the next norm's factors) (``O_BFP16`` chunks: the two roundings of the official
    forward's bf16 norm output and of the GEMM operand);
  - ``O_QKV`` (the attention's Q, K and V^T, ``gemm.Out.QKV``): per the pass's kind (its header's word ``H_KIND``) Q
    (``QKV_Q``) or K (``QKV_K``): each token's RMS norm over the pass's 128 channels (a head) in place, n =
    bf16(bf16(c r) w) with w the header's first vector and r = 1 / sqrt(mean c^2 + ``EPS``) times the pass's scale
    (``H_SCALE``: Q's log2(e) / sqrt(128), the scores in log2 units), then the rotation of the pairs (i, i + 64) by the
    tokens' cos and sin (bf16 tables in C_NKR A objects after the k-tiles: ``gemm.rope_pieces``) less the header's
    third vector (K's mean key c: K smoothing, exact for any c; Q's zeros) as bf16; K's sums per channel (fp32 [128])
    as an output chunk; then ``O_BFP16`` chunks; or V (``QKV_V``): the C_NKR objects given back, the 8 x 8
    sub-blocks' transposes as bfp16 chunks, a band a chunk [d-band 8][key panel 2][half 2] (blocks of 8 tokens a
    channel: ``attn``'s V^T panels);
  - ``O_SITU`` (the gate / up projection): the pass's 128 channels 64 hidden channels' up (the C tile's even 16-channel
    blocks) and gate (the odd ones), h = situ(gate, up) (``kmath.situ``'s two-pass bf16 form) as the down
    projection's bfp16 panels, two bands a chunk, each [k-step 8][half 2] (k-step 2 block + cb: hidden channel 64 g +
    16 block + 8 cb, g the pass's index over the core rows).

- ``K_ATTN``: A_NPASS executions of an attention (``attn``: a pass of one head, the core's 48 queries) over A_NKB key
  blocks of 64. A_ROLE 0 (core rows 0, 2): the core's B slots hold the key blocks; 1 (rows 1, 3): the V^T blocks; each
  core reads the other operand in its partner's slot (rows 0 and 1, 2 and 3: the slot at the same address in the
  neighbour's memory), handed over by core locks 6 (R: its block landed; a K block once the core's own first Q K^T is
  done, so that each core's Q K^T runs while its partner's P and P V do: two cores reading one block in the same cycles
  stall on its region's banks; the partner's taken before reading) and 7 (D: the partner's given once read; its own
  taken before its slot is given back). Per execution Q (an A object: 3 pairs of
  row blocks, ``design.ATT_QP`` bytes apart) and a junk A object, the scratch (``design.ATT``: a pair's fp32 S, its P
  panels, l); O fp32 in the C tile, the rows' references -m bf16 in the workspace after the command words. Per block and
  pair: S = Q K^T (fp32), in the last block (A_MASKED) A_MASK's offsets (``attn.MASKED`` past the sequence) added, P =
  kmath's chord2 of S - m as bfp16 blocks of 8 keys; where a vexp2(S - m) reaches 2^ATT_T (and in each pass's first
  block) the pair's references rise to the rows' maxima of bf16(S) rounded to integers plus 1 (O and l times 2^(m -
  m'), exactly, on the MMUL) and P is computed again; l += P's row sums, O += P V. Then per pair an output chunk: O / l
  as bfp16 panels [d-block 16] [row block 2] (the o GEMM's A layout).

- ``K_CONV`` (``conv.Conv``): a convolution's strips; per strip (V_NTC strip columns, the column's V_R rows) and pass
  (V_NPASS): C (fp32 [band 4 tokens 16][96]) := the bias (the command's header slot), per row tap (V_NRT) and 64-channel
  chunk (V_NKC) an A object of 6 bands (the edge bands shifted a lane: a row's ends, ``conv``'s levels) and a k-tile
  (a B slot) per column tap (V_NCT), the shortcut's V_NX objects, the residual (V_RES: C += x exactly, x times the
  identity on the MMUL); the tokens past the row's pixels zeroed, the per-channel sums and sums of squares (the group
  norm's statistics, V_ST: zeroed at the start, an output chunk at the end) and three output chunks of P's layout.

- ``K_GNA`` (``conv.GnApply``): a group norm over a convolution's statistics; the header slot (gamma, beta of the core
  row's slice, the SiLU table of ``kmath.act``), G_NST statistics slots (the slice's columns' sums and sums of squares)
  -> per channel a = gamma / sqrt(var + eps), b = beta - mean a (groups of G_GS channels, G_INVN = 1 / their count),
  then per strip (a 1 x 1 convolution's) an A object of the slice's 12 k-steps of 4 groups -> z = x a + b on the MMUL
  (x times a's diagonal as two bfp16 panels, hi and lo, b the accumulator's start), silu(z) (G_SILU), the tokens past
  the row's pixels zeroed, three output chunks.

The C tile: bf16 [h 2][rb][block 4][cb 2][64] (h: the 16-channel block's parity, ``design.C_HALF`` bytes apart; a row
block 1 KB), or fp32 of a 64-channel pass: [h 2][band][rb 2][block 4][cb 2][64] (h: the token half, its band pairs, a
row block 2 KB), as the MAC's 48 x 128 tile (a block of h 1 is the block of the band pair's second band). The MAC's
walks (``C_WALKS``: three dims_3d_t, A's, B's, C's; ``C_WALKLO``: A's of the passes below the phase, whose tiles'
bands it depends on) are the host's (``gemm.walks``).
"""

import functools

from ..gemm.mac import render_mac
from ..operators import paging, templating
from ..operators.kernel_source import kernel_prefix
from ..operators.kmath import SITU_TABLE
from ..operators.kmath.exponent import CHORD2_C
from ..operators.words import WordMap

CMD_WORDS = 64
CMD = WordMap("dit command", CMD_WORDS, objects=True)
_H = CMD.common
C_KIND = _H.word("C_KIND", at=0)
K_NOP, K_GEMM, K_ATTN, K_QKV, K_GEMMF, K_SITU = _H.values("K_NOP K_GEMM K_ATTN K_QKV K_GEMMF K_SITU", of="kind",
                                                           start=1)
K_CONV, K_GNA, K_VATT = _H.values("K_CONV K_GNA K_VATT", of="kind", start=8)  # (7: a page's first word, ``paging.header``)
GEMM = CMD.kind("gemm")
(C_NBR, C_KPO, C_NPASS, C_NKT, C_OUT, C_F32, C_JUNK0, C_JUNK, C_HDR, C_NORM, C_BIAS, C_NBW, C_NKB, C_PART,
 C_NBRLO, C_NKR, C_INVN) = GEMM.words("C_NBR C_KPO C_NPASS C_NKT C_OUT C_F32 C_JUNK0 C_JUNK C_HDR C_NORM C_BIAS C_NBW "
                                      "C_NKB C_PART C_NBRLO C_NKR C_INVN", at=1)
O_BF16, O_BFP16, O_RES, O_QKV, O_SITU = GEMM.values("O_BF16 O_BFP16 O_RES O_QKV O_SITU", of="out")
H_KIND, H_SCALE = 64, 65  # (O_QKV: words of the pass's vectors, in the second: the pass's kind, its scale (fp32))
QKV_Q, QKV_V, QKV_K = 1, 2, 3
EPS = 1e-6  # (the RMS norms': MOSS-Image's, the heads' q_norm / k_norm and the blocks')
SITU_LB = 25.0  # (O_SITU's linear beta: MOSS-Image's)
C_WALKLO = GEMM.block("C_WALKLO", 7, at=24)
C_WALKS = GEMM.block("C_WALKS", 21, at=32)
C_PHASE = GEMM.block("C_PHASE", 8, at=53)
ATTN = CMD.kind("attn")
A_ROLE, A_NPASS, A_NKB, A_MASKED = ATTN.words("A_ROLE A_NPASS A_NKB A_MASKED", at=1)
A_MASK = ATTN.block("A_MASK", 32, at=32)
NOP = CMD.kind("nop")
N_JUNK = NOP.word("N_JUNK", at=1)
CONV = CMD.kind("conv")
(V_NKC, V_NRT, V_NCT, V_NPASS, V_BS0, V_NX, V_RES, V_NTC, V_R, V_G, V_J, V_LG, V_Q, V_REM, V_H, V_HALO, V_ST,
 V_OUT) = CONV.words("V_NKC V_NRT V_NCT V_NPASS V_BS0 V_NX V_RES V_NTC V_R V_G V_J V_LG V_Q V_REM V_H V_HALO V_ST V_OUT",
                     at=1)
OUT_P, OUT_K, OUT_VT = CONV.values("OUT_P OUT_K OUT_VT", of="vout")
GNA = CMD.kind("gna", extends=(CONV,))
G_NST, G_GS, G_INVN, G_EPS, G_SILU = GNA.words("G_NST G_GS G_INVN G_EPS G_SILU")
VATT = CMD.kind("vatt", extends=(ATTN,))
VA_NTC, VA_LG, VA_Q, VA_REM = VATT.words("VA_NTC VA_LG VA_Q VA_REM")
MASKED = -65536.0  # (a masked key's score offset: K_ATTN's past the sequence, K_VATT's past a row's pixels)
# (the page whose entry ``{P}_ext_<name>`` runs a command kind)
PAGES = {K_GEMM: "gemm", K_GEMMF: "gemmf", K_QKV: "qkv", K_SITU: "situ", K_ATTN: "attn", K_CONV: "conv",
         K_GNA: "gna", K_VATT: "vatt"}
ATT_T = 8  # (K_ATTN raises a pair's references where a vexp2(S - m) reaches 2^ATT_T: chord2's P is accurate to 3.6%
# for |S - m| <= 8, ``kmath.exponent``, and few scores pass the references, so MOSS-Image's attention outputs are as
# accurate as with a threshold of 2 (1.2%); a raise (~1200 cycles, which the other cores of its key blocks wait for)
# comes in 0.2% of a pair's blocks instead of 11% (random scores))
VEC_WORDS = 320  # (the pass's vectors in the workspace, after the command: bf16 [3][128], fp32 [128])
assert 2 * SITU_TABLE <= 4 * VEC_WORDS  # (O_SITU's table over the pass's vectors, read by then)
WS_COL = CMD_WORDS + VEC_WORDS  # (the workspace word holding the core's column: the transaction writes it, ``seq``)


def consts() -> dict[str, int]:
    """The command words and values the core's kernels take."""
    return CMD.consts(GEMM, ATTN, NOP, CONV, GNA, VATT)


P = kernel_prefix("dit")  # (the kernels' names: ``kernel_source``)
WINS = ("mac", "macl", "epi", "pass", "pass0", "passl", "gemm", "nomac", "attn", "ablk", "apair", "apre", "aout",
        "noatt", "noraise", "araise")  # (pass0 / passl: a tile's first / last pass, macl: the last pass's MAC calls;
# nomac: no MAC, an ablation; attn: an attention command, ablk: its key blocks, apair: a block's arithmetic (no lock
# waits), apre: a pass's start to its first block's data, aout: its epilogue, araise: a pair's raises (their count and
# cycles); noatt: the whole command without the blocks' arithmetic, noraise: without raises after a pass's first block,
# ablations)

_SRC = templating.load("artlite/dit/core.cc.jinja")


@functools.cache
def _macs() -> tuple[str, str, str]:
    from . import design as d
    return (render_mac(name=f"{P}_macb", k=d.KT, nbr_arg=True, pats=True, c_row=512),
            render_mac(name=f"{P}_macf", k=d.KT, f32=True, nbr_arg=True, pats=True, c_row=512),
            render_mac(name=f"{P}_macc", k=d.KT, f32=True, nbr_arg=True, pats=True, c_row=128))


def source(*, win: str = "") -> str:
    from . import design as d
    assert win in ("",) + WINS, win
    macb, macf, macc = _macs()
    assert paging.header() not in (K_NOP, K_GEMM, K_ATTN, K_QKV, K_GEMMF, K_SITU, K_CONV, K_GNA, K_VATT), \
        "a command kind reads as a page"
    return _SRC.render(p=P, macb=macb, macf=macf, macc=macc, win=win, CMD_WORDS=CMD_WORDS, VEC_WORDS=VEC_WORDS, Q=d.Q,
                       pager=paging.source(P, wake=d.L_WAKE, send=d.L_SEND, nslots=4), header=paging.header(),
                       lock_base=paging.LOCK_BASE, L_DONE=d.L_DONE, PAGES=PAGES,
                       OCH=d.OCH, M_BF16=d.M_BF16, C_HALF=d.C_HALF, WS=d.WS, AB=d.AB, R2=d.L1["r2"], WS_COL=WS_COL, A_OBJ=d.A_OBJ,
                       ATT_P=d.ATT["p"], ATT_L=d.ATT["l"], ATT_QP=d.ATT_QP, ATT_T=ATT_T, MASKED=MASKED, ch2c=CHORD2_C,
                       H_KIND=H_KIND, H_SCALE=H_SCALE, QKV_V=QKV_V, QKV_K=QKV_K, EPS=EPS, SITU_LB=SITU_LB, **consts())
