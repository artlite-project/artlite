"""The DFlash2 block drafter's cores (``decode.dflash.overlay``): a separate design on the shared decode overlay
(``decode.design``, 8 slots: the main and helper cores as in every model), in a dedicated hardware context, with

- the conv core (c, 2), which holds the block's residual: res [k block XK][slot 8][8] fp32 of the column's H8 = hidden / COLS
  channels (``DFlashShape``: Qwen3.8 27B's drafter 640, Flint's 256). It
  emits x for the next normed phase, computes conv-in from res, the phase's rows (dyn) and the norm's sums of squares (``sq``,
  the helper's, in this core's memory), conv-out from the K-group sums of an output phase, into res. A group of 16 channels
  and its 2 + 2 taps' coefficients stay in one column: dyn's rows are the column's own (``dflash.conv_rows``).
- the attention core (c, 5): a KV head per column, its 4 query heads as octets of the 8 slots' rows (``attn``'s one-pass form: an
  MMUL panel of 8 rows, single bfp16 Q and P), non-causal over the block.

Per block position p + s a row attends to the ``window`` positions up to its own and to the whole block. A KV head's cache (the
buffer DKV) keeps closed records only, immutable, in a ring (``DFlashShape.ring``) of A objects, one per 32 positions (the prefill's
chunks start at multiples of it): [K | V] of 4 records, both in pairs [d-block][record 2] (``decode.kv``, kp = 1). The positions past the last closed record (at most 7 of the sequence, then the block's 8: always
inside two records) are one A object, the open object: exact rows [K | V][record & 1][d-block 16][position 8][8] bf16. The block's
K and V go into the core's copy of it and nowhere else; an injection (rows of the verified tokens) writes the object back, and a
record it closes into the ring, as K and V panels.

A step of the core (the F_ATT object, its rope object, the layer's norms, a q object per slot): the open object first, its pair of
records scored and added (the rows' references m are their maxima there: each row's own position is in it), then the ring's objects in
position order: scores, P, y += P V. The window's edge and the ring's slots past the closed records are
masked per lane (P exactly 0). At the end o = y / l goes to the main core (R), which relays it to C.

Conv core objects (``F_CV``, for the others an object of another core; ``M_CVOP``):

- ``CV_LOAD``: payload objects of res (fp32 [k block][slot 8][8]), the block's input rows; then x goes out (``M_CVNE`` D objects);
- ``CV_IN``: the object's payload [w H8 | b0 H8 | b1 H8] bf16 (the norm's weights, the conv's base of side 0, tap 0 and 1), then one
  object of dyn [slot 8][DYN_ROWS] bf16 (rows [side 2][tap 2][GROUPS]: side 1's stay for ``CV_OUT``): the phase's input x from res, x =
  res w / rms, out_s = (b0 + d0_s) x_s + (b1 + d1_s) x_(s - 1) as bf16 x on D;
- ``CV_OUT``: the payload [b0 H8 | b1 H8], then objects of y ([k block][slot 8][8] bf16, 32 k blocks each): res += (b0 + d0_s) y_s +
  (b1 + d1_s) y_(s - 1), then x from res on D.

A DSpine drafter (``DSpineConfig``: no conv, a causal block, a code write after every layer) has the residual core in the conv
core's place: res as the conv core's, the attention core causal in its open pair (a row up to its own position), and its objects
(``M_CVOP``):

- ``RS_LOAD``: payload objects of res, then x on D (``DK`` k blocks a D object);
- ``RS_ADD``: objects of y as ``CV_OUT``'s: res += y, then x on D; one more D object (``M_CVNE``) with the slots' sums of squares
  of the column's res (fp32 [slot 8]): the code write's rms is the columns' sums';
- ``RS_MSG``: the payload [b | sp | vp] fp32 of the column's ``RQ`` rank dims (the gate's bias, the anchor's G_p and A of its code),
  then the gate rows [slot 8][q RQ | s RQ | v RQ] bf16 (the pack phase's), then the columns' sums of squares [column 8][slot 8]:
  one D object of m_t = sigmoid(q_t + s_(t - 1) + b) v_(t - 1) rms_t ([k block RQ / 8][slot 8][8] bf16; slot 0, the anchor's
  row, none; slot 1's predecessor the anchor), the write phase's x.

On the decode design of 16 slots (``DFlashShape(slots=16)``, ``overlay.DSpine16Overlay``: a block of 16 in one pass) the
residual lives in the memtile, as the model's does (``decode.design``'s "Designs of 16 slots"), and the residual core keeps
two jobs:

- ``RS_SQ``: the input objects of a phase flagged F_SQ (the read: x of the layer's output) squared into the slots' sums by
  lane (fp32 [128], from its first K group on): every column sees the whole input, so no column sums are exchanged;
- ``RS_MSG`` of the block's 16 rows at once: the payload [b | sp | vp], the gate rows [slot 16][q | s | v] in two objects,
  then (``M_CVNE``) D objects of m, write's x [k block RQ / 8][slot sp][8] bf16 (``M_CVC``: the rows; slot 1's predecessor
  the anchor).
"""

import numpy as np
from aie.iron import Buffer, Kernel, ObjectFifo, Worker
from aie.iron.controlflow import forever_, range_
from aie.iron.device import Tile
from ml_dtypes import bfloat16

from artlite.decode.attn256 import (  # (POS_PER_GROUP: an A object of the ring: 4 records [K pairs 2 | V pairs 2])
    FLAGS,
    OBJ_BYTES,
    POS_PER_GROUP,
)
from artlite.decode.design import DecodeOverlayOperator, _Streams
from artlite.decode.kv import Records
from artlite.decode.protocol import C_LEN, M_MODEL, META, PHASE, W_IN, XMETA, XPAY, max_k_of
from artlite.model_config import DFlashConfig, DSpineConfig
from artlite.operators import templating
from artlite.operators.bfp16 import PANEL_BYTES
from artlite.operators.design import COLS
from artlite.operators.l1_layout import REGION
from artlite.operators.util import Attr, regions
from artlite.operators.words import WordMap

HD, QC, QH = 128, 4, 8 * 128  # (a head's dims, the query heads per column, the rows' stride of an octet)
ND = HD // 8
REC = Records(HD, 1)
REC_K, REC_V, ROWS_B = REC.k_bytes, REC.v_bytes, REC.rows_bytes
MAX_CHUNK = 2048  # a prefill chunk's positions at most (the default: ``DFlashShape``'s)
MAX_PADDING = 256  # a prefill chunk's padding rows at most (they write records too: over the ring's oldest slots, not the
# window's; the default)
OPEN_BYTES = 4 * ROWS_B  # the open object's rows
PAIR = 2 * REC_K  # a pair of records
PO = 288  # an octet's P panels of 4 records
CHUNK = 4 * PO  # the 4 octets' P panels of 4 records
CV_LOAD, CV_IN, CV_OUT = range(3)
RS_LOAD, RS_ADD, RS_MSG, RS_SQ = range(4)  # (a DSpine drafter's residual core)
D_BYTES = 2048  # a conv core's D object: 16 k blocks of x (a residual core's: ``D_SPINE``, 4: the columns' sums of squares, one
# such object each, are one X object's payload)
D_SPINE = 512
# metadata words: a conv core's object (``CONV``: the flag ``F_CV``, the op and the objects' count) and an attention step's first
# object (``ATT``: ``decode.attn256.F_ATT``)
CONV = XMETA.kind("dflash conv")
F_CV = CONV.flag("F_CV", 11)  # M_FLAGS of a conv core's object
F_SQ = CONV.flag("F_SQ", 17)  # (16 slots) a main phase whose input objects the residual core sums the slots' squares of (RS_SQ)
M_CVOP, M_CVNE = CONV.words("M_CVOP M_CVNE", at=M_MODEL)
M_CVC = CONV.word("M_CVC")  # (16 slots: RS_MSG) the block's rows
ATT = XMETA.kind("dflash attention")
# (M_INJ: 0 a block, 1 an injection of a verify's rows, 2 one of a block's own rows from its q objects: a block of 16's part a
# written back as the sequence's, part b's window, ``overlay.DSpine16Overlay``)
M_POS, M_INJ, M_KEEP, M_ANOBJ, M_G0 = ATT.words("M_POS M_INJ M_KEEP M_ANOBJ M_G0", at=M_MODEL + 2)
# conv core state words (the first ones are trip counts of its program)
CONV_STATE = WordMap("conv core state", 16)
V_NSKIP, V_NOBJ, V_NE, V_OP, V_I, V_IE, V_C, V_SP = CONV_STATE.common.words("V_NSKIP V_NOBJ V_NE V_OP V_I V_IE V_C V_SP", at=0)
# attention core state words (the first ones are trip counts of its program)
STATE_WORDS = 32
STATE = WordMap("attention core state", STATE_WORDS)
(A_NNO, A_NXN, A_NXSKIP, A_NASKIP, A_NSTEP, A_NQ, A_NE1, A_NOBJ, A_NE, A_XL, A_LPER, A_P, A_S, A_INJ, A_KEEP, A_I, A_G0, A_QS,
 A_EIDX, A_SOFT, A_NRM, A_ROPE, A_KO, A_VO) = STATE.common.words(
    "A_NNO A_NXN A_NXSKIP A_NASKIP A_NSTEP A_NQ A_NE1 A_NOBJ A_NE A_XL A_LPER A_P A_S A_INJ A_KEEP A_I A_G0 A_QS A_EIDX "
    "A_SOFT A_NRM A_ROPE A_KO A_VO", at=0)
STACK = 1600
V_STACK = 1024
NE_BLOCK = QC * ND  # R objects of a block's o
NE_INJ = (OPEN_BYTES + 2 * REC_K) // (2 * C_LEN)  # R objects of an injection: the open object, a record's K and V panels

def consts() -> dict[str, int]:
    """The words and flags the drafter's cores' kernels take: the metadata words of their objects and their state words."""
    return XMETA.consts(PHASE, CONV, ATT, FLAGS) | CONV_STATE.consts() | STATE.consts()


_CONV = templating.load("artlite/decode/dflash/core.conv.cc.jinja")

_RES = templating.load("artlite/decode/dflash/core.res.cc.jinja")

_ATT = templating.load("artlite/decode/dflash/core.att.cc.jinja")


class DFlashShape:
    """The cores' sizes for a drafter ``cfg`` (8 KV heads of 128, 4 query heads per KV head; hidden a multiple of COLS 32:
    ``h8`` channels a column, ``xk`` k blocks of them, ``groups`` conv groups, ``dyn_rows`` dyn's rows per slot: whole C
    objects of its 4 groups; ``ne``, ``y_objs``, ``nobj_r``: D objects of a column's x, X objects of its y and of its res),
    the conv and attention workspaces, the ring of groups a window spans; ``a_bytes``: the objects' size (the model's tile
    size: the drafter's head reads the model's LM tiles); ``max_chunk``, ``max_padding``: the model's prefill chunks' and
    their padding rows' at most (the ring's room: Flint's chunks of up to 8192 tokens and 2048 of padding). A DSpine
    drafter's (``spine``): the residual core's sizes (``d_bytes`` its D objects, ``rq`` a column's rank dims), no conv, a
    causal block of 8 of its positions (``slots`` 16: the residual core of a design of 16 slots, the module docstring)."""

    def __init__(self, cfg: DFlashConfig | DSpineConfig, *, a_bytes: int = OBJ_BYTES, max_chunk: int = MAX_CHUNK,
                 max_padding: int = MAX_PADDING, slots: int = 8):
        self.spine = isinstance(cfg, DSpineConfig)
        self.slots = slots
        assert slots == 8 or self.spine, slots
        assert cfg.head_dim == HD and cfg.kv_heads == COLS and cfg.heads == QC * COLS and cfg.hidden % (COLS * 32) == 0
        self.h8 = cfg.hidden // COLS
        self.xk = self.h8 // 8
        if self.spine:
            assert cfg.block >= 8 and cfg.rank % (8 * COLS) == 0 and 3 * cfg.rank // COLS * 8 * 2 <= XPAY, cfg
            assert COLS * D_SPINE <= XPAY and cfg.rank // COLS * 8 * 2 % D_SPINE == 0
            self.d_bytes, self.rq = D_SPINE, cfg.rank // COLS
            self.groups = self.dyn_rows = 0
        else:
            assert cfg.block == 8 and cfg.conv_kernel == 2 and cfg.conv_group == 16, cfg
            self.d_bytes, self.rq = D_BYTES, 0
            self.groups = self.h8 // 16
            self.dyn_rows = -(-4 * self.groups // C_LEN) * C_LEN
            assert 3 * self.h8 * 2 <= XPAY and 8 * self.dyn_rows * 2 <= XPAY
        self.dk = self.d_bytes // (2 * 8 * 8)  # (k blocks of a D object)
        self.ne = self.xk * 2 * 8 * 8 // self.d_bytes
        self.y_objs = -(-self.xk * 128 // XPAY)
        self.nobj_r = -(-self.xk * 8 * 8 * 4 // XPAY)
        assert 4 * PAIR <= a_bytes and OPEN_BYTES <= a_bytes and self.xk * 2 * 8 * 8 % self.d_bytes == 0
        assert 8 * 128 * 4 <= XPAY
        self.cfg, self.a_bytes = cfg, a_bytes
        self.window = cfg.window
        # (objects: a window's closed records in distinct ones, what a chunk's padding rows overwrite past them)
        self.max_chunk, self.max_padding = max_chunk, max_padding
        self.ring = -(-(cfg.window + 8 + max_padding) // POS_PER_GROUP) + 1
        self.over = max_chunk // POS_PER_GROUP  # (objects past the ring that a prefill chunk's writes reach)
        self.sets = 2 * QC
        self.eps = cfg.rms_norm_eps

    def conv_workspace(self) -> dict[str, int]:
        """The conv core's workspace: state words, res, the constants of an object, dyn, the slots' 1 / rms (a residual
        core's: state words, res, an RS_MSG's constants, gate rows and the columns' sums of squares, the messages)."""
        if self.spine:
            rq = self.rq
            if self.slots == 16:  # (the residual in the memtile: RS_SQ and RS_MSG alone, 16 rows at once)
                return regions([("st", 4 * 16), ("cs", 4 * 3 * rq), ("rows", 2 * 16 * 3 * rq), ("sq", 4 * 128),
                                ("m", 4 * 16 * rq)])
            return regions([("st", 4 * 16), ("res", 4 * 8 * 8 * self.xk), ("cs", 4 * 3 * rq), ("rows", 2 * 8 * 3 * rq),
                            ("psq", 4 * 8 * COLS), ("m", 4 * 8 * rq)])
        return regions([("st", 4 * 16), ("res", 4 * 8 * 8 * self.xk), ("cs", 2 * 3 * self.h8), ("dyn", 2 * 8 * self.dyn_rows),
                        ("ir", 4 * 64)])

    def workspace(self) -> dict[str, int]:
        """The attention core's workspace. y: per set its blocks [db][row 4 x 8] fp32, then l (before the panels: the q rows
        [row][HD] fp32); sc: per octet the scores of 4 records [set 2][record 4][32] (before the cache: a row's K); pp: their P
        panels, [octet][P 4]; qa0, qa1: the Q panels [d-block][octet 2]."""
        return regions([("st", 4 * STATE_WORDS), ("y", 4 * 32 * (ND + 1) * self.sets), ("ml", 4 * 64 * self.sets),
                        ("sc", 4 * 128 * self.sets), ("pp", CHUNK), ("qa0", 2 * PANEL_BYTES * ND), ("qa1", 2 * PANEL_BYTES * ND)])

    def ext(self) -> dict[str, int]:
        """Regions in the main core's idle memory, past its residual: offsets from there."""
        return regions([("nrm", 4 * 2 * HD), ("rope", 4 * 128 * 8), ("ko", PAIR), ("vo", PAIR)])

    def render(self, p: str, *, tail: int, nx_per_norm: int) -> str:
        e = self.ext()
        at = [(A_NRM, tail + e["nrm"]), (A_ROPE, tail + e["rope"]), (A_KO, tail + e["ko"]), (A_VO, tail + e["vo"])]
        v = dict(p=p, a=Attr(self.workspace()), v=Attr(self.conv_workspace()), at=at, QC=QC, SETS=self.sets, HD=HD, ND=ND, PO=PO, CHUNK=CHUNK,
                 PAIR=PAIR, REC_K=REC_K, REC_V=REC_V, ROWS_B=ROWS_B, OPEN_BYTES=OPEN_BYTES, C_LEN=C_LEN, eps=repr(self.eps),
                 WINDOW=self.window, META=META, XPAY=XPAY, H8=self.h8, XK=self.xk, NX_PER_NORM=nx_per_norm, GROUPS=self.groups,
                 DYN_ROWS=self.dyn_rows, H=self.cfg.hidden,
                 NO_OBJ=NE_BLOCK, NE_INJ=NE_INJ, CV_LOAD=CV_LOAD, CV_IN=CV_IN, CV_OUT=CV_OUT, SLOTS=self.slots,
                 **consts())
        if self.spine:
            v |= {"RQ": self.rq, "DK": self.dk, "DB": self.d_bytes, "RS_LOAD": RS_LOAD, "RS_ADD": RS_ADD, "RS_MSG": RS_MSG, "COLS": COLS,
                  "RS_SQ": RS_SQ, "W_IN": W_IN}
            return _RES.render(**v) + _ATT.render(**v, CAUSAL=True)
        return _CONV.render(**v) + _ATT.render(**v, CAUSAL=False)


class DFlashOperator(DecodeOverlayOperator):
    """The drafter's design (module docstring): ``rows``: {tile format: rows per tile} of tiles of ``tile_bytes``; ``shape``: its
    cores' sizes."""

    PREFIX = "dfl"
    META_KINDS = (FLAGS, CONV, ATT)  # (the conv and attention cores')
    COMPACT = ("BFP16", "Q6_K")  # (a DSpine drafter's code writes: their main core's 336 B of program memory past DFlash2's)
    A_FWD = 2
    LENDS_WS = True
    CONV_ROW, ATTN_ROW = 2, 5
    CONV_AT = REGION  # (the conv workspace: regions 1 .. 3, below the helper's scratch)

    def __init__(self, *, hidden: int, rows: dict[str, int], shape: DFlashShape, tile_bytes: int = OBJ_BYTES, eps: float = 1e-6,
                 slots: int = 8, paged: tuple[str, ...] = (), rows_bytes: int = 0):
        """slots 16 (a DSpine drafter's block of 16 in one pass, ``overlay.DSpine16Overlay``): the design of 16 slots (its
        row windows' memtile rows buffer of ``rows_bytes``; ``paged`` formats), the residual in the memtile."""
        self.shape = shape
        self.relay = True
        kw = {"max_k": max_k_of(16), "rows_bytes": rows_bytes} if slots == 16 else {}
        super().__init__(hidden=hidden, rows=rows, tile_bytes=tile_bytes, eps=eps, nsb=4, slots=slots, packed=True, bcast=True,
                         paged=paged, **kw)

    def _extra_src(self, p: str) -> str:
        W = self.workspace()
        assert W["size"] - W["inv"] >= self.shape.ext()["size"], W
        return self.shape.render(p, nx_per_norm=self.nx_per_norm, tail=W["inv"])

    @property
    def d_cols(self) -> list[int]:
        return list(range(COLS))

    def _pins(self) -> dict[str, int]:
        return {f"{self.PREFIX}_vws{c}": self.CONV_AT for c in range(COLS)}

    def _x_rows(self) -> tuple[int, ...]:
        return (self.CONV_ROW, self.ATTN_ROW)

    def _extra_workers(self, s: _Streams) -> tuple[list[Worker], list[tuple[int, ObjectFifo]]]:
        p, P, sh = s.p, self.PREFIX, self.shape
        bf, i32 = np.dtype[bfloat16], np.dtype[np.int32]
        x_ty, a_ty = s.x_ty, s.a_ty
        VW, AW = sh.conv_workspace(), sh.workspace()
        vws_ty = np.ndarray[(VW["size"] // 4,), i32]
        aws_ty = np.ndarray[(AW["size"] // 4,), i32]
        mws_ty = np.ndarray[(self.workspace()["size"] // 4,), i32]
        d_ty = np.ndarray[(sh.d_bytes // 2,), bf]
        sq_ty = np.ndarray[(8 * self.slots,), np.dtype[np.float32]]
        i_v, i_a = VW["st"] // 4, AW["st"] // 4
        k_vbegin = Kernel(f"{p}_vbegin", "kernel.o", [x_ty, vws_ty])
        k_vobj = Kernel(f"{p}_vobj", "kernel.o", [x_ty, vws_ty])
        k_vout = Kernel(f"{p}_vout", "kernel.o", [vws_ty, d_ty] if sh.spine else [vws_ty, d_ty, sq_ty])
        k_abegin = Kernel(f"{p}_abegin", "kernel.o", [x_ty, aws_ty, mws_ty])
        k_anb = Kernel(f"{p}_anb", "kernel.o", [aws_ty])
        k_arope = Kernel(f"{p}_arope", "kernel.o", [x_ty, aws_ty])
        k_anorm = Kernel(f"{p}_anorm", "kernel.o", [x_ty, aws_ty])
        k_aq = Kernel(f"{p}_aq", "kernel.o", [x_ty, aws_ty, a_ty])
        k_aopen = Kernel(f"{p}_aopen", "kernel.o", [aws_ty, a_ty])
        k_aobj = Kernel(f"{p}_aobj", "kernel.o", [a_ty, aws_ty])
        k_aend = Kernel(f"{p}_aend", "kernel.o", [aws_ty])
        k_aemit = Kernel(f"{p}_aemit", "kernel.o", [aws_ty, s.r_ty])
        k_aemit1 = Kernel(f"{p}_aemit1", "kernel.o", [aws_ty, s.r_ty, a_ty])

        def conv_fn(x_f, d_f, vbegin, vobj, vout, ws, sq):
            for _ in forever_():
                x = x_f.acquire(1)
                vbegin(x, ws)
                x_f.release(1)
                for _ in range_(ws[i_v + V_NSKIP]):
                    x_f.acquire(1)
                    x_f.release(1)
                for _ in range_(ws[i_v + V_NOBJ]):
                    x = x_f.acquire(1)
                    vobj(x, ws)
                    x_f.release(1)
                for _ in range_(ws[i_v + V_NE]):
                    d = d_f.acquire(1)
                    vout(ws, d, sq)
                    d_f.release(1)

        def res_fn(x_f, d_f, vbegin, vobj, vout, ws):
            for _ in forever_():
                x = x_f.acquire(1)
                vbegin(x, ws)
                x_f.release(1)
                for _ in range_(ws[i_v + V_NSKIP]):
                    x_f.acquire(1)
                    x_f.release(1)
                for _ in range_(ws[i_v + V_NOBJ]):
                    x = x_f.acquire(1)
                    vobj(x, ws)
                    x_f.release(1)
                for _ in range_(ws[i_v + V_NE]):
                    d = d_f.acquire(1)
                    vout(ws, d)
                    d_f.release(1)

        def attn_fn(a_f, x_f, r_f, abegin, anb, arope, anorm, aq, aopen, aobj, aend, aemit, aemit1, ws, mws):
            for _ in forever_():
                x = x_f.acquire(1)
                abegin(x, ws, mws)
                x_f.release(1)
                for _ in range_(ws[i_a + A_NNO]):  # (a main core's normed phase: as it consumes them)
                    a_f.acquire(1)
                    anb(ws)
                    for _ in range_(ws[i_a + A_NXN]):
                        x_f.acquire(1)
                        x_f.release(1)
                    a_f.release(1)
                for _ in range_(ws[i_a + A_NXSKIP]):
                    x_f.acquire(1)
                    x_f.release(1)
                for _ in range_(ws[i_a + A_NASKIP]):
                    a_f.acquire(1)
                    a_f.release(1)
                for _ in range_(ws[i_a + A_NSTEP]):
                    x = x_f.acquire(1)
                    arope(x, ws)
                    x_f.release(1)
                    x = x_f.acquire(1)
                    anorm(x, ws)
                    x_f.release(1)
                    a = a_f.acquire(1)  # the open object
                    for _ in range_(ws[i_a + A_NQ]):
                        x = x_f.acquire(1)
                        aq(x, ws, a)
                        x_f.release(1)
                    aopen(ws, a)
                    for _ in range_(ws[i_a + A_NE1]):
                        r = r_f.acquire(1)
                        aemit1(ws, r, a)
                        r_f.release(1)
                    a_f.release(1)
                    for _ in range_(ws[i_a + A_NOBJ]):
                        a = a_f.acquire(1)
                        aobj(a, ws)
                        a_f.release(1)
                    aend(ws)
                    for _ in range_(ws[i_a + A_NE]):
                        r = r_f.acquire(1)
                        aemit(ws, r)
                        r_f.release(1)

        workers, d_fifos = [], []
        for c in range(COLS):
            d_fifos.append((c, ObjectFifo(d_ty, name=f"{P}_D{c}", depth=1)))
            vws = Buffer(vws_ty, name=f"{P}_vws{c}", initial_value=np.zeros(VW["size"] // 4, np.int32), tile=Tile(c, self.CONV_ROW))
            vargs = [s.x_l1[c].cons(depth=1, **s.x_kw), d_fifos[c][1].prod(), k_vbegin, k_vobj, k_vout, vws]
            workers.append(Worker(res_fn if sh.spine else conv_fn, vargs if sh.spine else [*vargs, s.sq[c]],
                                  tile=Tile(c, self.CONV_ROW), stack_size=V_STACK, dynamic_objfifo_lowering=True, while_true=False))
            aws = Buffer(aws_ty, name=f"{P}_aws{c}", initial_value=np.zeros(AW["size"] // 4, np.int32), tile=Tile(c, self.ATTN_ROW))
            workers.append(Worker(attn_fn, [s.a_l1[c].cons(depth=2), s.x_l1[c].cons(depth=1, **s.x_kw), s.r_fifos[c].prod(), k_abegin, k_anb,
                                            k_arope, k_anorm, k_aq, k_aopen, k_aobj, k_aend, k_aemit, k_aemit1, aws, s.ws[c]],
                                  tile=Tile(c, self.ATTN_ROW), stack_size=STACK, dynamic_objfifo_lowering=True, while_true=False))
        return workers, d_fifos
