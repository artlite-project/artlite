"""The DFlash2 block drafter's cores (``decode.dflash.overlay``): a separate design on the shared decode overlay
(``decode.design``, 8 slots: the main and helper cores as in every model), in a dedicated hardware context, with

- the conv core (c, 2), which holds the block's residual: res [k block XK][slot 8][8] fp32 of the column's H8 = hidden / COLS
  channels (``DFlashShape``: Qwen3.8 27B's drafter 640, Flint's 256). It
  emits x for the next normed phase, computes conv-in from res, the phase's rows (dyn) and the norm's sums of squares (``sq``,
  the helper's, in this core's memory), conv-out from the K-group sums of an output phase, into res. A group of 16 channels
  and its 2 + 2 taps' coefficients stay in one column: dyn's rows are the column's own (``dflash.conv_rows``).
- the attention core (c, 5): the column's QC query heads (``DFlashShape.qc``: 4 of 8 KV heads, a KV head a column; Qwen4's 2
  of 2 KV heads, a KV head per 4 columns) as octets of the 8 slots' rows (``attn``'s one-pass form: an MMUL panel of 8 rows,
  single bfp16 Q and P) over the block, non-causal or causal (``DFlashConfig.causal``: a row up to its own position).

Per block position p + s a row attends to the ``window`` positions up to its own and to the whole block. A KV head's cache (the
buffer DKV) keeps closed records only, immutable, in a ring (``DFlashShape.ring``) of A objects, one per 32 positions (the prefill's
chunks start at multiples of it): [K | V] of 4 records, both in pairs [d-block][record 2] (``decode.kv``, kp = 1). The positions past the last closed record (at most 7 of the sequence, then the block's 8: always
inside two records) are one A object, the open object: exact rows [K | V][record & 1][d-block 16][position 8][8] bf16. The block's
K and V go into the core's copy of it and nowhere else; an injection (rows of the verified tokens) writes the object back, and a
record it closes into the ring, as K and V panels.

A step of the core (the F_ATT object, its rope object, the layer's norms, a q object per slot, of a KV head of several columns then a
K / V object per slot: each column projects its share of the head's K and V rows, ``DFlashImage``, and the host gathers them; every
column of the head keeps its copy of the cache): the open object first, its pair of records scored and added (the rows' references m are their maxima there: each row's own position is in it), then the ring's objects in
position order: scores, P, y += P V. The window's edge and the ring's slots past the closed records are
masked per lane (P exactly 0). At the end o = y / l goes to the main core (R), which relays it to C.

Conv core objects (``F_CV``, for the others an object of another core; ``M_CVOP``):

- ``CV_LOAD``: payload objects of res (fp32 [k block][slot 8][8]), the block's input rows; then x goes out (``M_CVNE`` D objects);
- ``CV_IN``: the object's payload [w H8 | b0 H8 | b1 H8] bf16 (the norm's weights, the conv's base of side 0, tap 0 and 1), then one
  object of dyn [slot 8][DYN_ROWS] bf16 (rows [side 2][tap 2][GROUPS]: side 1's stay for ``CV_OUT``): the phase's input x from res, x =
  res w / rms, out_s = (b0 + d0_s) x_s + (b1 + d1_s) x_(s - 1) as bf16 x on D;
- ``CV_OUT``: the payload [b0 H8 | b1 H8], then objects of y ([k block][slot 8][8] bf16, 32 k blocks each): res += (b0 + d0_s) y_s +
  (b1 + d1_s) y_(s - 1), then x from res on D.

A DSpine drafter (``DSpineConfig``: no conv, a causal block of 16, a code write after every layer) runs on the decode design of
16 slots (``overlay.DSpineOverlay``: a block of 16 in one pass), its residual in the memtile as a model's on that design
(``decode.design``'s "Designs of 16 slots"), the attention core causal in its open pair (a row up to its own position), and the
residual core in the conv core's place, its objects (``M_CVOP``):

- ``RS_SQ``: the input objects of a phase flagged F_SQ (the read: x of the layer's output) squared into the slots' sums by
  lane (fp32 [128], from its first K group on): every column sees the whole input, so no column sums are exchanged;
- ``RS_MSG``: the payload [b | sp | vp] fp32 of the column's ``RQ`` rank dims (the gate's bias, the anchor's G_p and A of its
  code), the gate rows [slot 16][q RQ | s RQ | v RQ] bf16 (the pack phase's) in two objects, then (``M_CVNE``) D objects of
  m_t = sigmoid(q_t + s_(t - 1) + b) v_(t - 1) rms_t, write's x [k block RQ / 8][slot 16][8] bf16 (slot 0, the anchor's row,
  none; slot 1's predecessor the anchor).
"""

import numpy as np
from ml_dtypes import bfloat16

from artlite.decode import counts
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

from ...iron import Buffer, Kernel, ObjectFifo, ObjectFifoHandle, Worker
from ...iron.controlflow import forever_, range_
from ...iron.device import Tile
from ...iron.types import array

HD, QH = 128, 8 * 128  # (a head's dims, the rows' stride of an octet)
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
RS_MSG, RS_SQ = range(2)  # (a DSpine drafter's residual core)
D_BYTES = 2048  # a conv core's D object: 16 k blocks of x
D_SPINE = 512  # a residual core's: two k blocks of m
# metadata words: a conv core's object (``CONV``: the flag ``F_CV``, the op and the objects' count) and an attention step's first
# object (``ATT``: ``decode.attn256.F_ATT``)
CONV = XMETA.kind("dflash conv")
F_CV = CONV.flag("F_CV", 11)  # M_FLAGS of a conv core's object
F_SQ = CONV.flag("F_SQ", 17)  # a main phase whose input objects the residual core sums the slots' squares of (RS_SQ)
M_CVOP, M_CVNE = CONV.words("M_CVOP M_CVNE", at=M_MODEL)
ATT = XMETA.kind("dflash attention")
# (M_INJ: 0 a block, 1 an injection of a verify's rows, 2 one of a block's own rows from its q objects: a block of 16's part a
# written back as the sequence's, part b's window, ``overlay.DSpineOverlay``)
M_POS, M_INJ, M_KEEP, M_ANOBJ, M_G0 = ATT.words("M_POS M_INJ M_KEEP M_ANOBJ M_G0", at=M_MODEL + 2)
# conv core state words (the first ones are trip counts of its program)
CONV_STATE = WordMap("conv core state", 16)
V_NSKIP, V_NOBJ, V_NE, V_OP, V_I, V_IE = CONV_STATE.common.words("V_NSKIP V_NOBJ V_NE V_OP V_I V_IE", at=0)
# attention core state words (the first ones are trip counts of its program)
STATE_WORDS = 32
STATE = WordMap("attention core state", STATE_WORDS)
(A_NNO, A_NXN, A_NXSKIP, A_NASKIP, A_NSTEP, A_NQ, A_NE1, A_NOBJ, A_NE, A_XL, A_LPER, A_P, A_S, A_INJ, A_KEEP, A_I, A_G0, A_QS,
 A_EIDX, A_SOFT, A_NRM, A_ROPE, A_KO, A_VO) = STATE.common.words(
    "A_NNO A_NXN A_NXSKIP A_NASKIP A_NSTEP A_NQ A_NE1 A_NOBJ A_NE A_XL A_LPER A_P A_S A_INJ A_KEEP A_I A_G0 A_QS A_EIDX "
    "A_SOFT A_NRM A_ROPE A_KO A_VO", at=0)
STACK = 1600
V_STACK = 1024
NE_INJ = (OPEN_BYTES + 2 * REC_K) // (2 * C_LEN)  # R objects of an injection: the open object, a record's K and V panels

def consts() -> dict[str, int]:
    """The words and flags the drafter's cores' kernels take: the metadata words of their objects and their state words."""
    return XMETA.consts(PHASE, CONV, ATT, FLAGS) | CONV_STATE.consts() | STATE.consts()


_CONV = templating.load("artlite/decode/dflash/core.conv.cc.jinja")

_RES = templating.load("artlite/decode/dflash/core.res.cc.jinja")

_ATT = templating.load("artlite/decode/dflash/core.att.cc.jinja")


class DFlashShape:
    """The cores' sizes for a drafter ``cfg`` (heads of 128: ``qc`` query heads a column, ``group`` columns per KV head, 1 or
    more: Qwen3.8's 8 KV heads of 4 query heads, Qwen4's 2 of 8; ``ne_block`` R objects of a column's o; hidden a multiple of
    COLS 32: ``h8`` channels a column, ``xk`` k blocks of them, ``groups`` conv groups, ``dyn_rows`` dyn's rows per slot: whole C
    objects of its 4 groups; ``ne``, ``y_objs``, ``nobj_r``: D objects of a column's x, X objects of its y and of its res),
    the conv and attention workspaces, the ring of groups a window spans; ``a_bytes``: the objects' size (the model's tile
    size: the drafter's head reads the model's LM tiles); ``max_chunk``, ``max_padding``: the model's prefill chunks' and
    their padding rows' at most (the ring's room: Flint's chunks of up to 8192 tokens and 2048 of padding). A DSpine
    drafter's (``spine``): the design of 16 slots (``slots``), the residual core's sizes (``d_bytes`` its D objects, ``rq`` a
    column's rank dims), no conv, a causal block of 16 of its positions (the module docstring)."""

    def __init__(self, cfg: DFlashConfig | DSpineConfig, *, a_bytes: int = OBJ_BYTES, max_chunk: int = MAX_CHUNK,
                 max_padding: int = MAX_PADDING):
        self.spine = isinstance(cfg, DSpineConfig)
        self.slots = 16 if self.spine else 8
        self.qc, self.group = cfg.heads // COLS, COLS // cfg.kv_heads
        assert cfg.head_dim == HD and cfg.hidden % (COLS * 32) == 0 and self.qc in (2, 4) and self.qc * COLS == cfg.heads, cfg
        # (a KV head's share of a column's K / V rows is one C object: 2 x HD / 4 = C_LEN)
        assert self.group * cfg.kv_heads == COLS and self.group in (1, 4) and (self.group == 1 or not self.spine), cfg
        self.ne_block = self.qc * ND
        self.h8 = cfg.hidden // COLS
        self.xk = self.h8 // 8
        if self.spine:  # (the gate rows of 16 slots in two X objects, m in whole D objects)
            assert cfg.block >= 16 and cfg.rank % (8 * COLS) == 0 and 16 * 3 * cfg.rank // COLS * 2 <= 2 * XPAY, cfg
            assert cfg.rank // COLS * 16 * 2 % D_SPINE == 0
            self.d_bytes, self.rq = D_SPINE, cfg.rank // COLS
            self.groups = self.dyn_rows = 0
        else:
            assert cfg.block == 8 and cfg.conv_kernel == 2 and cfg.conv_group == 16, cfg
            self.d_bytes, self.rq = D_BYTES, 0
            self.groups = self.h8 // 16
            self.dyn_rows = -(-4 * self.groups // C_LEN) * C_LEN
            assert 3 * self.h8 * 2 <= XPAY and 8 * self.dyn_rows * 2 <= XPAY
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
        self.sets = 2 * self.qc
        self.eps = cfg.rms_norm_eps

    def conv_workspace(self) -> dict[str, int]:
        """The conv core's workspace: state words, res, the constants of an object, dyn, the slots' 1 / rms (a residual
        core's: state words, an RS_MSG's constants, its gate rows, the read's sums of squares, the messages)."""
        if self.spine:
            rq = self.rq
            return regions([("st", 4 * CONV_STATE.size), ("cs", 4 * 3 * rq), ("rows", 2 * 16 * 3 * rq), ("sq", 4 * 128), ("m", 4 * 16 * rq)])
        return regions([("st", 4 * CONV_STATE.size), ("res", 4 * 8 * 8 * self.xk), ("cs", 2 * 3 * self.h8), ("dyn", 2 * 8 * self.dyn_rows),
                        ("ir", 4 * 64)])

    def workspace(self) -> dict[str, int]:
        """The attention core's workspace. y: per set its blocks [db][row 4 x 8] fp32, then l (before the panels: the q rows
        [row][HD] fp32); sc: per octet the scores of 4 records [set 2][record 4][32] (before the cache: a row's K); pp: their P
        panels, [octet][P 4]; qa0, qa1: the Q panels [d-block][octet 2]."""
        qa = [("qa0", 2 * PANEL_BYTES * ND)] + ([("qa1", 2 * PANEL_BYTES * ND)] if self.qc == 4 else [])
        return regions([("st", 4 * STATE_WORDS), ("y", 4 * 32 * (ND + 1) * self.sets), ("ml", 4 * 64 * self.sets),
                        ("sc", 4 * 128 * self.sets), ("pp", CHUNK), *qa])

    def ext(self) -> dict[str, int]:
        """Regions in the main core's idle memory, past its residual: offsets from there."""
        return regions([("nrm", 4 * 2 * HD), ("rope", 4 * 128 * 8), ("ko", PAIR), ("vo", PAIR)])

    def render(self, p: str, *, tail: int, skip: counts.PhaseSkip) -> str:
        """skip: how the cores skip the main core's phases (the design's ``phase_skip``)."""
        e = self.ext()
        at = [(w, tail + e[w]) for w in ("nrm", "rope", "ko", "vo")]  # (the address words' members of {p}_ast)
        v = dict(p=p, a=Attr(self.workspace()), v=Attr(self.conv_workspace()), at=at,
                 ST=STATE.struct(f"{p}_ast", words=STATE_WORDS, prefix="A_"),
                 VST=CONV_STATE.struct(f"{p}_vst", words=CONV_STATE.size, prefix="V_"), QC=self.qc, GQA=self.group > 1, SETS=self.sets, HD=HD, ND=ND, PO=PO, CHUNK=CHUNK,
                 PAIR=PAIR, REC_K=REC_K, REC_V=REC_V, ROWS_B=ROWS_B, OPEN_BYTES=OPEN_BYTES, C_LEN=C_LEN, eps=repr(self.eps),
                 WINDOW=self.window, META=META, XPAY=XPAY, H8=self.h8, XK=self.xk, GROUPS=self.groups,
                 DYN_ROWS=self.dyn_rows, H=self.cfg.hidden,
                 NO_OBJ=self.ne_block, NE_INJ=NE_INJ, CV_LOAD=CV_LOAD, CV_IN=CV_IN, CV_OUT=CV_OUT, SLOTS=self.slots,
                 SKIP_BEGIN=counts.c(skip.begin(), " " * 12), SKIP_ANB=counts.c(skip.anb(), " " * 4),
                 SKIP_INPUTS=counts.c(skip.inputs("nskip"), " " * 8),
                 SKIP_INPUTS_N=counts.c(skip.inputs("n", word=False), " " * 8), **consts())
        assert skip.slots == self.slots and skip.packed, skip
        if self.spine:
            v |= {"RQ": self.rq, "DB": self.d_bytes, "RS_MSG": RS_MSG, "RS_SQ": RS_SQ, "W_IN": W_IN}
            return _RES.render(**v) + _ATT.render(**v, CAUSAL=True)
        return _CONV.render(**v) + _ATT.render(**v, CAUSAL=self.cfg.causal)


class DFlashOperator(DecodeOverlayOperator):
    """The drafter's design (module docstring): ``rows``: {tile format: rows per tile} of tiles of ``tile_bytes``; ``shape``: its
    cores' sizes."""

    PREFIX = "dfl"
    META_KINDS = (FLAGS, CONV, ATT)  # (the conv and attention cores')
    COMPACT = ("Q6_K",)  # (DFlash2's design: its main core 96 B over its program memory with Q6_K's kernel of two sub-blocks
    # an iteration; DSpine's, every format a code page: no faster without it)
    A_FWD = 2
    LENDS_WS = True
    CONV_ROW, ATTN_ROW = 2, 5
    CONV_AT = REGION  # (the conv workspace: regions 1 .. 3, below the helper's scratch)

    def __init__(self, *, hidden: int, rows: dict[str, int], gate_up: tuple[tuple[int, int], ...], shape: DFlashShape,
                 tile_bytes: int = OBJ_BYTES, eps: float = 1e-6, paged: tuple[str, ...] = (), rows_bytes: int = 0):
        """A DSpine drafter's (``shape.slots`` 16): the design of 16 slots, its row windows' memtile rows buffer of
        ``rows_bytes``, ``paged`` formats."""
        self.shape = shape
        self.relay = True
        kw = {"max_k": max_k_of(16), "rows_bytes": rows_bytes} if shape.slots == 16 else {}
        super().__init__(hidden=hidden, rows=rows, tile_bytes=tile_bytes, eps=eps, nsb=4, slots=shape.slots, packed=True,
                         bcast=True, gate_up=gate_up, paged=paged, **kw)

    def _extra_src(self, p: str) -> str:
        W = self.workspace()
        assert W["size"] - W["inv"] >= self.shape.ext()["size"], W
        return self.shape.render(p, tail=W["inv"], skip=self.phase_skip())

    @property
    def d_cols(self) -> list[int]:
        return list(range(COLS))

    def _pins(self) -> dict[str, int]:
        return {f"{self.PREFIX}_vws{c}": self.CONV_AT for c in range(COLS)}

    def _x_rows(self) -> tuple[int, ...]:
        return (self.CONV_ROW, self.ATTN_ROW)

    def _extra_workers(self, s: _Streams) -> tuple[list[Worker], list[tuple[int, ObjectFifo]]]:
        p, P, sh = s.p, self.PREFIX, self.shape
        bf, i32 = bfloat16, np.int32
        x_ty, a_ty = s.x_ty, s.a_ty
        VW, AW = sh.conv_workspace(), sh.workspace()
        vws_ty = array((VW["size"] // 4,), i32)
        aws_ty = array((AW["size"] // 4,), i32)
        mws_ty = array((self.workspace()["size"] // 4,), i32)
        d_ty = array((sh.d_bytes // 2,), bf)
        sq_ty = array((8 * self.slots,), np.float32)
        i_v, i_a = VW["st"] // 4, AW["st"] // 4
        k_vbegin = Kernel(f"{p}_vbegin", [x_ty, vws_ty])
        k_vobj = Kernel(f"{p}_vobj", [x_ty, vws_ty])
        k_vout = Kernel(f"{p}_vout", [vws_ty, d_ty] if sh.spine else [vws_ty, d_ty, sq_ty])
        k_abegin = Kernel(f"{p}_abegin", [x_ty, aws_ty, mws_ty])
        k_anb = Kernel(f"{p}_anb", [aws_ty])
        k_arope = Kernel(f"{p}_arope", [x_ty, aws_ty])
        k_anorm = Kernel(f"{p}_anorm", [x_ty, aws_ty])
        k_aq = Kernel(f"{p}_aq", [x_ty, aws_ty, a_ty])
        k_aopen = Kernel(f"{p}_aopen", [aws_ty, a_ty])
        k_aobj = Kernel(f"{p}_aobj", [a_ty, aws_ty])
        k_aend = Kernel(f"{p}_aend", [aws_ty])
        k_aemit = Kernel(f"{p}_aemit", [aws_ty, s.r_ty])
        k_aemit1 = Kernel(f"{p}_aemit1", [aws_ty, s.r_ty, a_ty])

        def conv_fn(x_f: ObjectFifoHandle, d_f: ObjectFifoHandle, vbegin: Kernel, vobj: Kernel, vout: Kernel,
                    ws: Buffer, *sq: Buffer) -> None:  # (the conv core, or the residual core: no sq)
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
                    vout(ws, d, *sq)
                    d_f.release(1)

        def attn_fn(a_f: ObjectFifoHandle, x_f: ObjectFifoHandle, r_f: ObjectFifoHandle, abegin: Kernel, anb: Kernel,
                    arope: Kernel, anorm: Kernel, aq: Kernel, aopen: Kernel, aobj: Kernel, aend: Kernel, aemit: Kernel,
                    aemit1: Kernel, ws: Buffer, mws: Buffer) -> None:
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
            workers.append(Worker(conv_fn, [s.x_l1[c].cons(depth=1, **s.x_kw), d_fifos[c][1].prod(), k_vbegin, k_vobj, k_vout, vws,
                                            *([] if sh.spine else [s.sq[c]])],
                                  tile=Tile(c, self.CONV_ROW), stack_size=V_STACK, while_true=False))
            aws = Buffer(aws_ty, name=f"{P}_aws{c}", initial_value=np.zeros(AW["size"] // 4, np.int32), tile=Tile(c, self.ATTN_ROW))
            workers.append(Worker(attn_fn, [s.a_l1[c].cons(depth=2), s.x_l1[c].cons(depth=1, **s.x_kw), s.r_fifos[c].prod(), k_abegin, k_anb,
                                            k_arope, k_anorm, k_aq, k_aopen, k_aobj, k_aend, k_aemit, k_aemit1, aws, s.ws[c]],
                                  tile=Tile(c, self.ATTN_ROW), stack_size=STACK, while_true=False))
        return workers, d_fifos
