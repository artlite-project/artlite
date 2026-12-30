"""Qwen4's Engram block (``decode.hc``'s, llama.cpp's PLE) in a prefill chunk, after its layer's combine before the
attention mixer: from the gathered n-gram rows' key and value projections (the "ekv" region's GEMM: EKV, bf16 [token]
[column][pitch], column c's rows [key of stream 0 .. 3 | value] of its H / 8 channels) and the residual x (HX,
``prefill.hc.norm``'s layout), per token and stream t

    s_t = (key_t / rms(key_t)) . (x_t / rms(x_t)) gamma_q gamma_k / sqrt(H),  g_t = sigmoid(sign(s_t) sqrt(|s_t|))
    gated_t = g_t value,  normed_t = gated_t / rms(gated_t) gamma_c,
    conv_t[u] = sum_k w_k normed_t[u - 3 (3 - k)]  (4 taps dilated by the n-gram's 3: 9 positions of history),
    x_t += gated_t + silu(conv_t)

and then ``HcNormOperator(mode="norm")`` normalizes the new x for the attention mixer.

``EngramSumsOperator``: column c's partial sums over its channels (dot = key_t . x_t gamma_q gamma_k, |key_t|^2,
|x_t|^2, |value|^2) into ES ([column][stream][token group][dot, kk, xx, vv][token 8] fp32).

``EngramCombineOperator``: core (c, t) runs stream t's channels of column c over the tokens in order: per group of 8
the gates from the 8 columns' sums, then per token the row (gated, normed, the conv from its ring of the last 9
positions' normed rows in L1, silu through kmath's SiLU table of bf16(conv)), x' into HX in place. The ring comes in
before the call's tokens and goes out after the call's last valid token, through EWH: per call j (a sub-chunk) and
(column, stream) a slot [W (the conv's taps [4][H / 8] and gamma_c, fp32) | the call's valid tokens (int32) | pad |
H (the ring: 9 rows [H / 8] fp32, positions oldest first) | pad]: call j reads slot j's and writes its ring after its
last valid token into slot j + 1's H. The host puts the history before the chunk into slot 0 and takes the one after
it from the slot after the last valid token's call (``ring_rows``: the decode's ring, ``decode.hc.HcTransfers``).

Both run on 2 cores a column ((c, 2 + h): stream 2 i + h of an item i of a stream pair, the items' slices shifted by
the pair: ``pair_shift``), each core's input objects through the shim [x_t of 8 tokens | ...] with its one-off objects
first (the sums' gamma_q gamma_k, the combine's slot), its output objects back.

Numerics: the sums in fp32 of bf16 products (x gamma in fp32, as hi + lo); the gate, the norms and the conv in fp32
(``mulff``); x' = x + gated + silu(conv) in fp32, rounded once to bf16.
"""

import numpy as np
from ml_dtypes import bfloat16

from ...array.model import Module
from ...iron import (
    Buffer,
    Kernel,
    ObjectFifo,
    ObjectFifoHandle,
    Program,
    Runtime,
    RuntimeData,
    ScratchpadParameter,
    TaskGroup,
    Worker,
)
from ...iron.device import Tile
from ...iron.taplib import TensorAccessPattern
from ...iron.types import array
from ...operators import templating
from ...operators.base import ArgSpec, ArtcOperator
from ...operators.chain import ChainPart, chained_fill
from ...operators.design import COLS, steps
from ...operators.kernel_source import kernel_prefix
from ...operators.kmath import SILU

_SUMS = templating.load("artlite/prefill/hc/engram_sums.cc.jinja")
_COMB = templating.load("artlite/prefill/hc/engram.cc.jinja")
CH = 256  # a column's channels of a stream (H / 8)
HC = 4  # the hyper-connections' streams
TAPS, HIST = 4, 9  # the conv's taps, its history positions
GQ_ELEMS = 3 * 8 * CH  # bf16 elements of a core's gamma object (the sums' input object: 3 runs of 8 tokens)
W_BYTES = 4 * (TAPS + 1) * CH  # a slot's W: taps, gamma_c (fp32)
EN_AT = W_BYTES // 4  # (the valid tokens' int32 index in the slot's first object)
OBJ = 2 * (2 * 8 * CH) + 4 * 8 * 32  # bytes of a combine input object: x, value (8 tokens), the sums (8 columns)
SLOT = OBJ + 3 * 4096  # bytes of an EWH slot: [W | EN | pad] (an object), then H (3 output objects: the drain's)
assert OBJ == HIST * 4 * CH and W_BYTES + 64 <= OBJ


def pair_shift(buf: str, T: int, H: int = 2048) -> int:
    """Bytes a stream pair's item shifts its slice of ``buf`` (HX, the sums' ES, the slots' EWH, the sums' GQ; EKV's
    keys) by: 2 streams."""
    return {"HX": 2 * 2 * 8 * H, "ES": 2 * 4 * 4 * T, "EWH": 2 * SLOT, "GQ": 2 * 2 * GQ_ELEMS,
            "EK": 2 * 2 * CH}[buf]


class EngramSumsOperator(ArtcOperator):
    """The Engram's partial sums of T tokens, one stream pair (module docstring): HX (from the pair's first stream),
    EKV twice (C rows of COLS ``e_pitch``: a column's keys from ``key_off`` + 256 t, from the pair's first stream; then
    from its start: its value at ``val_off``), GQ (per column and stream a gamma object: gamma_q gamma_k fp32 of its
    channels, then padding) -> ES. ``t_param``: the scratchpad parameter holding T (``prefill.chunks``), which
    the cores' group loop reads: one device for every T (``item_params``)."""

    STACK = 1024
    p = kernel_prefix("es")

    def __init__(self, *, T: int, e_pitch: int, key_off: int, val_off: int, H: int = 2048, hc: int = 4,
                 t_param: str = ""):
        assert T % 8 == 0 and T // 8 <= 64 and H == COLS * CH and hc == 4, (T, H)
        self.T, self.e_pitch, self.key_off, self.val_off, self.H, self.hc = T, e_pitch, key_off, val_off, H, hc
        self.t_param = t_param
        super().__init__()

    def item_params(self) -> dict[str, int]:
        return {self.t_param: self.T} if self.t_param else {}

    def get_arg_spec(self) -> list[ArgSpec]:
        T, H, hc, n_e = self.T, self.H, self.hc, self.T * COLS * self.e_pitch
        return [ArgSpec("in", (T * hc * H,), bfloat16), ArgSpec("in", (n_e,), bfloat16), ArgSpec("in", (n_e,), bfloat16),
                ArgSpec("in", (COLS * hc * GQ_ELEMS,), bfloat16), ArgSpec("out", (2 * COLS * hc * T * 4,), bfloat16)]

    def get_kernel_src(self) -> str:
        return _SUMS.render(p=self.p, C=CH)

    def get_design(self) -> Module:
        T, H, hc, p = self.T, self.H, self.hc, self.p
        n_g = T // 8
        bf = bfloat16
        in_ty = array((GQ_ELEMS,), bf)  # (x, key, value of 8 tokens; the gamma object)
        out_ty = array((64,), bf)  # (a group's 4 x 8 sums, fp32)
        g_ty = array((CH,), np.float32)
        k_g = Kernel(f"{p}_gam", [in_ty, g_ty])
        k_s = Kernel(f"{p}_sums", [in_ty, g_ty, out_ty])
        cores = [(c, h) for c in range(COLS) for h in range(2)]
        fi = {k: ObjectFifo(in_ty, name=f"es_i{k[0]}_{k[1]}", depth=2) for k in cores}
        fo = {k: ObjectFifo(out_ty, name=f"es_o{k[0]}_{k[1]}", depth=2) for k in cores}

        p_t = ScratchpadParameter(self.t_param, np.int32) if self.t_param else None

        def core(f_i: ObjectFifoHandle, f_o: ObjectFifoHandle, kg: Kernel, ks: Kernel, g: Buffer,
                 t_p: ScratchpadParameter | None) -> None:
            a = f_i.acquire(1)
            kg(a, g)
            f_i.release(1)
            for _ in steps(n_g, t_p, 8):
                a, o = f_i.acquire(1), f_o.acquire(1)
                ks(a, g, o)
                f_o.release(1)
                f_i.release(1)

        workers = [Worker(core, [fi[c, h].cons(), fo[c, h].prod(), k_g, k_s, Buffer(g_ty, name=f"es_g{c}_{h}"), p_t],
                          tile=Tile(c, 2 + h), stack_size=self.STACK) for c, h in cores]
        N = COLS * self.e_pitch
        n_x, n_e, n_s = T * hc * H, T * N, 2 * COLS * hc * T * 4

        def seq(X: RuntimeData, EK: RuntimeData, EV: RuntimeData, GQ: RuntimeData, ES: RuntimeData,
                ih: list[ObjectFifoHandle], oh: list[ObjectFifoHandle]) -> None:
            tg = TaskGroup()
            for i, (c, h) in enumerate(cores):
                ih[i].fill(GQ, TensorAccessPattern((COLS * hc * GQ_ELEMS,), (c * hc + h) * GQ_ELEMS,
                                                   [1, 1, GQ_ELEMS // 1024, 1024], [0, 0, 1024, 1]), group=tg)
                chained_fill(ih[i], X, [
                    TensorAccessPattern((n_x,), h * 8 * H + CH * c, [n_g, 1, 8, CH], [8 * hc * H, 0, H, 1]),
                    _part(EK, n_e, c * self.e_pitch + self.key_off + CH * h, n_g, N),
                    _part(EV, n_e, c * self.e_pitch + self.val_off, n_g, N)], tg)
                oh[i].drain(ES, TensorAccessPattern((n_s,), (c * hc + h) * T * 8, [1, 1, n_g, 64], [0, 0, 64, 1]),
                            group=tg, wait=True)
            tg.finish()

        types = [array((s.shape[0],), bf) for s in self.get_arg_spec()]
        rt = Runtime(seq, [*types, [fi[k].prod(tile=Tile(k[0], 0)) for k in cores],
                           [fo[k].cons(tile=Tile(k[0], 0)) for k in cores]])
        return Program(rt, workers=workers).resolve_program()


def _part(src: RuntimeData, n: int, off: int, n_g: int, N: int) -> ChainPart:
    """(a chained fill's part: 8 rows of CH from ``off`` of a buffer of row N per token group)"""
    return ChainPart(src, TensorAccessPattern((n,), off, [n_g, 1, 8, CH], [8 * N, 0, N, 1]))


class EngramCombineOperator(ArtcOperator):
    """The Engram's combine of T tokens (a call: a sub-chunk), one stream pair (module docstring): HX (from the pair's
    first stream), EKV (the value at ``val_off`` of each column's C row of ``e_pitch``), ES (from the pair's first),
    EWH's slots of the call (from the pair's first) -> HX (x', in place), EWH's slots of the next call (H).
    ``t_param``: the scratchpad parameter holding T (``prefill.chunks``), which the cores' group loop and the
    call's valid tokens read: one device for every T (``item_params``)."""

    STACK = 2048
    p = kernel_prefix("ec")

    def __init__(self, *, T: int, e_pitch: int, val_off: int, H: int = 2048, hc: int = 4, eps: float = 1e-6,
                 t_param: str = ""):
        assert T % 8 == 0 and T // 8 <= 64 and H == COLS * CH and hc == 4, (T, H)
        self.T, self.e_pitch, self.val_off, self.H, self.hc, self.eps = T, e_pitch, val_off, H, hc, eps
        self.t_param = t_param
        super().__init__()

    def item_params(self) -> dict[str, int]:
        return {self.t_param: self.T} if self.t_param else {}

    def get_arg_spec(self) -> list[ArgSpec]:
        T, H, hc = self.T, self.H, self.hc
        n_w = COLS * hc * SLOT // 2
        return [ArgSpec("in", (T * hc * H,), bfloat16), ArgSpec("in", (T * COLS * self.e_pitch,), bfloat16),
                ArgSpec("in", (2 * COLS * hc * T * 4,), bfloat16), ArgSpec("in", (n_w,), bfloat16),
                ArgSpec("out", (T * hc * H,), bfloat16), ArgSpec("out", (n_w,), bfloat16)]

    def get_kernel_src(self) -> str:
        return _COMB.render(p=self.p, C=CH, H=self.H, eps=repr(float(np.float32(self.eps))), EN_AT=EN_AT, HIST=HIST,
                            TAPS=TAPS)

    def get_design(self) -> Module:
        T, H, hc, p = self.T, self.H, self.hc, self.p
        n_g = T // 8
        bf, f32, i32 = bfloat16, np.float32, np.int32
        in_ty = array((OBJ // 2,), bf)
        out_ty = array((8 * CH,), bf)  # (x' of 8 tokens; the ring's 4 rows)
        w_ty = array(((TAPS + 1) * CH,), f32)
        ring_ty = array((HIST * CH,), f32)
        row_ty = array((CH,), f32)
        st_ty = array((16,), i32)
        sc_ty = array((64,), f32)
        tb_ty = array((CH,), bf)
        tab = SILU.table_words()
        tab_ty = array((tab.size,), np.uint32)
        k_w = Kernel(f"{p}_w", [in_ty, w_ty, st_ty, np.int32])
        k_h = Kernel(f"{p}_h", [in_ty, ring_ty])
        k_g = Kernel(f"{p}_grp", [in_ty, out_ty, w_ty, ring_ty, row_ty, sc_ty, st_ty, row_ty, row_ty,
                                               tb_ty, tb_ty, tab_ty, tab_ty])
        k_e = Kernel(f"{p}_end", [ring_ty, st_ty, out_ty, np.int32])
        cores = [(c, h) for c in range(COLS) for h in range(2)]
        fi = {k: ObjectFifo(in_ty, name=f"ec_i{k[0]}_{k[1]}", depth=2) for k in cores}
        fo = {k: ObjectFifo(out_ty, name=f"ec_o{k[0]}_{k[1]}", depth=2) for k in cores}

        p_t = ScratchpadParameter(self.t_param, np.int32) if self.t_param else None

        def core(f_i: ObjectFifoHandle, f_o: ObjectFifoHandle, kw: Kernel, kh: Kernel, kg: Kernel, ke: Kernel,
                 w: Buffer, ring: Buffer, junk: Buffer, sc: Buffer, st: Buffer, y: Buffer, z: Buffer, tb: Buffer,
                 ts: Buffer, ta: Buffer, tb2: Buffer, t_p: ScratchpadParameter | None) -> None:
            a = f_i.acquire(1)
            kw(a, w, st, T if t_p is None else t_p.read())
            f_i.release(1)
            a = f_i.acquire(1)
            kh(a, ring)
            f_i.release(1)
            for _ in steps(n_g, t_p, 8):
                a, o = f_i.acquire(1), f_o.acquire(1)
                kg(a, o, w, ring, junk, sc, st, y, z, tb, ts, ta, tb2)
                f_o.release(1)
                f_i.release(1)
            for k in range(3):
                o = f_o.acquire(1)
                ke(ring, st, o, k)
                f_o.release(1)

        def bufs(c: int, h: int) -> list[Buffer]:
            n = f"{c}_{h}"
            return [Buffer(w_ty, name=f"ec_w{n}"), Buffer(ring_ty, name=f"ec_r{n}"), Buffer(row_ty, name=f"ec_j{n}"),
                    Buffer(sc_ty, name=f"ec_sc{n}"), Buffer(st_ty, name=f"ec_st{n}"), Buffer(row_ty, name=f"ec_y{n}"),
                    Buffer(row_ty, name=f"ec_z{n}"), Buffer(tb_ty, name=f"ec_tb{n}"), Buffer(tb_ty, name=f"ec_ts{n}"),
                    Buffer(tab_ty, name=f"ec_ta{n}", initial_value=tab),
                    Buffer(tab_ty, name=f"ec_tc{n}", initial_value=tab)]

        workers = [Worker(core, [fi[c, h].cons(), fo[c, h].prod(), k_w, k_h, k_g, k_e, *bufs(c, h), p_t],
                          tile=Tile(c, 2 + h), stack_size=self.STACK) for c, h in cores]
        N = COLS * self.e_pitch
        n_x, n_e, n_s, n_w = T * hc * H, T * N, 2 * COLS * hc * T * 4, COLS * hc * SLOT // 2

        def seq(X: RuntimeData, E: RuntimeData, ES: RuntimeData, W: RuntimeData, XO: RuntimeData, WO: RuntimeData,
                ih: list[ObjectFifoHandle], oh: list[ObjectFifoHandle]) -> None:
            tg = TaskGroup()
            for i, (c, h) in enumerate(cores):
                s0 = (c * hc + h) * SLOT // 2  # (the core's slot)
                ih[i].fill(W, TensorAccessPattern((n_w,), s0, [1, 1, OBJ // 1024, 1024], [0, 0, 1024, 1]), group=tg)
                xt = TensorAccessPattern((n_x,), h * 8 * H + CH * c, [n_g, 1, 8, CH], [8 * hc * H, 0, H, 1])
                st = TensorAccessPattern((n_s,), h * T * 8, [n_g, 1, COLS, 64], [64, 0, hc * T * 8, 1])
                chained_fill(ih[i], X, [xt, _part(E, n_e, c * self.e_pitch + self.val_off, n_g, N),
                                        ChainPart(ES, st)], tg)
                chained_fill(oh[i], XO, [xt], tg, wait=True)
                oh[i].drain(WO, TensorAccessPattern((n_w,), s0 + OBJ // 2, [1, 1, 6, 1024], [0, 0, 1024, 1]), group=tg,
                            wait=True)
            tg.finish()

        types = [array((s.shape[0],), bf) for s in self.get_arg_spec()]
        rt = Runtime(seq, [*types, [fi[k].prod(tile=Tile(k[0], 0)) for k in cores],
                           [fo[k].cons(tile=Tile(k[0], 0)) for k in cores]])
        return Program(rt, workers=workers).resolve_program()


# ----------------------------------------------------------------------
# Host layouts
# ----------------------------------------------------------------------

def gq_objects(gq: np.ndarray) -> np.ndarray:
    """(COLS hc GQ_ELEMS) bf16 elements as uint8 bytes: per column and stream its gamma object (gamma_q gamma_k: hc H
    fp32, the column's channels of the stream; then zeros)."""
    g = np.asarray(gq, np.float32).reshape(HC, COLS, CH).transpose(1, 0, 2)
    out = np.zeros((COLS, HC, 2 * GQ_ELEMS), np.uint8)
    out[..., :4 * CH] = np.ascontiguousarray(g).view(np.uint8)
    return out.reshape(-1)


def slot_weights(taps: np.ndarray, gc: np.ndarray) -> np.ndarray:
    """(COLS, hc, W_BYTES) uint8: each slot's W, the conv's taps (hc H, TAPS: llama.cpp's conv1d) and gamma_c (hc H) of
    the column's channels of the stream, fp32 [tap][CH] then [CH]."""
    t = np.asarray(taps, np.float32).reshape(HC, COLS, CH, TAPS).transpose(1, 0, 3, 2)
    g = np.asarray(gc, np.float32).reshape(HC, COLS, 1, CH).transpose(1, 0, 2, 3)
    return np.ascontiguousarray(np.concatenate([t, g], 2)).view(np.uint8).reshape(COLS, HC, W_BYTES)


def ring_rows(ring: np.ndarray, p: int, R: int) -> np.ndarray:
    """(COLS, hc, HIST, CH) fp32: the history before position p (positions p - 9 .. p - 1) from the decode's ring
    (``decode.hc.HcTransfers``: [column][stream][class 3][2 R rows][CH] fp32, R its rows per class (``rrows``), position
    u at row u / 3 % R and its mirror R on, of class u % 3)."""
    r = np.asarray(ring).view(np.float32).reshape(COLS, -1, 3, 2 * R, CH)
    u = p - HIST + np.arange(HIST)
    return r[:, :, u % 3, u // 3 % R]


def to_ring(ring: np.ndarray, rows: np.ndarray, p: int, R: int) -> None:
    """The positions p - 9 .. p - 1's rows (COLS, hc, HIST, CH) into the decode's ring of R rows per class
    (``ring_rows``' layout, both copies)."""
    r = ring.view(np.float32).reshape(COLS, -1, 3, 2 * R, CH)
    u = p - HIST + np.arange(HIST)
    keep = u >= 0  # (positions before the sequence: none)
    r[:, :, u[keep] % 3, u[keep] // 3 % R] = rows[:, :, keep]
    r[:, :, u[keep] % 3, u[keep] // 3 % R + R] = rows[:, :, keep]
