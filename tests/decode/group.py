"""A 16-slot GEMV phase in row-tile groups (the D16 dataflow's GEMV part, ``tests/decode/test_gemv.py``): two cores as the
decode overlay runs a tile (super-blocks 0, 1 / 2, 3), a step of two lanes of 8 slots (``gemv.render(lanes=)``), the row
tiles in groups of G with each group's K chunks in turn (chunk-major inside a group). The x panels of a chunk (both lanes'
x and sum panels) come into the second core's memory, two chunk objects deep; the first core reads its half there. A
chunk starts with a handshake (the first core's command, the second core's answer with the chunk's address, after its
DMA filled it) and ends with the first core's command (the second core frees the chunk). The first core keeps the
group's partial rows in its memory and puts each row tile out after its last chunk.

``mem``: the chunks come into the memtile once (one shim fill, a memtile lock on its completion) and the memtile sends
them again per group (one memtile BD over the buffer, a task of n_groups runs), into the second core's two chunk
buffers by its own BDs (locks empty / full, taken by its kernels); without it the X stream reads the chunks from DDR
again per group (the harness's X: the chunks repeated per group).

``resid`` (with ``mem``): a residual phase's epilogue as the D16 design keeps the residual, [row tile][slot 16][row 16] fp32
in the memtile: per group the second core's second channel brings the group's window into its memory (two windows deep),
the first core adds the group's rows into it there (a handshake at the group's end gives its address, a second command
says it is done), and the second core's other channel writes it back; the residual goes out at the end (after Y)."""

import numpy as np
from aie.dialects._aie_enum_gen import DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import Module
from aie.iron import (
    Acquire,
    Bd,
    Buffer,
    DmaChannel,
    Flow,
    Kernel,
    Lock,
    ObjectFifo,
    Program,
    Release,
    Runtime,
    TileDma,
    Worker,
)
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile

from artlite.decode.gemv import B_TWO, Chunk, helper_y, render, scr_bytes, tile_rows_of, y_floats
from artlite.formats import FORMATS
from artlite.operators.base import ArgSpec, ArtcOperator

LANES = 2
RW_FLOATS = 16 * 16  # (resid) a row tile's residual window: [slot 16][row 16] fp32
SCR = {"Q4_K": 6144, "Q6_K": 4672}  # a core's GEMV scratch at 8 slots (``gemv.scr_bytes`` covers every format: 9216)
XE, XF = 14, 15  # (mem) the second core's locks of its chunk buffers: empty, full
XR, XW = 60, 61  # (mem) the memtile's locks: the chunks in; the buffer free (a memtile BD takes both or no lock)
RO, RE, RF = 11, 12, 13  # (resid) the second core's locks of its windows: to write back, empty, full
RR, RW, RD, RDW = 56, 57, 58, 59  # (resid) the memtile's: the residual in / free, written back / its drain done


class GroupOperator(ArtcOperator):
    """n_groups x G row tiles over n_kc K chunks of one format, 16 slots as two lanes of 8.

    Args: A (the tiles in the cores' order: per group, per chunk, its G row tiles' tiles), X (per group, per chunk: both
    lanes' x panels, then both lanes' sum panels; resid: then the residual, ``RW_FLOATS`` fp32 per row tile), OUT (per row
    tile its lanes' outputs: [lane][g][slot][r] fp32; resid: then the residual)."""

    def __init__(self, *, fmt: str = "Q4_K", G: int = 4, n_groups: int = 2, n_kc: int = 5, tile_bytes: int = 9280,
                 nsb: int = 4, win: bool = False, mem: bool = False, resid: bool = False):
        """win: event0 / event1 around each core's half tile (the profiling skill's counters); mem: x re-sent by the
        memtile; resid: the residual's windows (module docstring)."""
        self.fmt, self.G, self.n_groups, self.n_kc, self.tile_bytes, self.win = fmt, G, n_groups, n_kc, tile_bytes, win
        self.mem, self.resid = mem or resid, resid
        self.chunk = Chunk(nsb, 8)
        self.rows = tile_rows_of(fmt, tile_bytes, nsb)
        assert self.rows <= 16 and helper_y(fmt, nsb) == 0, (fmt, self.rows)
        self.yn = y_floats(8)  # (a lane's output of a tile: [g][slot 8][r 8])
        self.xc = LANES * (self.chunk.xp + self.chunk.xs)  # (a chunk object)
        super().__init__()

    @property
    def n_rt(self) -> int:
        return self.n_groups * self.G

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec("in", (self.n_rt * self.n_kc * self.tile_bytes,), np.uint8),
                ArgSpec("in", ((1 if self.mem else self.n_groups) * self.n_kc * self.xc + self._rbytes,), np.uint8),
                ArgSpec("out", (self.n_rt * LANES * self.yn + self._rbytes // 4,), np.float32)]

    @property
    def _rbytes(self) -> int:
        return 4 * RW_FLOATS * self.n_rt if self.resid else 0

    def get_kernel_src(self) -> str:
        ch, L, yt = self.chunk, LANES, LANES * self.yn
        fid = FORMATS[self.fmt].fid | B_TWO  # (both lanes)
        return render("grp", [self.fmt], tile_bytes=self.tile_bytes, nsb=ch.nsb, slots=8,
                      lanes=(L, ch.xp, ch.xs, self.yn)) + f"""
extern "C" {{
// (the first core) a group's partial rows to zero, the tile counter
void grp_zero(float *__restrict yg, int32_t *__restrict ws)
{{
    al::zero<{self.G * yt}, 32>(yg);
    ws[1] = 0;
}}

// the chunk's address in the second core's memory (its north neighbour: 0x60000 as the first core sees it)
void grp_chunk(const int32_t *__restrict r, int32_t *__restrict ws)
{{
    ws[0] = r[0] - 0x10000;
    ws[1] = 0;
}}

// the command for the second core (a as it sees it: the first core's memory is its south neighbour's), released before
// the first core's half runs (both halves at once)
void grp_cmd(uint8_t *__restrict a, int32_t *__restrict cmd)
{{
    cmd[0] = (int32_t)(uintptr_t)a - 0x30000;
}}

// the first core's half of tile ws[1] of the chunk into its partial rows
void grp_tile0(uint8_t *__restrict a, int32_t *__restrict ws, uint8_t *__restrict scr, float *__restrict yg)
{{
    uint8_t *x = (uint8_t *)(uintptr_t)ws[0];
    {"event0();" if self.win else ""}
    grp_mmv<0>(a, x, x + {L * ch.xp}, yg + {yt} * ws[1], scr, {fid});
    {"event1();" if self.win else ""}
}}

// the second core's rows of tile ws[1] added; the next tile
void grp_add(const float *__restrict r, int32_t *__restrict ws, float *__restrict yg)
{{
    float *__restrict y = yg + {yt} * ws[1];
    for (int i = 0; i < {yt}; i += 32)
        aie::store_v(y + i, aie::add(aie::load_v<32>(y + i), aie::load_v<32>(r + i)));
    ws[1] = ws[1] + 1;
}}

// row tile ws[1] of the group out
void grp_out(int32_t *__restrict ws, const float *__restrict yg, float *__restrict out)
{{
    al::copy<{yt}, 32>(out, yg + {yt} * ws[1]);
    ws[1] = ws[1] + 1;
}}

void grp_out0(int32_t *__restrict ws)
{{
    ws[1] = 0;
}}

// (resid) the group's window as the first core sees it; its rows added: window [t][slot 16][row 16] += yg [t][lane][g][slot
// 8][r 8]
void grp_rwin(const int32_t *__restrict r, int32_t *__restrict ws)
{{
    ws[2] = r[0] - 0x10000;
}}

void grp_radd(const int32_t *__restrict ws, const float *__restrict yg)
{{
    float *__restrict w = (float *)(uintptr_t)ws[2];
    for (int t = 0; t < {self.G}; t++)
        for (int l = 0; l < {L}; l++)
            for (int g = 0; g < 2; g++)
                for (int k = 0; k < 8; k++) {{
                    float *__restrict pw = w + {RW_FLOATS} * t + 16 * (8 * l + k) + 8 * g;
                    aie::store_v(pw, aie::add(aie::load_v<8>(pw), aie::load_v<8>(yg + {yt} * t + {self.yn} * l + 64 * g + 8 * k)));
                }}
}}

// (resid, the second core) the group's window, once its BD filled it: its address (hs[2]: its index); its write-back
void grp_racq(int32_t *__restrict hs, int32_t *__restrict r)
{{
    acquire_greater_equal({48 + RF}, 1);
    r[0] = hs[3] + {4 * RW_FLOATS * self.G} * hs[2];
}}

void grp_rrel(int32_t *__restrict hs)
{{
    release({48 + RO}, 1);
    hs[2] = hs[2] ^ 1;
}}

void grp_rinit(const uint8_t *__restrict rw, int32_t *__restrict hs)
{{
    hs[2] = 0;
    hs[3] = (int32_t)(uintptr_t)rw;
}}

// (the second core) the chunk's address
void grp_addr(const uint8_t *__restrict x, int32_t *__restrict r)
{{
    r[0] = (int32_t)(uintptr_t)x;
}}

// (mem) the next chunk buffer, once its BD filled it: its address (hs[0]: its index); its release
void grp_xacq(int32_t *__restrict hs, int32_t *__restrict r)
{{
    acquire_greater_equal({48 + XF}, 1);
    r[0] = hs[1] + {self.xc} * hs[0];
}}

void grp_xrel(int32_t *__restrict hs)
{{
    release({48 + XE}, 1);
    hs[0] = hs[0] ^ 1;
}}

void grp_xinit(const uint8_t *__restrict xb, int32_t *__restrict hs)
{{
    hs[0] = 0;
    hs[1] = (int32_t)(uintptr_t)xb;
}}

// its half of the tile the command names (x: the chunk; mem: the address the handshake gave, in r's state)
void grp_tile1(const int32_t *__restrict cmd, const uint8_t *__restrict xo, uint8_t *__restrict scr,
               float *__restrict y{", const int32_t *__restrict hs" if self.mem else ""})
{{
    al::zero<{yt}, 32>(y);
    const uint8_t *x = {"(const uint8_t *)(uintptr_t)(hs[1] + " + str(self.xc) + " * hs[0])" if self.mem else "xo"};
    {"event0();" if self.win else ""}
    grp_mmv<1>((uint8_t *)(uintptr_t)cmd[0], x + {ch.xp // 2}, x + {L * ch.xp}, y, scr, {fid});
    {"event1();" if self.win else ""}
}}
}}
"""

    def get_mlir_artifact(self) -> Module:
        u8, f32, i32 = np.dtype[np.uint8], np.dtype[np.float32], np.dtype[np.int32]
        L, G, n_kc, ng = LANES, self.G, self.n_kc, self.n_groups
        a_ty = np.ndarray[(self.tile_bytes,), u8]
        x_ty = np.ndarray[(self.xc,), u8]
        y_ty = np.ndarray[(L * self.yn,), f32]
        yg_ty = np.ndarray[(G * L * self.yn,), f32]
        s_ty = np.ndarray[(SCR.get(self.fmt, scr_bytes(8)),), u8]
        w_ty = np.ndarray[(16,), i32]
        k_zero = Kernel("grp_zero", "kernel.o", [yg_ty, w_ty])
        k_chunk = Kernel("grp_chunk", "kernel.o", [y_ty, w_ty])
        k_cmd = Kernel("grp_cmd", "kernel.o", [a_ty, w_ty])
        k_t0 = Kernel("grp_tile0", "kernel.o", [a_ty, w_ty, s_ty, yg_ty])
        k_add = Kernel("grp_add", "kernel.o", [y_ty, w_ty, yg_ty])
        k_out = Kernel("grp_out", "kernel.o", [w_ty, yg_ty, y_ty])
        k_out0 = Kernel("grp_out0", "kernel.o", [w_ty])
        k_addr = Kernel("grp_addr", "kernel.o", [x_ty, y_ty])
        rw_ty = np.ndarray[(2 * 4 * RW_FLOATS * G,), u8]
        k_rwin = Kernel("grp_rwin", "kernel.o", [y_ty, w_ty])
        k_radd = Kernel("grp_radd", "kernel.o", [w_ty, yg_ty])
        k_racq = Kernel("grp_racq", "kernel.o", [w_ty, y_ty])
        k_rrel = Kernel("grp_rrel", "kernel.o", [w_ty])
        k_rinit = Kernel("grp_rinit", "kernel.o", [rw_ty, w_ty])
        hs_t = Tile(0, 3)
        xb_ty = np.ndarray[(2 * self.xc,), u8]
        if self.mem:
            k_t1 = Kernel("grp_tile1", "kernel.o", [w_ty, xb_ty, s_ty, y_ty, w_ty])
            k_xacq = Kernel("grp_xacq", "kernel.o", [w_ty, y_ty])
            k_xrel = Kernel("grp_xrel", "kernel.o", [w_ty])
            k_xinit = Kernel("grp_xinit", "kernel.o", [xb_ty, w_ty])
        else:
            k_t1 = Kernel("grp_tile1", "kernel.o", [w_ty, x_ty, s_ty, y_ty])
        a_l3 = ObjectFifo(a_ty, name="gA", depth=4)
        a_fifo = a_l3.cons(depth=4).forward(tile=Tile(0, 1), depth=2, name="gA_l1")
        if not self.mem:
            x_l3 = ObjectFifo(x_ty, name="gX", depth=2)
            x_fifo = x_l3.cons(depth=2).forward(tile=Tile(0, 1), depth=2, name="gX_l1")
        cmd = ObjectFifo(w_ty, name="gcmd", depth=2)
        res = ObjectFifo(y_ty, name="gres", depth=2)
        y_fifo = ObjectFifo(y_ty, name="gY", depth=2)
        scr0, scr1 = Buffer(s_ty, name="g_scr0"), Buffer(s_ty, name="g_scr1")
        yg, ws = Buffer(yg_ty, name="g_yg"), Buffer(w_ty, name="g_ws")

        resid = self.resid

        def core0(af, cf, rf, yf, yg, ws, s, kz, kc, kcmd, kt, ka, ko, ko0, *kr):
            for _ in range_(ng):
                kz(yg, ws)
                for _ in range_(n_kc):
                    c = cf.acquire(1)  # (the chunk's start: its address back)
                    cf.release(1)
                    r = rf.acquire(1)
                    kc(r, ws)
                    rf.release(1)
                    for _ in range_(G):
                        a = af.acquire(1)
                        c = cf.acquire(1)
                        kcmd(a, c)
                        cf.release(1)
                        kt(a, ws, s, yg)
                        r = rf.acquire(1)
                        ka(r, ws, yg)
                        rf.release(1)
                        af.release(1)
                    c = cf.acquire(1)  # (the chunk's end: the second core frees it)
                    cf.release(1)
                if resid:  # (the group's end: its residual window, the rows into it, done)
                    krwin, kradd = kr
                    c = cf.acquire(1)
                    cf.release(1)
                    r = rf.acquire(1)
                    krwin(r, ws)
                    rf.release(1)
                    kradd(ws, yg)
                    c = cf.acquire(1)
                    cf.release(1)
                ko0(ws)
                for _ in range_(G):
                    y = yf.acquire(1)
                    ko(ws, yg, y)
                    yf.release(1)

        def core1(xf, cf, rf, s, kaddr, kt):
            for _ in range_(ng):
                for _ in range_(n_kc):
                    x = xf.acquire(1)
                    c = cf.acquire(1)
                    r = rf.acquire(1)
                    kaddr(x, r)
                    rf.release(1)
                    cf.release(1)
                    for _ in range_(G):
                        c = cf.acquire(1)
                        r = rf.acquire(1)
                        kt(c, x, s, r)
                        rf.release(1)
                        cf.release(1)
                    c = cf.acquire(1)
                    cf.release(1)
                    xf.release(1)

        def core1m(cf, rf, s, xb, hs, kxi, kxa, kxr, kt, *rest):
            kxi(xb, hs)
            if resid:
                rwb, kri, kra, krr = rest
                kri(rwb, hs)
            for _ in range_(ng):
                for _ in range_(n_kc):
                    c = cf.acquire(1)
                    r = rf.acquire(1)
                    kxa(hs, r)  # (its BD filled the chunk buffer: its address back)
                    rf.release(1)
                    cf.release(1)
                    for _ in range_(G):
                        c = cf.acquire(1)
                        r = rf.acquire(1)
                        kt(c, xb, s, r, hs)
                        rf.release(1)
                        cf.release(1)
                    c = cf.acquire(1)
                    cf.release(1)
                    kxr(hs)
                if resid:
                    c = cf.acquire(1)
                    r = rf.acquire(1)
                    kra(hs, r)  # (its BD brought the group's window)
                    rf.release(1)
                    cf.release(1)
                    c = cf.acquire(1)
                    krr(hs)  # (its rows in: written back)
                    cf.release(1)

        w0 = Worker(core0, [a_fifo.cons(), cmd.prod(), res.cons(), y_fifo.prod(), yg, ws, scr0,
                            k_zero, k_chunk, k_cmd, k_t0, k_add, k_out, k_out0, *((k_rwin, k_radd) if self.resid else ())],
                    tile=Tile(0, 2), stack_size=2048)
        flows, dmas = [], []
        if self.mem:
            xb = Buffer(xb_ty, tile=hs_t, name="g_xb")
            hs = Buffer(w_ty, tile=hs_t, name="g_hs")
            xe, xfl = Lock(hs_t, lock_id=XE, init=2, name="g_xe"), Lock(hs_t, lock_id=XF, init=0, name="g_xf")
            mt = Tile(0, 1)
            xmem = Buffer(np.ndarray[(n_kc * self.xc,), u8], tile=mt, name="g_xmem")
            xr, xw = Lock(mt, lock_id=XR, init=0, name="g_xr"), Lock(mt, lock_id=XW, init=1, name="g_xw")
            x_in = Flow(Tile(0, 0), mt, src_channel=1, dst_channel=2, name="g_xin")
            x_out = Flow(mt, hs_t, src_channel=2, dst_channel=0, name="g_xout")
            flows = [x_in, x_out]

            def part(i: int) -> TensorAccessPattern:
                return TensorAccessPattern((2 * self.xc,), i * self.xc, [self.xc], [1])
            chans = [DmaChannel(DMAChannelDir.S2MM, x_out.endpoint(hs_t),
                                [Bd(xb, tap=part(i), acquires=[Acquire(xe)], releases=[Release(xfl)]) for i in range(2)])]
            extra = []
            if self.resid:
                rwb = Buffer(rw_ty, tile=hs_t, name="g_rwb")
                ro, re_, rfl = (Lock(hs_t, lock_id=RO, init=0, name="g_ro"), Lock(hs_t, lock_id=RE, init=2, name="g_re"),
                                Lock(hs_t, lock_id=RF, init=0, name="g_rf"))
                rmem = Buffer(np.ndarray[(self._rbytes,), u8], tile=mt, name="g_rmem")
                rr, rw = Lock(mt, lock_id=RR, init=0, name="g_rr"), Lock(mt, lock_id=RW, init=1, name="g_rw")
                rd, rdw = Lock(mt, lock_id=RD, init=0, name="g_rd"), Lock(mt, lock_id=RDW, init=1, name="g_rdw")
                r_out = Flow(mt, hs_t, src_channel=3, dst_channel=1, name="g_rout")
                r_back = Flow(hs_t, mt, src_channel=1, dst_channel=3, name="g_rback")
                r_drain = Flow(mt, Tile(0, 0), src_channel=4, dst_channel=1, name="g_rdrain")
                flows += [r_out, r_back, r_drain]
                wb = 4 * RW_FLOATS * G

                def wpart(i: int) -> TensorAccessPattern:
                    return TensorAccessPattern((2 * wb,), i * wb, [wb], [1])
                chans += [DmaChannel(DMAChannelDir.S2MM, r_out.endpoint(hs_t),
                                     [Bd(rwb, tap=wpart(i), acquires=[Acquire(re_)], releases=[Release(rfl)]) for i in range(2)]),
                          DmaChannel(DMAChannelDir.MM2S, r_back.endpoint(hs_t),
                                     [Bd(rwb, tap=wpart(i), acquires=[Acquire(ro)], releases=[Release(re_)]) for i in range(2)])]
                extra = [rwb, k_rinit, k_racq, k_rrel]
            dmas = [TileDma(hs_t, chans)]
            w1 = Worker(core1m, [cmd.cons(), res.prod(), scr1, xb, hs, k_xinit, k_xacq, k_xrel, k_t1, *extra], tile=hs_t,
                        stack_size=2048)
        else:
            w1 = Worker(core1, [x_fifo.cons(), cmd.cons(), res.prod(), scr1, k_addr, k_t1], tile=hs_t,
                        stack_size=2048)
        n_a = self.n_rt * n_kc * self.tile_bytes
        n_x = (1 if self.mem else ng) * n_kc * self.xc
        n_y = self.n_rt * L * self.yn
        n_r = self._rbytes

        def seq(A, X, OUT, a_h, *rest):
            a_h.fill(A, TensorAccessPattern((n_a,), 0, [1, 1, 1, n_a], [0, 0, 0, 1]))
            if self.mem:
                y_h, = rest
                x_in.fill(X, tap=TensorAccessPattern((n_x + n_r,), 0, [1, 1, 1, n_x + n_r], [0, 0, 0, 1]))
                tasks = [x_in.endpoint(mt).task(Bd(xmem, acquires=[Acquire(xw)], releases=[Release(xr)]))]  # (the chunks in)
                if resid:  # (the residual in after them, its windows out to the second core, back, then out)
                    tasks += [x_in.endpoint(mt).task(Bd(rmem, acquires=[Acquire(rw)], releases=[Release(rr)])),
                              r_out.endpoint(mt).task(Bd(rmem, acquires=[Acquire(rr)], releases=[Release(rw)])),
                              r_back.endpoint(mt).task(Bd(rmem, acquires=[Acquire(rdw)], releases=[Release(rd)])),
                              r_drain.endpoint(mt).task(Bd(rmem, acquires=[Acquire(rd)], releases=[Release(rdw)]))]
                tasks.append(x_out.endpoint(mt).task(Bd(xmem, acquires=[Acquire(xr)], releases=[Release(xw)])))  # (group 0's)
                if ng > 1:
                    tasks.append(x_out.endpoint(mt).task(Bd(xmem), runs=ng - 1))  # (the other groups')
                for t in tasks:
                    t.start()
            else:
                x_h, y_h = rest
                x_h.fill(X, TensorAccessPattern((n_x,), 0, [1, 1, 1, n_x], [0, 0, 0, 1]))
            if resid:
                y_h.drain(OUT, TensorAccessPattern((n_y + n_r // 4,), 0, [1, 1, 1, n_y], [0, 0, 0, 1]), wait=True)
                r_drain.drain(OUT, tap=TensorAccessPattern((n_y + n_r // 4,), n_y, [1, 1, 1, n_r // 4], [0, 0, 0, 1]),
                              wait=True)
            else:
                y_h.drain(OUT, wait=True)
            if self.mem:
                for t in tasks:
                    t.free()

        ends = [a_l3.prod(tile=Tile(0, 0))] + ([] if self.mem else [x_l3.prod(tile=Tile(0, 0))]) + \
            [y_fifo.cons(tile=Tile(0, 0))]
        rt = Runtime(seq, [np.ndarray[(n_a,), u8], np.ndarray[(n_x + n_r,), u8], np.ndarray[(n_y + n_r // 4,), f32], *ends])
        for f in flows:
            rt.add_flow(f)
        for d in dmas:
            rt.add_tile_dma(d)
        return Program(NPU2(), rt, workers=[w0, w1]).resolve_program()
