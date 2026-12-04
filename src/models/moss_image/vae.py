"""MOSS-Image's VAE decoder (FLUX.2's, a ``vae/`` directory) on the NPU's DiT overlay: ``NpuVae(latents)`` the
pipeline's ``decoder`` (``pipeline.Decoder``).

Every tensor is a P tensor in DDR (``artlite.dit.conv``: levels 0 .. 3 at 1/8 .. 1 of the image, 384, 384, 192, 96
channels), each operation a dispatch's command: 3 x 3 convolutions (their statistics for the group norm after them),
group norm applies (with SiLU), the upsamplers' two phases, the mid block's attention (``attn.VAttn``: q, k, v and o as
1 x 1 convolutions, k and v in the attention's orders). The host's part: the latents' BatchNorm statistics undone and
their 2 x 2 patches unpacked into conv_in's P input (its 32 channels, then a channel of ones: ``post_quant_conv``
folded into conv_in at load, the ones carrying its bias exactly where the padding is zero), and the image read from
conv_out's output (a convolution of 96 output channels, rows 3 .. zero; the host reads each group's first k-step).

Dispatches, one per level (the last level's in two): L0 conv_in, the mid block and up block 0's resnets; L1 up block 0's
upsampler and up block 1's resnets; L2 the next upsampler and up block 2's resnets; L3 up block 2's upsampler and up
block 3's first resnet, then its other resnets, norm_out and conv_out. An attention too long for one dispatch (the 2 s
limit: a tall image's many rows of keys) ends L0 after a share of its passes and continues in dispatches of its own
(``VATT_BLOCKS``), the last one going on with the mid block. A resnet without a shortcut and the attention's
o convolution write over their residual input in place (a strip reads its residual before its own output drains, and
no other strip reads it). Six pool buffers (``POOL``) hold the tensors, each one geometry (level and channels) in a
dispatch: an operation writes a tensor's rows 1 .. 8 R, and the host zeroes the border rows (0 and past 8 R, which the
3 x 3 windows read) of every buffer for its geometry before each dispatch.

Memory: the role images (the pools, conv_in's input, K and V^T) lie in the device's shared buffer, which the DiT's
activations use during the steps (``ImageStore.shared``: the larger of the two, each image the largest size's so far);
the commands and statistics of every size in the same per-operation images; the sizes' transactions kept until the
device heap needs their room (``overlay.Transactions``).
"""

import functools
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from artlite.dit import attn as A
from artlite.dit import conv as V
from artlite.dit import design as D
from artlite.dit.device import DitDevice
from artlite.overlay import Streamed, Transaction, Transactions, streamed
from artlite.vision.weights import safetensors, values

FILE = "diffusion_pytorch_model.safetensors"
CH = (384, 384, 192, 96)  # (the level's channels: up block k's output, level 0 first)
LATENT = 32  # (the decoder's input channels)
CIN = 64  # (conv_in's P input: the latents, a channel of ones, zeros)
EPS = 1e-6  # (the decoder's group norms)
GROUPS = 32
LAYERS = 3  # (resnets an up block)
SCALE_Q = math.log2(math.e) / math.sqrt(A.VD)  # (the attention's scores in log2 units: in q's weights)
# (the pool buffers by role, ``program``)
POOL = ("x", "a", "b", "y", "c", "z")
ROLES = ("in", *POOL, "k", "v")  # (every image a program addresses by role: its transactions hold their addresses)
STATS = 8 * 4 * D.OCH  # (a convolution's statistics: per column 4 chunks)
VATT_BLOCKS = 160_000  # (the attention's key blocks a core in one dispatch: 3.5 .. 3.9 us each, ``attn.VAttn.parts``)


@dataclass
class _Dispatch:
    """A dispatch under construction: its operations (closures over a ``device.Dispatch``), its buffers' geometries, the
    writes of its commands (closures: the command images are the same for every size, ``NpuVae.program``)."""

    ops: list[Callable] = field(default_factory=list)
    geo: dict[str, tuple[V.Level, int]] = field(default_factory=dict)
    nr: int = 4  # (the output rings' chunks: the least its convolutions leave room for)
    loads: list[Callable] = field(default_factory=list)


@dataclass
class _Program:
    """An image size's dispatches and their transactions, built for the role images at ``addrs`` (another size's program
    may move a role to a larger image: then they are built again)."""

    dispatches: list[_Dispatch]
    txns: list[Transaction | Streamed] = field(default_factory=list)
    addrs: tuple[int, ...] = ()


class NpuVae:
    """The VAE decoder of a MOSS-Image directory (its ``vae/``, or the VAE's directory) on the DiT overlay (``npu``: a
    ``DitDevice``, default a new one): ``self(latents)`` (B, 128, H / 16, W / 16) -> images (B, 3, H, W) fp32 in [-1, 1]
    (module docstring)."""

    def __init__(self, path: str, *, npu: DitDevice | None = None, threads: int = 0) -> None:
        sub = os.path.join(path, "vae")
        d = sub if os.path.isdir(sub) else path
        with open(os.path.join(d, "config.json")) as f:
            cfg = json.load(f)
        shape = (tuple(cfg.get("decoder_block_out_channels", ())), cfg.get("layers_per_block"),
                 cfg.get("latent_channels"), cfg.get("norm_num_groups"), tuple(cfg.get("patch_size", ())),
                 cfg.get("mid_block_add_attention"), cfg.get("use_post_quant_conv"))
        if shape != (CH[::-1], LAYERS - 1, LATENT, GROUPS, (2, 2), True, True):
            raise NotImplementedError(f"{d}: a VAE decoder of {shape}: the NPU runs FLUX.2's (MOSS-Image's)")
        self.npu = npu or DitDevice()
        self.w = safetensors(os.path.join(d, FILE), ("decoder.", "post_quant_conv.", "bn.running_"), tag="vae")
        self.bn_eps = float(cfg.get("batch_norm_eps", 1e-4))
        self.bn_std = np.sqrt(self.w["bn.running_var"] + self.bn_eps).astype(np.float32)
        self.bn_mean = self.w["bn.running_mean"].astype(np.float32)
        self._weights: dict[str, list[int]] = {}
        self._vecs: dict[str, np.ndarray] = {}
        self._programs = Transactions()  # (sizes' programs: given up where the device heap is full)
        self._loaded: tuple[int, int] | None = None  # (the size whose commands the command images hold)
        self._load(threads)

    # -- weights (size-free: packed once)
    def _vec(self, name: str) -> np.ndarray:
        return np.asarray(self.w[name], np.float32).reshape(-1)

    def _pack(self, key: str, c: V.Conv, w: object, *, wx: object = None, threads: int) -> None:
        self._weights[key] = self.npu.conv_weights(f"vae.{key}", c, w, wx=wx, threads=threads)

    def _load(self, threads: int) -> None:
        w, lv = self.w, V.Level.of(256, 256, 0)  # (a template level: weight images do not depend on it)
        p = "decoder."
        # conv_in after post_quant_conv: W' = Wc Wp per tap, the ones channel's column Wc bp
        wc, wp = values(w[p + "conv_in.weight"]), values(w["post_quant_conv.weight"]).reshape(LATENT, LATENT)
        bp = self._vec("post_quant_conv.bias")
        wi = np.zeros((CH[0], CIN, 3, 3), np.float32)
        wi[:, :LATENT] = np.einsum("ojyx,jc->ocyx", wc, wp)
        wi[:, LATENT] = np.einsum("ojyx,j->oyx", wc, bp)
        self._pack("conv_in", V.Conv(lv=lv, cin=CIN, cout=CH[0]), wi, threads=threads)
        self._vecs["conv_in"] = self._vec(p + "conv_in.bias")
        for name, cin, cout in self._resnets():
            r = p + name + "."
            self._pack(name + ".conv1", V.Conv(lv=lv, cin=cin, cout=cout, s_in=cin // V.SLICE), w[r + "conv1.weight"],
                       threads=threads)
            self._vecs[name + ".conv1"] = self._vec(r + "conv1.bias")
            sc = r + "conv_shortcut.weight" in w
            c2 = V.Conv(lv=lv, cin=cout, cout=cout, s_in=cout // V.SLICE, cx=cin if sc else 0,
                        s_x=cin // V.SLICE if sc else 0)
            self._pack(name + ".conv2", c2, w[r + "conv2.weight"], wx=w[r + "conv_shortcut.weight"] if sc else None,
                       threads=threads)
            self._vecs[name + ".conv2"] = self._vec(r + "conv2.bias") + (self._vec(r + "conv_shortcut.bias") if sc
                                                                       else 0)
            for n in ("norm1", "norm2"):
                self._vecs[f"{name}.{n}"] = np.stack([self._vec(r + n + ".weight"), self._vec(r + n + ".bias")])
        for k in range(3):
            u = f"up_blocks.{k}.upsamplers.0.conv."
            wu = values(w[p + u + "weight"])
            for a in range(2):
                c = V.Conv(lv=V.Level.of(256, 256, k), lvo=V.Level.of(256, 256, k + 1), cin=CH[k], cout=CH[k],
                           s_in=CH[k] // V.SLICE, up=a)
                self._pack(f"up{k}.{a}", c, wu, threads=threads)
            self._vecs[f"up{k}"] = self._vec(p + u + "bias")
        t = p + "mid_block.attentions.0."
        self._vecs["attn.norm"] = np.stack([self._vec(t + "group_norm.weight"), self._vec(t + "group_norm.bias")])
        for n, src, out in (("q", "to_q.", V.K.OUT_P), ("k", "to_k.", V.K.OUT_K), ("v", "to_v.", V.K.OUT_VT),
                            ("o", "to_out.0.", V.K.OUT_P)):
            wt, b = values(w[t + src + "weight"]), self._vec(t + src + "bias")
            if n == "q":
                wt, b = wt * SCALE_Q, b * SCALE_Q
            c = V.Conv(lv=lv, cin=A.VD, cout=A.VD, k=1, s_in=4, res=n == "o", out=out)
            self._pack("attn." + n, c, wt.reshape(A.VD, A.VD, 1, 1), threads=threads)
            self._vecs["attn." + n] = b
        wo = np.zeros((CH[3], CH[3], 3, 3), np.float32)
        wo[:3] = values(w[p + "conv_out.weight"])
        self._pack("conv_out", V.Conv(lv=lv, cin=CH[3], cout=CH[3], s_in=1), wo, threads=threads)
        bo = np.zeros(CH[3], np.float32)
        bo[:3] = self._vec(p + "conv_out.bias")
        self._vecs["conv_out"] = bo
        self._vecs["norm_out"] = np.stack([self._vec(p + "conv_norm_out.weight"), self._vec(p + "conv_norm_out.bias")])

    @staticmethod
    def _resnets() -> list[tuple[str, int, int]]:
        """The resnets (name, input channels, output channels) in order."""
        out = [(f"mid_block.resnets.{j}", CH[0], CH[0]) for j in range(2)]
        cin = CH[0]
        for k in range(4):
            for j in range(LAYERS):
                out.append((f"up_blocks.{k}.resnets.{j}", cin, CH[k]))
                cin = CH[k]
        return out

    # -- the program of an image size
    def program(self, height: int, width: int) -> _Program:
        """The dispatches of an image of height x width and their transactions for the role images' current addresses,
        its commands in the command images. The programs stay built (``overlay.Transactions``); every size's commands
        and statistics use the same images (``vae.cmd.<op>``, ``vae.st.<op>``), written again where another size's
        commands are in them, and its tensors the role images (``vae.<role>``: each the largest size's so far)."""
        key = (height, width)
        if key in self._programs:
            if self._loaded != key:
                for d in self._programs[key].dispatches:
                    for load in d.loads:
                        load()
        else:
            self._loaded = None  # (until the build has written every command)
            self._programs[key] = _Program(self._dispatches(height, width))
        self._loaded = key
        prog, addrs = self._programs[key], tuple(self._addr(r) for r in ROLES)
        if prog.addrs != addrs:
            prog.txns = []
            for d in prog.dispatches:
                q = self.npu.seq(nr=d.nr)
                for op in d.ops:
                    op(q)
                prog.txns.append(q.transaction())
            prog.txns, heap = streamed(prog.txns)  # (a fixed heap without room for them: their words streamed)
            prog.addrs = addrs
            self._programs.keep(key, prog, heap=heap)
        return prog

    def _dispatches(self, height: int, width: int) -> list[_Dispatch]:
        npu = self.npu
        lvs = [V.Level.of(height, width, k) for k in range(4)]
        out: list[_Dispatch] = []
        sizes: dict[str, int] = {}
        npu.alloc("vae.st0", STATS)  # (the statistics of the convolutions that write none)

        def buf(d: _Dispatch, role: str, lv: V.Level, c: int) -> None:
            """Role's buffer holds (lv, c) tensors in d (one geometry a dispatch)."""
            assert d.geo.setdefault(role, (lv, c)) == (lv, c), (role, d.geo[role], lv, c)
            sizes[role] = max(sizes.get(role, 0), lv.nbytes(c))

        def conv(d: _Dispatch, key: str, c: V.Conv, x: str, y: str, *, vec: np.ndarray, xs: str | None = None,
                 stats: str | None = None) -> str:
            """A convolution's (or group norm's) command: its statistics' image (its own where it writes them)."""
            load = functools.partial(npu.conv_commands, f"vae.cmd.{key}", c, vec)
            cmd, hdr = load()
            d.loads.append(load)
            if stats is None:
                stats = f"vae.st.{key}" if c.stats else "vae.st0"
                npu.alloc(stats, STATS)
            ws, st = self._weights.get(key, []), npu.address(stats)
            d.nr = min(d.nr, c.max_nr())
            d.ops.append(lambda q: q.conv(c, x=self._addr(x), w=ws, y=self._addr(y), cmd=cmd, hdr=hdr, st=st,
                                          **({"xs": self._addr(xs)} if xs else {})))
            return stats

        def gn(d: _Dispatch, key: str, lv: V.Level, c: int, x: str, y: str, s: str, *, silu: bool = True) -> None:
            """A group norm (+ SiLU) of x, whose producer wrote the statistics s, into y."""
            buf(d, x, lv, c)
            buf(d, y, lv, c)
            g = V.GnApply(lv=lv, cin=c, cout=c, k=1, s_in=c // V.SLICE, silu=silu, groups=GROUPS, eps=EPS)
            conv(d, key, g, x, y, vec=self._vecs[key], stats=s)

        def resnet(d: _Dispatch, name: str, lv: V.Level, cin: int, cout: int, x: str, s: str, *, t1: str, t2: str,
                   t3: str, y: str) -> str:
            """GN1 + SiLU (x -> t1), conv1 (-> t2), GN2 + SiLU (-> t3), conv2 + the residual or the shortcut of x (-> y:
            x itself without a shortcut); s: x's statistics. Returns y's."""
            gn(d, name + ".norm1", lv, cin, x, t1, s)
            buf(d, t2, lv, cout)
            s1 = conv(d, name + ".conv1", V.Conv(lv=lv, cin=cin, cout=cout, s_in=cin // V.SLICE), t1, t2,
                      vec=self._vecs[name + ".conv1"])
            gn(d, name + ".norm2", lv, cout, t2, t3, s1)
            sc = cin != cout
            assert sc or y == x
            buf(d, y, lv, cout)
            c2 = V.Conv(lv=lv, cin=cout, cout=cout, s_in=cout // V.SLICE, cx=cin if sc else 0,
                        s_x=cin // V.SLICE if sc else 0, res=not sc)
            return conv(d, name + ".conv2", c2, t3, y, vec=self._vecs[name + ".conv2"], xs=x)

        def upsample(d: _Dispatch, k: int, x: str, y: str) -> str:
            """Up block k's upsampler: x (level k) -> y (level k + 1), both phases' statistics in one buffer."""
            c = CH[k]
            buf(d, x, lvs[k], c)
            buf(d, y, lvs[k + 1], c)
            s = f"vae.st.up{k}"
            npu.alloc(s, STATS)
            for a in range(2):
                u = V.Conv(lv=lvs[k], lvo=lvs[k + 1], cin=c, cout=c, s_in=c // V.SLICE, up=a, stats=1 + a)
                conv(d, f"up{k}.{a}", u, x, y, vec=self._vecs[f"up{k}"], stats=s)
            return s

        def blocks(d: _Dispatch, k: int, js: range, x: str, s: str, **roles: str) -> str:
            for j in js:
                s = resnet(d, f"up_blocks.{k}.resnets.{j}", lvs[k], CH[k], CH[k], x, s, y=x, **roles)
            return s

        # L0: conv_in, the mid block, up block 0's resnets (x the stream; a, b the temporaries)
        d, lv = _Dispatch(), lvs[0]
        buf(d, "in", lv, CIN)
        buf(d, "x", lv, CH[0])
        s = conv(d, "conv_in", V.Conv(lv=lv, cin=CIN, cout=CH[0]), "in", "x", vec=self._vecs["conv_in"])
        s = resnet(d, "mid_block.resnets.0", lv, CH[0], CH[0], "x", s, t1="a", t2="b", t3="a", y="x")
        d, s = self._attention(d, out, lv, s, gn, conv, buf)
        s = resnet(d, "mid_block.resnets.1", lv, CH[0], CH[0], "x", s, t1="a", t2="b", t3="a", y="x")
        s = blocks(d, 0, range(LAYERS), "x", s, t1="a", t2="b", t3="a")
        out.append(d)
        # L1: x (L0) -> y, up block 1's resnets
        d = _Dispatch()
        s = upsample(d, 0, "x", "y")
        s = blocks(d, 1, range(LAYERS), "y", s, t1="a", t2="b", t3="a")
        out.append(d)
        # L2: y (L1) -> x, resnet 0 (384 -> 192: x -> z), the others on z
        d = _Dispatch()
        s = upsample(d, 1, "y", "x")
        s = resnet(d, "up_blocks.2.resnets.0", lvs[2], CH[1], CH[2], "x", s, t1="a", t2="b", t3="c", y="z")
        s = blocks(d, 2, range(1, LAYERS), "z", s, t1="c", t2="b", t3="c")
        out.append(d)
        # L3: z (L2) -> y, resnet 0 (192 -> 96: y -> x); then the others on x, norm_out (-> c), conv_out (-> b)
        d = _Dispatch()
        s = upsample(d, 2, "z", "y")
        s = resnet(d, "up_blocks.3.resnets.0", lvs[3], CH[2], CH[3], "y", s, t1="a", t2="b", t3="c", y="x")
        out.append(d)
        d = _Dispatch()
        s = blocks(d, 3, range(1, LAYERS), "x", s, t1="c", t2="b", t3="c")
        gn(d, "norm_out", lvs[3], CH[3], "x", "c", s)
        buf(d, "b", lvs[3], CH[3])
        conv(d, "conv_out", V.Conv(lv=lvs[3], cin=CH[3], cout=CH[3], s_in=1, stats=0), "c", "b",
             vec=self._vecs["conv_out"])
        out.append(d)
        npu.shared("vae", {"vae." + role: n for role, n in sizes.items()})
        return out

    def _attention(self, d: _Dispatch, out: list[_Dispatch], lv: V.Level, s: str, gn: Callable, conv: Callable,
                   buf: Callable) -> tuple[_Dispatch, str]:
        """The mid block's attention over x (in place): GN -> a; q -> b, k, v; the attention -> a; o + x -> x. A long
        attention's parts (``VATT_BLOCKS``) each end a dispatch: returns the dispatch the o convolution is in."""
        npu, parts = self.npu, A.VAttn.parts(lv, VATT_BLOCKS)
        buf(d, "a", lv, A.VD)
        buf(d, "b", lv, A.VD)
        gn(d, "attn.norm", lv, A.VD, "x", "a", s, silu=False)
        npu.shared("vae", {f"vae.{n}": parts[0].kv_bytes() for n in ("k", "v")})
        conv(d, "attn.q", V.Conv(lv=lv, cin=A.VD, cout=A.VD, k=1, s_in=4, stats=0), "a", "b",
             vec=self._vecs["attn.q"])
        conv(d, "attn.k", V.Conv(lv=lv, cin=A.VD, cout=A.VD, k=1, s_in=4, stats=0, out=V.K.OUT_K), "a", "k",
             vec=self._vecs["attn.k"])
        conv(d, "attn.v", V.Conv(lv=lv, cin=A.VD, cout=A.VD, k=1, s_in=4, stats=0, out=V.K.OUT_VT), "a", "v",
             vec=self._vecs["attn.v"])
        for i, va in enumerate(parts):
            if i:
                out.append(d)
                d = _Dispatch()
                for role in ("x", "a", "b"):
                    buf(d, role, lv, A.VD)
            load = functools.partial(npu.vattn_commands, f"vae.cmd.vattn{i}", va)
            cmd = load()
            d.loads.append(load)
            d.nr = min(d.nr, 2)
            d.ops.append(lambda q, va=va, cmd=cmd: q.vattn(va, q=self._addr("b"), k=self._addr("k"),
                                                           vt=self._addr("v"), o=self._addr("a"), cmd=cmd))
        return d, conv(d, "attn.o", V.Conv(lv=lv, cin=A.VD, cout=A.VD, k=1, s_in=4, res=True), "a", "x",
                       vec=self._vecs["attn.o"], xs="x")

    def _addr(self, role: str) -> int:
        return self.npu.address("vae." + role)

    # -- running
    def _input(self, latents: np.ndarray, lv: V.Level) -> None:
        """The latents (128, h, w) -> conv_in's P input (``vae.in``): BatchNorm undone, the 2 x 2 patches unpacked, then
        a channel of ones."""
        z = latents.astype(np.float32) * self.bn_std[:, None, None] + self.bn_mean[:, None, None]
        c, h, w = z.shape
        x = np.zeros((2 * h, 2 * w, CIN), np.float32)
        x[..., :LATENT] = z.reshape(c // 4, 2, 2, h, w).transpose(3, 1, 4, 2, 0).reshape(2 * h, 2 * w, c // 4)
        x[..., LATENT] = 1.0
        V.pack(x, lv, out=self.npu.view("vae.in"))
        self.npu.flush("vae.in", 0, lv.nbytes(CIN))

    def _borders(self, d: _Dispatch) -> None:
        """Zero the border rows of the dispatch's buffers (row 0, rows past 8 R) for their geometries."""
        for role, (lv, c) in d.geo.items():
            if role == "in":
                continue
            rp = lv.rowpitch(c)
            v = self.npu.view("vae." + role)
            v[:rp] = 0
            v[(8 * lv.rows + 1) * rp:lv.nbytes(c)] = 0
            self.npu.flush("vae." + role, 0, rp)
            self.npu.flush("vae." + role, (8 * lv.rows + 1) * rp, lv.nbytes(c) - (8 * lv.rows + 1) * rp)

    def _image(self, lv: V.Level) -> np.ndarray:
        """conv_out's P output -> the image (3, h, w): each group's first k-step (its 144 bytes: 3 cache lines, the only
        ones fetched), its channels 0 .. 2."""
        rp, gp = lv.rowpitch(CH[3]), lv.gpitch(CH[3])
        at = rp * np.arange(1, lv.h + 1)[:, None] + gp * np.arange(lv.lg)[None, :]
        self.npu.fetch_lines("vae.b", (at.reshape(-1, 1) + np.arange(0, 144, 64)).reshape(-1))
        raw = self.npu.view("vae.b")[rp:(lv.h + 1) * rp].reshape(lv.h, lv.ga, gp)[:, :lv.lg, :144]
        raw = np.ascontiguousarray(raw).reshape(lv.h, lv.lg, 16, 9)  # (row, g, lane: half, token; [E, m0 .. m7])
        v = raw[..., 1:4].view(np.int8) * np.ldexp(np.float32(1), raw[..., :1].astype(np.int32) - 133)
        v = v.transpose(3, 0, 2, 1).reshape(3, lv.h, 16 * lv.lg)
        return np.clip(v[:, :, :lv.w], -1.0, 1.0)

    def decode(self, latents: np.ndarray) -> np.ndarray:
        """One image's latents (128, H / 16, W / 16) -> its pixels (3, H, W) fp32 in [-1, 1]."""
        h, w = latents.shape[1:]
        prog = self.program(16 * h, 16 * w)
        self.npu.claim("vae")
        self._input(latents, V.Level.of(16 * h, 16 * w, 0))
        for d, tr in zip(prog.dispatches, prog.txns, strict=True):
            self._borders(d)
            self.npu.run(tr)
        return self._image(V.Level.of(16 * h, 16 * w, 3))

    def prepare(self, height: int, width: int) -> None:
        """Build the program of an image size before the steps (``pipeline.Decoder``): its tensors take their share of
        the shared buffer before the DiT's activations of the size do, so the buffer grows at most once a size, before
        the DiT builds its programs (which a move of the buffer would build again: the second image of a size)."""
        self.program(height, width)

    def __call__(self, latents: np.ndarray) -> np.ndarray:
        return np.stack([self.decode(x) for x in np.asarray(latents, np.float32)])


__all__ = ["NpuVae"]
