"""MOSS-Image's sampling on the NPU: the joint sequence's 42-block pass, the CFG branches, and the official Euler.

The official pipeline (`pipeline_moss_image.py`) draws one sample per prompt: text encoder -> text projection ->
`cat(video, text)` -> 42 blocks -> head -> the latents, denoised by `MOSSImageScheduler` at CFG 3.0 with the negative
branch's block 22 skipped (two forwards a step), the initial noise fp32, the Euler update fp32, the VAE fp32.

Here the pass is `Chain`'s: the video rows (the patch embed's C, the video embedder's bias added) and the text rows
(`moss_stream.TextProjection`) are one token stream of ``T`` rows, the attention one chunk over all of it with the
branch's real rows as ``valid`` (the text padded to a 64-row multiple, whose rows are masked keys and dropped
outputs); every layer's weights are a byte offset of the weight segments' BOs (`Chain.preload_sharded`: the
chain's four weight segments re-point at each layer; `moss_weights` packs them), the step's modulation into
its side buffer. The step's two modulations are read once a prompt (`moss_chain.modulations`: the checkpoint's two
Linears are 132 MB, and a per-step read measured 0.23 s of a 512 x 512 step's host time, 0.3-0.4 s of a 1024 x 1024
step's, with the weights resident). The head reads the video rows only: the host's arithmetic (`moss_stream.Head`),
the official one (bf16 operands, fp32 accumulate: `tests/moss_image/test_dit.py`).

The DiT's path is a switch: ``block="chain"`` (the default) is `Chain`'s seven segments and the attention host-dispatched
per layer; ``block="m2"`` is `moss_block.Block`'s one dispatch a layer, the stream and the intermediate buffers staying on
the device and every layer's weights a byte offset of the preloaded BOs. The numbers of both are the same arithmetic in
the same order (the m2a and walk gates compare them byte for byte).

``block="cfg"`` merges the two branches of the classifier-free guidance: they share every weight (only their text rows
differ, and the latents), so one chunk of ``2 * branch`` rows (the positive branch's first) runs the same 42 dispatches
once, and a layer's weights are read once for both branches. The attention's rows must not see the other branch: the
chunk's SEG rows each carry their branch's key window (``moss_block.set_chunk``), and the negative branch's skipped blocks
are the host's read-back of its rows around those dispatches (``forward_cfg``). The numbers are the m2 path's, per branch,
bit for bit: the panels' 8-token groups and the attention's 64-row passes fall inside the branches (``branch`` is a
64-row multiple).

The sequence is the model's: one chunk of ``H/16 * W/16`` video rows plus the text's — the attention's cache is the
whole chunk; its designs hold 64-query passes, 64 of them (4096 rows), and its prep's G fill takes a shim tile's 16
BDs at 2048 rows: a 1024 x 1024 frame's 4096 video rows and the text's 64 run as attention parts of at most 2048 rows
(``moss_attn_chunk.parts``: three preps, 2048, 2048 and the text's 64), each part a dispatch of the block's program.
This pipeline draws 512 x 512 (`T` 1088 with 64 text rows) and 1024 x 1024 (`T` 4160), and `models.moss_image.vae.NpuVae`
decodes both (`vae="npu"`: one decoder a size, its levels by the latents' 64 or 128 px image).

``block="cfg"`` and the parts compose (``block="cfg"`` at 1024 x 1024: a branch's 4160 rows as its parts, two
branches), but the pipeline's cfg path is its 512 x 512 form (the m2 path's numbers, one forward a step).
"""

from __future__ import annotations

import gc
import time
from collections.abc import Callable

import numpy as np

from . import moss_attn_chunk as CA
from . import moss_block as MB
from . import moss_chain as MC
from . import moss_image as MI
from . import moss_plan as P
from . import moss_stream as ST
from . import moss_weights as MW

Progress = Callable[[int, dict[str, float]], None]  # (a sampling step's index and the timings so far)

STEPS = 4  # (the official's bar for a few-step run; 50 is its default)
GUIDANCE = 3.0
SKIP_LAYERS = (22,)  # (the negative branch's skipped block, zero-based)
SHIFT = 5.0  # (the scheduler config's shift)
TRAINING_SHIFT = 1.0
TOTAL_TIMESTEPS = 1000


# ---- the scheduler (the official MOSSImageScheduler -> FlowMatchEulerDiscreteScheduler, fp32 numpy) ----------------

def sigma_grid(count: int, shift: float, total: int = TOTAL_TIMESTEPS) -> np.ndarray:
    """``grid``: the shifted, evenly spaced training-time sigmas (the training project's V2 schedule)."""
    lower = shift / (total + shift - 1)
    values = np.linspace(1.0, lower, count, dtype=np.float64)
    return shift * values / (1.0 + (shift - 1.0) * values)


def sigmas(steps: int, shift: float = SHIFT, training_shift: float = TRAINING_SHIFT,
           total: int = TOTAL_TIMESTEPS) -> np.ndarray:
    """The scheduler's sigmas for ``steps`` (`MOSSImageScheduler.set_timesteps`): the requested grid snapped to the
    training grid's nearest values, consecutive duplicates dropped, then the Euler's last sigma 0."""
    want = sigma_grid(steps, shift)
    training = sigma_grid(total, training_shift)[::-1]  # (ascending: 0 .. 1)
    upper = np.clip(np.searchsorted(training, want), 0, total - 1)
    lower = np.maximum(upper - 1, 0)
    nearest = np.where(np.abs(want - training[lower]) <= np.abs(training[upper] - want), lower, upper)
    snapped = training[nearest]
    keep = np.r_[True, snapped[1:] != snapped[:-1]]  # (``unique_consecutive``: the order kept, as the scheduler's)
    return np.concatenate((snapped[keep], [0.0]))


def timesteps(sigmas_: np.ndarray, total: int = TOTAL_TIMESTEPS) -> np.ndarray:
    """The scheduler's timesteps (the sigmas without the last, times the training steps)."""
    return sigmas_[:-1] * total


def euler(latents: np.ndarray, velocity: np.ndarray, sigma: float, sigma_next: float) -> np.ndarray:
    """One Euler step of the flow: ``x + (sigma_next - sigma) v``, fp32."""
    return latents + (sigma_next - sigma) * velocity


# ---- the frame and the latents ---------------------------------------------------------------------------------------

def patchify(latents: np.ndarray, height: int, width: int) -> np.ndarray:
    """The DiT's input rows: a frame's latent (1, 128, H, W) -> (H*W, 128), the model's flatten(2).transpose(1, 2)."""
    c = latents.shape[1]
    assert latents.shape == (1, c, height // ST.LATENT, width // ST.LATENT), latents.shape
    return np.ascontiguousarray(latents[0].reshape(c, -1).T)


def unpatchify(rows: np.ndarray, height: int, width: int) -> np.ndarray:
    """The head's rows back to the VAE's latent: (H*W, 128) -> (1, 128, H, W) (the model's sample transpose/reshape)."""
    h, w = height // ST.LATENT, width // ST.LATENT
    return rows.T.reshape(1, -1, h, w)


# ---- the pipeline ----------------------------------------------------------------------------------------------------

class ImagePipeline:
    """The DiT's joint pass and the sampling loop: text rows in, the latents out; ``vae``: what decodes them.

    ``vae="cpu"`` (the default) leaves the latents to the official CPU decoder (``tests/moss_image/moss_vae.py`` in an
    environment with torch, as the first image's run did); ``vae="npu"`` decodes them in this process with
    ``models.moss_image.vae.NpuVae`` on a ``VisionDevice`` (the pipeline's own, shared by every decode; the DiT's segments
    run on their ``artlite.Device`` contexts, so this is a second context)."""

    def __init__(self, path: str, *, height: int = 512, width: int = 512, steps: int = STEPS,
                 guidance: float = GUIDANCE, skip_layers: tuple[int, ...] = SKIP_LAYERS, text_pad: int = 64,
                 timestep: float = 0.5, preload: bool = True, vae: str = "cpu", vae_dir: str | None = None,
                 block: str = "chain", npu: object | None = None, chunk: int = MB.CHUNK,
                 qb: int | None = None) -> None:
        """``text_pad``: the text rows the joint sequence carries (a 64-row multiple, the attention's cache group); a
        longer prompt needs a rebuild. ``preload``: every layer's bytes in the weight segments' BOs (5.35 GB,
        `moss_weights.PackedWeights`: packed in a background thread while this constructor's other loads run;
        ``block="cfg"``: the same). ``block``: the DiT's path:
        "chain" (the seven segments' host-dispatched chain, the default), "m2" (``moss_block``'s one dispatch a layer)
        or "cfg" (the two CFG branches in **one** chunk of ``2 * branch`` rows, one forward: ``forward_cfg``).
        ``vae``: "cpu" (the latents are decoded out of process, the reference) or "npu" (``load_vae`` / ``decode``;
        ``vae_dir``: the checkpoint's ``vae/`` directory, the model's pipeline passes it and this module spells
        no model path).
        ``npu``: a device the decoder runs on instead of the pipeline's own (tests restore one). ``chunk``: the m2
        Block's GEMM token chunk (``moss_block.Block``; the default ``moss_block.CHUNK`` 448: 3 weight reads at
        512 x 512's 1 088 rows, 10 at 1024 x 1024's 4 160; ``moss_chain.CHUNK_PLANS``: 256 = the baseline, 384 / 512 =
        the experiments). ``qb``: the
        block's attention row blocks per head and pass (``moss_block.Block(qb)``: 4, 128-query passes; None: the
        multi-part chunk's own, 2 for a single part)."""
        self.path = path
        self.height, self.width = height, width
        self.video = ST.image_tokens(height, width)
        assert text_pad % 64 == 0 and text_pad > 0, text_pad
        self.text_pad = text_pad
        self.branch = self.video + text_pad  # (one CFG branch's joint rows)
        assert block in ("chain", "m2", "cfg"), block
        self.block = block
        self.merged = block == "cfg"  # (the two CFG branches in one forward: one chunk of ``2 * branch`` rows)
        self.tokens = 2 * self.branch if self.merged else self.branch  # (the joint sequence's rows)
        # (a branch's chunk: a part at most 2048 rows -- the attention's 64-query passes and the prep's shim BDs)
        self.parts = CA.parts(self.branch, self.video)
        assert sum(self.parts) == self.branch and all(p <= CA.PREP_TOKENS for p in self.parts), self.parts
        self.steps, self.guidance, self.skip_layers = steps, guidance, tuple(skip_layers)
        assert vae in ("cpu", "npu"), vae
        self.vae = vae
        if vae == "npu" and vae_dir is None:
            raise ValueError("vae='npu' needs vae_dir: the checkpoint's vae/ directory, which only the model's "
                             "pipeline knows (no path is spelled here)")
        self.vae_dir = vae_dir
        self.npu = npu  # (the VAE's VisionDevice: made at the first ``load_vae`` unless given)
        self._decoder = None  # (models.moss_image.vae.NpuVae)
        # (the DiT's image into the weight segments' BOs from construction: its pack runs while this constructor loads
        # the runtime-side weights, the text projection and the head, and the chain compiles)
        self.weights = MW.PackedWeights(path) if preload else None
        self.model = MC.runtime_weights(path, 0, timestep)
        self.text = ST.TextProjection(path)
        self.head = ST.Head(path)
        self.m2 = None  # (``moss_block.Block`` when block="m2" or block="cfg")
        self.chain = None  # (``moss_chain.Chain`` when block="chain")
        # (``preload``: the chain's W wait for the segment BOs; else layer 0's image, the caller's `load_layer` swaps)
        image = (MI.MossImage(), None) if self.weights is not None else MW.pack_layer(path, 0)
        if block in ("m2", "cfg"):
            self.m2 = MB.Block(self.tokens, model=self.model, image=image, parts=self.parts,
                               branches=2 if self.merged else 1, chunk=chunk, qb=qb)
            if self.weights is not None:
                self.m2.preload_sharded(path, weights=self.weights)
        else:
            assert self.tokens <= CA.PREP_TOKENS, (  # (the chain's attention is one chunk, one dispatch)
                self.tokens, "block='chain': the chunk attention's one-dispatch path holds 2048 rows; 'm2' does more")
            self.chain = MC.Chain(self.tokens, attention="chunk", model=self.model, image=image)
            if self.weights is not None:
                self.chain.preload_sharded(path, weights=self.weights)
        # (a prompt's modulations, once: the checkpoint's two Linears are 132 MB, a per-step read)
        self.mods, self.head_mods = MC.modulations(path, timesteps(sigmas(self.steps)))
        self.timings: dict[str, float] = {}
        self._last_ms = 0.0  # (the m2 forward's wall ms)
        self._last_layers = 0.0  # (its layers' dispatches' sum)

    # ---- one branch's forward

    def forward(self, latents: np.ndarray, text_rows: np.ndarray, valid: int, mod: np.ndarray,
                head_mod: np.ndarray, *, skip_layers: tuple[int, ...] = (), record: bool = True) -> np.ndarray:
        """One forward of the whole DiT on the current latents (1, 128, H, W) and the branch's text rows (``valid``
        real rows of the joint stream): the velocity, bf16 values as (H*W, 128) fp32. ``mod`` (6, D_MODEL) and
        ``head_mod`` (2, D_MODEL) the step's modulation. ``block="cfg"``: one branch is not a forward of its own
        (``forward_cfg``: the two branches in one chunk)."""
        assert not self.merged, "block='cfg': the branches are one forward (``forward_cfg``)"
        if self.m2 is not None:
            return self._forward_m2(latents, text_rows, valid, mod, head_mod, skip_layers=skip_layers, record=record)
        chain = self.chain
        chain.set_step(mod)
        chain.valid = valid
        chain.angles = ST.joint_angles(self.height, self.width, valid - self.video, self.tokens)
        chain._record = record
        chain.ms = {}
        chain.attn_ms = []
        x128 = np.zeros((self.tokens, P.PATCH_EMBED.K), np.float32)  # (the video rows' latents; the text's are no input)
        x128[:self.video] = patchify(latents, self.height, self.width)
        stream = chain.embed(MC.x_panels(x128))
        stream[self.video:] = text_rows[:self.tokens - self.video]  # (the text rows; the padding zero)
        for layer in range(P.LAYERS):
            chain.load_layer(layer)
            if layer in skip_layers:
                continue
            out = chain._pass(None, stream=stream)
            stream = np.asarray(out["H5"], np.float32).reshape(self.tokens, P.D_MODEL)
        return self.head(stream[:self.video], head_mod)

    def _forward_m2(self, latents: np.ndarray, text_rows: np.ndarray, valid: int, mod: np.ndarray,
                    head_mod: np.ndarray, *, skip_layers: tuple[int, ...], record: bool) -> np.ndarray:
        """One forward on ``moss_block``'s path: the patch embed, then each layer's one dispatch (the stream stays in
        the device's ``H5`` / ``H1b`` buffers; nothing is copied between a layer's segments), the head on the host."""
        blk = self.m2
        t0 = time.perf_counter()
        blk.set_step(mod)  # (the norms' folds and the gates for every layer)
        blk.set_branch(valid, ST.joint_angles(self.height, self.width, valid - self.video, self.tokens))
        x128 = np.zeros((self.tokens, P.PATCH_EMBED.K), np.float32)  # (the video rows' latents; the text's are no input)
        x128[:self.video] = patchify(latents, self.height, self.width)
        stream = blk.embed(MC.x_panels(x128))
        stream[self.video:] = text_rows[:self.tokens - self.video]  # (the text rows; the padding zero)
        blk.write_stream(stream)
        blk.ms = []
        for layer in range(P.LAYERS):
            if layer in skip_layers:
                continue
            blk.run_layer(layer, timing=record)
        rows = np.asarray(blk.read_h5(), np.float32).reshape(self.tokens, P.D_MODEL)
        velocity = self.head(rows[:self.video], head_mod)
        self._last_ms = (time.perf_counter() - t0) * 1e3
        self._last_layers = float(sum(blk.ms) * 1e3)
        return velocity

    def forward_cfg(self, latents: np.ndarray, pos_rows: np.ndarray, pos_len: int, neg_rows: np.ndarray, neg_len: int,
                    mod: np.ndarray, head_mod: np.ndarray, *, record: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """The two CFG branches as **one** forward of the whole DiT (``block="cfg"``): one chunk of ``2 * branch``
        joint rows, the positive branch's first, the five projections and the two norms once over both
        (``moss_block.Block(branches=2)``: a layer's weights are read once for both branches) and the attention as one
        item set per branch, each on its own cache (`moss_block.set_chunk`: no row sees the other branch's keys).

        The negative branch's skipped blocks (`SKIP_LAYERS`) are the host's: before the block's dispatch the branch's
        stream is read back and after it written back (the block's layer ran it for the positive branch's rows only) -
        the same stream the block would have left, without a second program.

        Returns the two branches' velocities, (H*W, 128) fp32 each; ``pass_ms`` the single forward's ms."""
        assert self.merged, "block='cfg' only"
        blk = self.m2
        t0 = time.perf_counter()
        n, video = self.branch, self.video
        blk.set_step(mod)  # (the norms' folds and the gates for every layer; one buffer for both branches)
        angles = np.concatenate([ST.joint_angles(self.height, self.width, pos_len, n),
                                 ST.joint_angles(self.height, self.width, neg_len, n)])
        blk.set_chunk((video + pos_len, video + neg_len), angles)  # (each branch's own cache and its key window)
        x128 = np.zeros((self.tokens, P.PATCH_EMBED.K), np.float32)  # (the video rows' latents, both branches' the same)
        x128[:video] = patchify(latents, self.height, self.width)
        x128[n:n + video] = x128[:video]
        stream = blk.embed(MC.x_panels(x128))
        stream[video:n] = pos_rows[:self.text_pad]  # (the branches' text rows; the padding zero)
        stream[n + video:] = neg_rows[:self.text_pad]
        blk.write_stream(stream)
        blk.ms = []
        skip = set(self.skip_layers)
        for layer in range(P.LAYERS):
            keep = None
            if layer in skip:  # (the negative branch's stream, as the layer found it)
                keep = np.array(blk.read_h5()[n * P.D_MODEL:])
            blk.run_layer(layer, timing=record)
            if keep is not None:
                blk.write_rows("H5", n, keep)
        rows = np.asarray(blk.read_h5(), np.float32).reshape(self.tokens, P.D_MODEL)
        cond = self.head(rows[:video], head_mod)
        uncond = self.head(rows[n:n + video], head_mod)
        self._last_ms = (time.perf_counter() - t0) * 1e3
        self._last_layers = float(sum(blk.ms) * 1e3)
        return cond, uncond

    # ---- the sampling loop

    def sample(self, positive: np.ndarray, negative: np.ndarray, *, seed: int = 0, latents: np.ndarray | None = None,
               progress: Progress | None = None) -> tuple[np.ndarray, dict[str, float]]:
        """The images' latents: ``positive`` / ``negative`` the text encoder's rows (S, 4096, bf16 values) of the two
        CFG branches. Returns the VAE's latent (1, 128, H, W) fp32 and the measured seconds per part."""
        h, w = self.height // ST.LATENT, self.width // ST.LATENT
        pos_len, neg_len = len(positive), len(negative)
        assert max(pos_len, neg_len) <= self.text_pad, (pos_len, neg_len, self.text_pad)
        pos_rows = self._text_rows(positive, pos_len)
        neg_rows = self._text_rows(negative, neg_len)
        sigmas_ = sigmas(self.steps)
        times = timesteps(sigmas_)
        if latents is None:
            latents = np.random.default_rng(seed).standard_normal((1, ST.LATENT_CHANNELS, h, w)).astype(np.float32)
        t = {}
        t0 = time.perf_counter()
        for i, timestep in enumerate(times):
            ts = time.perf_counter()
            mod, head_mod = self.mods[i], self.head_mods[i]  # (the prompt's, computed once: `modulations`)
            if self.merged:  # (the two branches' one forward: both predictions from the one pass)
                cond, uncond = self.forward_cfg(latents, pos_rows, pos_len, neg_rows, neg_len, mod, head_mod)
                t[f"step{i}.cfg_ms"] = self.pass_ms()
            else:
                cond = self.forward(latents, pos_rows, self.video + pos_len, mod, head_mod)
                t[f"step{i}.cond_ms"] = self.pass_ms()
                uncond = self.forward(latents, neg_rows, self.video + neg_len, mod, head_mod,
                                      skip_layers=self.skip_layers)
                t[f"step{i}.uncond_ms"] = self.pass_ms()
            # (the CFG combination fp32, as the official: the positive and negative predictions, then the Euler)
            velocity = unpatchify(uncond + self.guidance * (cond - uncond), self.height, self.width)
            latents = euler(latents, velocity, float(sigmas_[i]), float(sigmas_[i + 1]))
            t[f"step{i}"] = time.perf_counter() - ts
            if progress is not None:
                progress(i, t)
        t["sampling"] = time.perf_counter() - t0
        return latents, t

    def _text_rows(self, hidden: np.ndarray, length: int) -> np.ndarray:
        """The branch's text rows (``text_pad``, D_MODEL): the text projection of its ``length`` real rows, then zeros."""
        rows = np.zeros((self.text_pad, P.D_MODEL), np.float32)
        if length:
            angles = ST.joint_angles(self.height, self.width, length, self.video + length)[self.video:]
            rows[:length] = self.text(np.asarray(hidden, np.float32)[:length], angles[:length])
        return rows

    # ---- the VAE

    def load_vae(self) -> float:
        """The NPU decoder on the pipeline's ``VisionDevice`` (one device for every decode; made here unless the
        constructor was given one): its build for the pipeline's image size (``NpuVae``'s levels by the latents' size)
        and weights' load, in seconds."""
        if self.vae != "npu":
            raise RuntimeError(f"vae={self.vae!r}: the CPU decoder is the reference out of process "
                               f"(tests/moss_image/moss_vae.py); build the pipeline with vae='npu'")
        t0 = time.perf_counter()
        if self._decoder is None:
            from . import vae as V

            if self.npu is None:
                from artlite.vision.device import VisionDevice

                self.npu = VisionDevice()
                self.npu.warm()
            self._decoder = V.NpuVae(self.vae_dir, self.npu, height=self.height)
        dt = time.perf_counter() - t0
        self.timings["vae_load"] = dt
        return dt

    def decode(self, latents: np.ndarray, *, out_png: str | None = None) -> np.ndarray:
        """The pipeline's latents (1, 128, H / 16, W / 16) -> the image (1, 3, H, W) fp32 in [0, 1] on the NPU (one
        dispatch of ``models.moss_image.vae``: the BatchNorm undone and the 2 x 2 patch unpacked by its host side); the PNG
        written at ``out_png``, and the decode's seconds in ``timings["vae_decode"]``."""
        if self.vae != "npu":
            raise RuntimeError(f"vae={self.vae!r}: the CPU decoder is the reference out of process "
                               f"(tests/moss_image/moss_vae.py); build the pipeline with vae='npu'")
        self.load_vae()
        t0 = time.perf_counter()
        image = self._decoder(np.asarray(latents, np.float32))
        dt = time.perf_counter() - t0
        self.timings["vae_decode"] = dt
        if out_png:
            from PIL import Image

            pixels = (image[0].transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
            Image.fromarray(pixels).save(out_png)
        return image

    # ---- the measured pass

    def pass_ms(self) -> float:
        """The last forward's ms: its segments' step times summed (chain), or the wall time of ``_forward_m2``."""
        if self.m2 is not None:
            return self._last_ms
        steps = [r[0] for runs in self.chain.ms.values() for r in runs] + [r[0] for r in self.chain.attn_ms]
        return float(sum(steps) * 1e3)

    def preload_bytes(self) -> int:
        """Every layer's bytes as the pipeline holds them (the weight segments' BOs: `Sharded`'s sum)."""
        if self.m2 is not None:
            return self.m2.pre.bytes if self.m2.pre is not None else 0
        if self.chain is not None and self.chain.sharded_pre is not None:
            return self.chain.sharded_pre.bytes
        return 0

    def release_dit(self) -> None:
        """Drop the DiT after its latents: its 5 GiB of weights and the 1024 VAE's 7.8 GiB of DDR images do not both fit
        one process' memory at 1024 px (the sampling's timings stay in ``timings``; nothing of the DiT is used after).
        The weights' BOs go with the pack (`weights`), which the chain / block alone would keep pinned."""
        self.m2 = self.chain = None
        self.weights = None
        self.model = None
        gc.collect()
