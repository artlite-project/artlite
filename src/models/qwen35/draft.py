"""The multi-token-prediction drafter of a qwen35 / qwen35moe model on the model's decode overlay (llama.cpp's
``graph_mtp`` in ``src/models/qwen35moe.cpp`` / ``qwen35.cpp``): a draft step is one dispatch of the model's design and
hardware context, with the drafter's inputs and KV cache in separate buffers. Its block comes either from an MTP file
(``model_config.qwen_mtp_of``: Qwen3.6-35B-A3B's; the design runs the file's formats too, ``QwenOverlay(formats=)``),
with its weights in a separate buffer, or from the model file itself (Qwen3.8-27B: ``QwenImage``'s MTP block, which
the drafter streams from the model's buffer, its head the first rows of the model's: ``QwenImage.mtp_view``). A
separate image's head is the plane of its rows where the model's head is screened by that plane (the 9B's block, which
its column-major image leaves out: 0.27 GB of a draft's 0.40), its guesses chosen exactly on the host (``pick``).

The block (layer L = the model's layer count): x0 = eh_proj [enorm(emb(t_q)) | hnorm(h_{q-1})], then a full-attention
layer with a separate KV cache and an FFN (an MoE layer, or a dense one), both as the model's (``QwenOverlay``'s phases
on the drafter's image: attn_in, the attention, attn_out, then moe_in, the routing, sdown, the experts, the combine; or
gate_up, down), then the head over the residual normed by ``nextn.shared_head_norm``: rows of the file's
``output.weight``, ``HeadTable.ids`` the token of each logit. ``HEAD_ROWS`` fixed rows: the special tokens (``head_tokens``: the turn's end, tool calls, a thought's end) and
the first ids (the tokenizer's BPE merges, a frequency order: 98.6% of essay tokens, 97.9% of agents' generated ones);
then a table of ``TABLE_ROWS`` of the sequence's own tokens past them (``HeadTable.see``: the most recently seen;
identifiers of the code an agent reads leave 0.2% of its tokens out of the head, against 2.1% without; text in other
scripts, CJK or Cyrillic, keeps 6-17% out: tokens it had not used before). The row at position q (token t_q, the model's
output-normed hidden state of q - 1) writes its cache record at q and predicts t_{q+1}; the next draft's h is this row's
residual normed by shared_head_norm (``hidden_state``).

On a model's expert pool (``artlite.moe.pool``: its image's ``pool`` C) the block's MoE layer holds C of its experts
in a pool of its own: a draft step waits after its routing, as the model's steps after each MoE layer's, while the host
packs the experts it misses from the file (no staging area: the prompt's records need none of its experts).

Per step of S slots (``step``): the host writes the eh phase's input [enorm(emb) | hnorm(h)] (K 2 hidden: two K
groups) and zero residual slices; the eh phase (F_RESID | F_EMITR) adds eh_proj's rows into them and sends the
residual to attn_in. A generation round after a verify step at q .. q + S - 1 that accepted a tokens: one step of
a + 1 slots at q + 1 (the accepted tokens' rows, from the verify's hidden states, and the new token's: the first
draft) rewrites the rows the last round's drafts wrote, then one-slot steps (the next drafts).
"""

import dataclasses

import numpy as np

from artlite import _native
from artlite.decode import phases as mp
from artlite.decode.head import HEAD_ROWS, TABLE_ROWS, HeadTable, head_tokens
from artlite.decode.image import column_rows
from artlite.decode.protocol import B_F32, F_RESID, XPAY, interleave, norm_objects
from artlite.decode.screen import Screen, plane, screens
from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig
from artlite.operators.design import COLS
from artlite.overlay import Sequence

from ..sampling import max_prob
from .image import QwenImage
from .overlay import QwenOverlay


def mtp_config(gguf: GGUFFile) -> QwenConfig:
    """The config of a file with one MTP block (an MTP file, or a model file that holds its own block), with that block
    as a separate layer: layer ``num_hidden_layers`` (an attention layer) after the trunk's layers."""
    cfg = QwenConfig.from_gguf(gguf)
    if cfg.nextn_layers != 1:
        raise NotImplementedError(f"{gguf.path}: a file with one MTP block, not {cfg.nextn_layers}")
    return dataclasses.replace(cfg, num_hidden_layers=cfg.num_hidden_layers + 1, attention=(*cfg.attention, True),
                               nextn_layers=0)


class DraftImage(QwenImage):
    """The drafter's weights: per its layer "eh" (``nextn.eh_proj``, rows hidden / 8 c .. over K 2 hidden), then the
    layer's regions (an attention layer and its MoE: ``QwenImage``'s), the head normed by ``nextn.shared_head_norm``:
    ``HEAD_ROWS`` + ``TABLE_ROWS`` rows, per column its share of the fixed tokens (``head_tokens``)
    then of the table's; tiles of the model image's 9280 bytes (16 rows of Q4_0)."""

    SCREEN = False  # (a draft's logits: its head's rows as they are)
    ROT_IN = False  # (rotated: its layer's copies come from its eh phase)
    STAGING = False  # (an expert pool's: no staging area, as the prompt's records need no experts, ``draft_prefill``)

    def __init__(self, gguf: GGUFFile, cfg: QwenConfig, *, layers: list[int], rotated: bool = False,
                 plane: bool = False, pool: int = 0):
        """rotated: the drafter of a PARO checkpoint (its design's phases: ``QwenImage``'s ``rotated``, the eh phase's
        copies of the residual for the layer's q, k, v, "eh_rot"); plane: the head's rows as their plane
        (``decode.screen``: a Q6_K head's 39%; the logits estimates, ``QwenDraft.pick`` chooses exactly); pool: its MoE
        layer's expert slots (``QwenImage``'s; 0: every expert resident)."""
        self.head_plane = plane
        self.hc_head = f"blk.{layers[0]}.nextn.hc_head"  # (hyper-connections: the head's mixer, ``decode.hc``)
        self.fixed, self.table = head_tokens(gguf, HEAD_ROWS)
        super().__init__(gguf, cfg, layers=layers, vocab=len(self.fixed) + len(self.table),
                         rotated=rotated, pool=pool)

    def head_rows(self) -> np.ndarray:
        """(per column: its fixed tokens, then its table's)"""
        return np.concatenate([self.fixed.reshape(COLS, -1), self.table.reshape(COLS, -1)], 1)

    def _layer(self, layer: int) -> None:  # ty: ignore[incompatible-method-override]  # (no ``attention``: nextn_layers 0)
        H = self.cfg.hidden_size
        self._add(layer, "eh", [("eh", (f"blk.{layer}.nextn.eh_proj.weight",), column_rows(H))], 2 * H)
        super()._layer(layer)

    def _paro_layer(self, layer: int) -> None:
        H = self.cfg.hidden_size
        self._add(layer, "eh", [("eh", (f"blk.{layer}.nextn.eh_proj.weight",), column_rows(H))], 2 * H)
        self.rot_data(layer, "eh_rot", self._in_rot(layer))
        super()._paro_layer(layer)

    def _vec(self, name: str) -> np.ndarray:
        """(the head's norm: the block's shared_head_norm)"""
        return super()._vec(f"blk.{self.layers[0]}.nextn.shared_head_norm.weight" if name == "output_norm.weight" else name)

    def norm_objects(self, layer: int, name: str) -> np.ndarray:
        if layer >= 0:
            return super().norm_objects(layer, name)
        w = self.gguf.tensor(f"blk.{self.layers[0]}.nextn.shared_head_norm.weight").dequantize()
        return norm_objects(w.reshape(-1), self.tile_bytes).view(np.uint8)


def draft_image(gguf: GGUFFile) -> DraftImage:
    """A drafter file's image as its own buffer holds it (every expert resident, its head's rows)."""
    cfg = mtp_config(gguf)
    return DraftImage(gguf, cfg, layers=[cfg.num_hidden_layers - 1])


def draft_formats(gguf: GGUFFile) -> tuple[str, ...]:
    """The tile formats of a drafter file's image: its model's design runs them (``QwenOverlay(formats=)``)."""
    return tuple(sorted(draft_image(gguf).formats()))


def draft_gate_up(gguf: GGUFFile) -> tuple[tuple[int, int], ...]:
    """The rows per tile of a drafter file's gate / up blocks: its model's design takes them (``QwenOverlay(gate_up=)``)."""
    return draft_image(gguf).gate_up_tiles()


class _DraftConfig:
    from_gguf = staticmethod(mtp_config)


class QwenDraft(QwenOverlay):
    """The drafter ``gguf`` (an MTP file; None: the block of the model's own file, ``QwenImage.mtp_view``) of the model
    on ``target`` (whose design runs the drafter's formats: ``QwenOverlay(formats=)``; a PARO checkpoint's: its block
    laid out as a PARO layer of identity rotations, ``DraftImage``'s ``rotated``, its steps ``paro_steps``'). ``load``
    after the target's (its program and context; the model's own block: its weight buffer). ``table``: its head's tokens. A target of
    several sequences: a cache of each, the selected one the target's (``ModelOverlay.followers``); the table is
    one, of every sequence's tokens."""

    CONFIG, IMAGE = _DraftConfig, DraftImage
    STEPS_AHEAD = False  # (its steps follow the model's rounds, not each other)
    POOL_SKIP = False  # (its steps pool at every position)
    ROT_IN = False  # (a PARO checkpoint's drafter: its layer's copies from its eh phase, ``paro_steps``)

    def __init__(self, target: QwenOverlay, gguf: GGUFFile | None = None):
        own = gguf is None
        gguf = target.gguf if own else gguf
        cfg = mtp_config(gguf)
        tc = target.cfg
        if (cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.n_experts,
                cfg.n_experts_used, cfg.expert_ffn, cfg.shared_ffn) != (
                tc.hidden_size, tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim, tc.n_experts,
                tc.n_experts_used, tc.expert_ffn, tc.shared_ffn):
            raise ValueError(f"{gguf.path}: the drafter of another model than {target.gguf.path}")
        self.L = cfg.num_hidden_layers - 1
        lm = "output.weight" if "output.weight" in gguf else "token_embd.weight"
        # (its own head as the plane of its rows where the model's head is screened by the same plane: no format more)
        planed = (not own and not target.paro and target.image.screen and screens(gguf.tensor_info[lm][1])
                  and plane(gguf.tensor_info[lm][1]) in target.op.rows)
        image = (target.image.mtp_view(cfg) if own else DraftImage(gguf, cfg, layers=[self.L], rotated=True)
                 if target.paro else DraftImage(gguf, cfg, layers=[self.L], plane=planed, pool=target.image.pool))
        super().__init__(gguf, layers=[self.L], max_positions=target.max_positions, image=image, slots=target.SLOTS,
                         sequences=target.sequences)
        # (the host side of a plane head: the file's rows, the model's own screen where they are its head's)
        self.head_screen: Screen | None = None
        if planed:
            same = gguf is target.gguf and target.image.lm == lm and target.screen.n >= cfg.vocab_size
            norm = None if cfg.hc else self.f32(f"blk.{self.L}.nextn.shared_head_norm.weight")
            self.head_screen = target.screen if same else Screen(
                gguf, lm, norm, cfg.rms_norm_eps, cfg.vocab_size)  # (hyper-connections: the head's mixer is its norm)
        target.followers.append(self)  # (its cache of each of the model's sequences: selected with the model's)
        self.w_of = target if own else None
        assert vars(self.ash) == vars(target.ash), "the drafter's attention: the design's"
        fmts = self.image.formats()
        if not fmts <= set(target.op.rows):
            raise ValueError(f"the design's formats {sorted(target.op.rows)} lack the drafter's {sorted(fmts)}: "
                             f"QwenOverlay(formats=draft_formats(gguf))")
        if not set(self.image.gate_up_tiles()) <= set(target.op.gate_up):
            raise ValueError(f"the design's gate / up tiles of {target.op.gate_up} rows, the drafter's of "
                             f"{self.image.gate_up_tiles()}: QwenOverlay(gate_up=draft_gate_up(gguf))")
        self.target, self.op = target, target.op  # (the model's design and hardware context: ``load``)
        self.table = HeadTable(self.image, cfg.vocab_size, lambda: self.dev)

    def _phases(self) -> list[tuple[int, str]]:
        return [(self.L, "eh"), *super()._phases()]

    def _input(self, L: int) -> tuple[int, str]:
        return (L, "eh") if L == self.L and not self.cfg.hc else super()._input(L)

    def _head(self, seq: Sequence, S: int) -> None:
        self.gemv_phase(seq, (self.L, "eh"), S, (self.L, "attn_in"))

    def _eh(self, r: int) -> tuple[int, str]:
        """(hyper-connections) The input of row r's hnorm half (``_plan``)."""
        return (self.L, f"eh{r}")

    def _plan(self) -> None:
        """(hyper-connections: eh's K groups, its enorm half and its hnorm half, as inputs of their own: the enorm
        half's of the step's rows, (L, "eh"), and per row r its hnorm half's, ``_eh``; ``_streams_in``)"""
        super()._plan()
        if self.cfg.hc:
            eh = (self.L, "eh")
            e = self.inp[eh][:1]
            for r in range(self.SLOTS):
                self._add_inputs(eh)
                self.inp[self._eh(r)] = self.inp[eh][1:]
            self.inp[eh] = e
            self._sizes()

    def _groups(self, L: int, name: str, S: int) -> list[mp.Group]:
        """(hyper-connections: eh's enorm half (K group 0) of the step's slots, its rows into res; a row's hnorm half (K
        group 1), its slots the hc streams, its rows fp32: ``_streams_in``)"""
        if self.cfg.hc and name[:2] == "eh":
            region = self.image.region(L, "eh")
            if name == "eh":
                return mp.groups(region, F_RESID, S, slots=self.SLOTS)[:1]
            return mp.groups(region, 0, self.cfg.hc, block_flags={"eh": B_F32}, slots=self.SLOTS)[1:]
        return super()._groups(L, name, S)

    def _streams_in(self, seq: Sequence, S: int, run: tuple[tuple[int, str], ...]) -> None:
        """(hyper-connections) The step's input streams x_s = eh_proj [enorm(emb) | hnorm(h)_s] from eh's two K groups (a
        design of an MoE model takes K groups of 2048: ``image.payload``): per row r its pass of the hnorm half (its slots
        the hc streams of hnorm(h)), its fp32 rows drained into row r's lanes of the streams (``HcTransfers``' x in HCX:
        of a step of one slot [k block][stream 4][8], else per stream [k block][slot 4][8]); the step's first combine
        (streams as they are, res zeroed); the enorm half of the step's rows into res (F_RESID); a combine of weights 1
        (``inj0``) adds it to every stream. Each combine takes the first mixer's gamma (the run's hcc_i), the first
        after the drains' sync, the second after the first's. Then the run's other phases."""
        hc, dev, L = self.hc, self.dev, self.L
        assert run[:2] == ((L, "eh"), (L, "hcc_i")) and self.image.column_major, run
        region = self.image.region(L, "eh")
        e, h = mp.groups(region, 0, 1, slots=self.SLOTS)

        def tiles(gr: mp.Group) -> None:  # (a K group's tiles, every column's)
            for c in range(COLS):
                for o, n, dims, rep, it in mp.a_reads(region, c, gr):
                    seq.fill("A", c, dev.address("W", o), n, dims, rep, it)

        for r in range(S):
            tiles(h)
            for rg in self.inp[self._eh(r)]:
                self.input_fills(seq, rg, hc.hc, self._eh(r))
            for c in range(COLS):  # (C objects (j, stream t) of 32 rows: rows 32 j .. of stream t, k blocks 4 j ..)
                x = dev.address("ACT", hc.hcx[hc.nc % len(hc.hcx)] + c * hc.col)
                if S == 1:
                    seq.drain("C", c, x, 512, (8, 4, 32, 8), 8, (128, 8))
                else:
                    seq.drain("C", c, x + 32 * r, 512, (8, 4, 32, 2 * XPAY // 4), 8, (128, 8))
        self.weight_run(seq, run[1:2])
        seq.sync()
        hc.combine(seq, S, first=True)
        tiles(e)
        for rg in self.inp[(L, "eh")]:
            self.input_fills(seq, rg, S, (L, "eh"))
        self.weight_run(seq, run[1:2])
        seq.sync()
        hc.combine(seq, S, inj=hc.inj0)
        self.weight_run(seq, run[2:])

    def f32(self, name: str) -> np.ndarray:
        return super().f32(f"blk.{self.L}.nextn.shared_head_norm.weight" if name == "output_norm.weight" else name)

    @property
    def h_width(self) -> int:
        """The width of a row's h: the hidden size (hyper-connections: the residual's streams, hc of them)."""
        return self.H * (self.cfg.hc or 1)

    def inputs(self, emb: np.ndarray, h: np.ndarray) -> np.ndarray:
        """The eh phase's input (S, 2 hidden) fp32: [enorm(emb) | hnorm(h)] of the slots' token embeddings and the
        hidden states before them (S, hidden each); hyper-connections (S, hc, 2 hidden): h (S, hc hidden) normed over
        all its streams, each stream's [enorm(emb) | its part]."""
        eps, b = self.cfg.rms_norm_eps, f"blk.{self.L}.nextn."

        def norm(x: np.ndarray, w: str) -> np.ndarray:
            x = np.asarray(x, np.float32)
            r = 1 / np.sqrt((x * x).mean(-1, keepdims=True, dtype=np.float32) + np.float32(eps))
            return x * r * self.f32(b + w)

        e, hn = norm(emb, "enorm.weight"), norm(h, "hnorm.weight")
        if self.cfg.hc:
            hn = hn.reshape(len(hn), self.cfg.hc, self.H)
            return np.concatenate([np.broadcast_to(e[:, None], hn.shape), hn], -1)
        return np.concatenate([e, hn], -1)

    def step(  # ty: ignore[incompatible-method-override]  # (a drafter's step: its rows' emb and h)
            self, emb: np.ndarray, h: np.ndarray, position: int, *, logits: bool = True
            ) -> np.ndarray | None:
        """A step of S = len(emb) <= SLOTS rows at positions position .. position + S - 1 (their cache records): emb (S,
        hidden) their tokens' embeddings, h (S, ``h_width``) the hidden states of the positions before them. Returns the
        head's logits (S, vocab) bf16 (the tokens ``ids``; a view of the NPU's buffer, valid until the next step), or
        None."""
        x = self.inputs(emb.reshape(-1, self.H), h.reshape(-1, self.h_width))
        S = x.shape[0]
        assert 1 <= S <= self.SLOTS
        if self._metas_s != (S, self.start):
            self._metas(S)
        self._set_branch(None, position, S)  # (its attention's rows' masks and K lanes)
        if self.cfg.hc:  # (eh's enorm half of the rows, each row's hnorm half of its streams: ``_streams_in``)
            self._write_phase_input((self.L, "eh"), x[:, 0], S)
            for r in range(S):
                self._write_phase_input(self._eh(r), x[r], self.cfg.hc)
            return self._run(S, position, logits)  # ty: ignore[invalid-explicit-return]  # (never screened)
        self._write_loadr(np.zeros((S, self.H), np.float32))
        for rg in self.inp[(self.L, "eh")]:
            xs = interleave(x[:, rg.k0:rg.k0 + rg.K], self.sp(S, (self.L, "eh")))
            self._write_input(rg, xs.view(np.uint8).reshape(-1))
        return self._run(S, position, logits)  # ty: ignore[invalid-explicit-return]  # (never screened)

    def hidden_state(self, slot: int = 0) -> np.ndarray:
        """The next draft's h of a slot of the last step (``h_width``,) fp32: its residual before the head, normed by
        shared_head_norm (hyper-connections: the residual's streams after the step's last combine)."""
        if self.cfg.hc:
            return self.hc.streams(self.last_s)[slot].reshape(-1)
        x = self.hidden(-1, slot)
        eps = np.float32(self.cfg.rms_norm_eps)
        r = 1 / np.sqrt((x * x).mean(dtype=np.float32) + eps)
        return x * r * self.f32(f"blk.{self.L}.nextn.shared_head_norm.weight")

    def head_input(self, slot: int = 0) -> np.ndarray:
        """The head's input of a slot of the last step (hidden,) fp32: ``hidden_state`` (hyper-connections: its head
        mixer's output)."""
        return self.hidden(-1, slot) if self.cfg.hc else self.hidden_state(slot)

    def pick(self, logits: np.ndarray, slot: int) -> tuple[int, float]:
        """A step's guess in a slot: the index of its largest logit (the token ``table.ids[i]``) and its probability. A
        plane head (``head_screen``): the ``PICK`` largest of the plane's logits (``decode.screen``: each ~0.75 from its
        exact one) computed exactly from the file's rows against the head's input (``head_input``); the probability's
        tail from the plane's logits (their sum past the candidates, at the candidates' mean 1 / (1 - rho))."""
        row = logits[slot]
        if self.head_screen is None:
            return max_prob(row)
        ids, sc = self.table.ids, self.head_screen
        cand = np.asarray(_native.top_logits(row.view(np.uint16), PICK)[1], np.int64)
        tok = ids[cand].astype(np.int32)
        exact = sc.exact(tok, self.head_input(slot).astype(np.float32)).astype(np.float64)
        j = int(np.argmax(exact))
        i0, p0 = max_prob(row)  # (the plane's: its largest logit r0 and their sum, 1 / p0 times e^r0)
        raw = row[cand].astype(np.float64)
        r0 = float(row[i0])
        tail = max(1.0 / p0 - float(np.exp(raw - r0).sum()), 0.0)
        s = float(sc.scale[tok].mean())
        z = float(np.exp(exact - exact[j]).sum()) + tail * np.exp(s * r0 - exact[j])
        return int(cand[j]), float(1.0 / z)


PICK = 64  # a plane head's largest logits that ``QwenDraft.pick`` computes exactly (32 already choose as the exact
# head's argmax on the 9B's oracle rows, 8 do not: two rows 0.3 apart)


__all__ = ["HEAD_ROWS", "TABLE_ROWS", "DraftImage", "HeadTable", "QwenDraft", "draft_formats", "draft_gate_up", "head_tokens",
           "mtp_config"]
