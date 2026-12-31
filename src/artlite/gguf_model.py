"""GGUF model files: their metadata and tensors with their quantization fields (GGUF names), read from the file's
memory map (``GGUFFile``).

A GGUF tensor of a quantized type is a (rows, row_bytes) uint8 matrix of
ggml blocks along the row (the reduction dimension K of a linear layer).
:class:`QTensor` keeps those raw bytes and extracts the per-format fields
(scales, mins, integer codes) exactly, so NPU packers can re-lay them out
losslessly (only fp16 scales become bf16, NPU side). ``dequantize`` gives
the fp32 weights the ggml reference would compute.

Supported: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS,
IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4, NVFP4 (their tables: gguf-py's, ``iq1_grid``, ``iq2_grid``,
``iq3xxs_grid``, ``iq3s_grid``, ``IQ4_VALUES``, ``MXFP4_VALUES``, ``UE4M3_HALF``). A tensor of another type is listed
(``tensor_info``: its size unknown, None) and raises NotImplementedError when read.

llama.cpp's converter permutes the rows of a Llama's attn_q / attn_k per head (interleaved rotary pairs):
:func:`unpermute_rows` gives the rotate-half order (the weight images take the rows in that order).

A model split by llama.cpp's gguf-split (``<prefix>-00001-of-0000N.gguf``, the metadata's ``split.count``) opens from
its first file: the metadata is the first file's, the tensors are every file's (``split_paths``).
"""

import json
import math
import os
import re
import struct
from dataclasses import dataclass

import numpy as np
from ml_dtypes import bfloat16

from . import _native


def _f16(b: np.ndarray) -> np.ndarray:
    """(..., 2) uint8 -> (...) float32 of the little-endian fp16."""
    return np.ascontiguousarray(b).view(np.float16)[..., 0].astype(np.float32)


@dataclass
class QTensor:
    """One weight matrix (rows = output features, cols = K)."""

    name: str
    qtype: str  # "F32", "BF16", "Q4_0", ...
    rows: int
    cols: int
    raw: np.ndarray  # (rows, row_bytes) uint8 for quantized types, else (rows, cols)

    def blocks(self, block_bytes: int) -> np.ndarray:
        """(rows, n_blocks, block_bytes) view of the raw data."""
        return self.raw.reshape(self.rows, -1, block_bytes)

    def fields(self) -> dict[str, np.ndarray]:
        """Exact quantization fields of the tensor.

        Q4_0:  d (rows, cols/32) f32 (fp16 values), q (rows, cols) u8 in [0, 15]; w = d (q - 8)
        Q4_1:  d, m (rows, cols/32), q u8 in [0, 15];                              w = d q + m
        Q5_0:  d (rows, cols/32), q u8 in [0, 31] (the high bits: a u32 per block); w = d (q - 16)
        Q5_1:  d, m (rows, cols/32), q as Q5_0's;                                  w = d q + m
        Q8_0:  d (rows, cols/32), q (rows, cols) i8;                               w = d q
        Q2_0:  d (rows, cols/64), q (rows, cols) u8 in [0, 3];                     w = d (q - 1)
        Q4_K:  d, dmin (rows, cols/256), sc, mn (rows, cols/256, 8) u8 in [0, 63],
               q u8 in [0, 15];                          w = d sc_j q - dmin mn_j (j = 32-group)
        Q5_K:  as Q4_K, q u8 in [0, 31] (the high bit from the qh plane)
        Q6_K:  d (rows, cols/256), sc (rows, cols/256, 16) i8, q u8 in [0, 63];
                                                         w = d sc_j (q - 32) (j = 16-group)
        Q2_K:  d, dmin (rows, cols/256), sc, mn (rows, cols/256, 16) u8 in [0, 15], q u8 in [0, 3];
                                                         w = d sc_j q - dmin mn_j (j = 16-group)
        Q3_K:  d (rows, cols/256), sc (rows, cols/256, 16) i8 in [-32, 31], q u8 in [0, 7] (the
               low 2 bits | 4 x the hmask bit);           w = d sc_j (q - 4) (j = 16-group)
        IQ3_XXS: d (rows, cols/256), ls (rows, cols/32) u8 in [0, 15], idx (rows, cols/4) u8 grid indices
               (``iq3xxs_grid``: 4 values per entry), signs (rows, cols/8) u8 7-bit sign fields (bit j: value j
               negative; the 8th sign their parity), q (rows, cols) i8 in [-62, 62] the signed grid values;
                                                         w = d (2 ls_j + 1) / 4 q (j = 32-group)
        IQ3_S: d (rows, cols/256), sc (rows, cols/32) u8 in [0, 15], idx (rows, cols/4) u16 grid indices in [0, 511]
               (``iq3s_grid``: 4 values per entry), signs (rows, cols/8) u8 (bit j: value j negative), q (rows, cols)
               i8 in [-15, 15] the signed grid values;   w = d (1 + 2 sc_j) q (j = 32-group)
        IQ2_XXS: d (rows, cols/256), ls (rows, cols/32) u8 in [0, 15], idx (rows, cols/8) u8 grid indices
               (``iq2_grid``: 8 values per entry), signs (rows, cols/8) u8 7-bit sign fields (as IQ3_XXS's), q (rows,
               cols) i8 in [-43, 43] the signed grid values; w = d (2 ls_j + 1) / 8 q (j = 32-group)
        IQ2_XS: d (rows, cols/256), sc (rows, cols/16) u8 in [0, 15], idx (rows, cols/8) u16 grid indices in [0, 511],
               signs (rows, cols/8) u8 7-bit sign fields, q;  w = d (2 sc_j + 1) / 8 q (j = 16-group)
        IQ2_S: d (rows, cols/256), sc (rows, cols/16) u8 in [0, 15], idx (rows, cols/8) u16 grid indices in [0, 1023],
               signs (rows, cols/8) u8 (bit j: value j negative), q;  w = d (2 sc_j + 1) / 8 q (j = 16-group)
        IQ1_S: d (rows, cols/256), sc (rows, cols/32) u8 in [0, 7], dneg (rows, cols/32) u8 (1: the group's delta is
               -1/8), idx (rows, cols/8) u16 grid indices in [0, 2047] (``iq1_grid``: 8 values per entry, each in
               {-1, 0, 1}), q (rows, cols) i8 = 8 g + delta in {-9, -7, -1, 1, 7, 9} (g the grid value, delta = +-1);
                                                         w = d (2 sc_j + 1) q / 8 (j = 32-group)
        IQ1_M: d (rows, cols/256) (the fp16 of the scales' top nibbles), sc (rows, cols/16) u8 in [0, 7], dneg (rows,
               cols/8) u8 (a delta per 8-k block), idx (rows, cols/8) u16, q as IQ1_S's;
                                                         w = d (2 sc_j + 1) q / 8 (j = 16-group)
        IQ4_NL: d (rows, cols/32), q (rows, cols) u8 in [0, 15] (Q4_0's order);
                                                         w = d IQ4_VALUES[q]
        IQ4_XS: d (rows, cols/256), ls (rows, cols/32) u8 in [0, 63], q (rows, cols) u8 in [0, 15] (a 32-group's as
               Q4_0's);                                  w = d (ls_j - 32) IQ4_VALUES[q] (j = 32-group)
        MXFP4: e (rows, cols/32) u8 E8M0 exponents, d (rows, cols/32) = 2^(e - 128), half their values (ggml's), q (rows,
               cols) u8 in [0, 15] E2M1 codes (Q4_0's order);
                                                         w = d MXFP4_VALUES[q] (exact in fp32)
        NVFP4: sc (rows, cols/16) u8 UE4M3 scales, d (rows, cols/16) their values halved (``UE4M3_HALF``: ggml's, 0x7F
               as 0, the sign bit ignored), q (rows, cols) u8 in [0, 15] E2M1 codes (a 16-group's as Q4_0's);
                                                         w = d MXFP4_VALUES[q] (j = 16-group; exact in fp32)
        BF16:  w (rows, cols) u16 bf16 bit patterns
        F16:   w (rows, cols) float16
        F32:   w (rows, cols) float32
        """
        t = self.qtype
        if t == "F32":
            return {"w": self.raw}
        if t == "BF16":
            return {"w": np.ascontiguousarray(self.raw).view(np.uint16)}
        if t == "F16":
            return {"w": self.raw.view(np.float16)}
        if t == "Q4_0":
            b = self.blocks(18)
            q = np.empty((self.rows, b.shape[1], 32), np.uint8)
            q[..., :16] = b[..., 2:] & 0xF
            q[..., 16:] = b[..., 2:] >> 4
            return {"d": _f16(b[..., 0:2]), "q": q.reshape(self.rows, self.cols)}
        if t == "Q4_1":
            b = self.blocks(20)
            q = np.empty((self.rows, b.shape[1], 32), np.uint8)
            q[..., :16] = b[..., 4:] & 0xF
            q[..., 16:] = b[..., 4:] >> 4
            return {"d": _f16(b[..., 0:2]), "m": _f16(b[..., 2:4]), "q": q.reshape(self.rows, self.cols)}
        if t in ("Q5_0", "Q5_1"):
            b = self.blocks(22 if t == "Q5_0" else 24)
            q = np.unpackbits(b[..., -20:-16], axis=-1, bitorder="little") << 4
            q[..., :16] |= b[..., -16:] & 0xF
            q[..., 16:] |= b[..., -16:] >> 4
            m = {"m": _f16(b[..., 2:4])} if t == "Q5_1" else {}
            return {"d": _f16(b[..., 0:2])} | m | {"q": q.reshape(self.rows, self.cols)}
        if t == "Q8_0":
            b = self.blocks(34)
            return {"d": _f16(b[..., 0:2]), "q": np.ascontiguousarray(b[..., 2:]).view(np.int8).reshape(self.rows, self.cols)}
        if t == "Q2_0":  # (element j of a 64-block: bits 2 (j % 4) of qs[j / 4])
            b = self.blocks(18)
            q = (b[..., 2:, None] >> np.arange(0, 8, 2, dtype=np.uint8)) & 3
            return {"d": _f16(b[..., 0:2]), "q": q.reshape(self.rows, self.cols)}
        if t in ("Q4_K", "Q5_K"):
            b = self.blocks(144 if t == "Q4_K" else 176)
            s = b[..., 4:16]
            lo, hi, top = s[..., 0:4], s[..., 4:8], s[..., 8:12]
            sc = np.concatenate([lo & 63, (top & 0xF) | ((lo >> 6) << 4)], axis=-1)
            mn = np.concatenate([hi & 63, (top >> 4) | ((hi >> 6) << 4)], axis=-1)
            qs = b[..., 16 if t == "Q4_K" else 48:].reshape(self.rows, -1, 4, 32)
            q = np.stack([qs & 0xF, qs >> 4], axis=3)  # (rows, nb, 4 chunks, 2 halves, 32)
            if t == "Q5_K":  # group g = 2 chunk + half: bit g of qh[l] is the high bit of element l
                qh = b[..., 16:48]
                hb = (qh[..., None, :] >> np.arange(8, dtype=np.uint8)[:, None]) & 1  # (rows, nb, 8, 32)
                q = q | (hb.reshape(q.shape) << 4)
            return {"d": _f16(b[..., 0:2]), "dmin": _f16(b[..., 2:4]), "sc": sc, "mn": mn,
                    "q": q.reshape(self.rows, self.cols)}
        if t == "Q6_K":
            b = self.blocks(210)
            ql = b[..., 0:128].reshape(self.rows, -1, 2, 64)
            qh = b[..., 128:192].reshape(self.rows, -1, 2, 32)
            q = np.empty((self.rows, b.shape[1], 2, 4, 32), np.uint8)
            q[..., 0, :] = (ql[..., :32] & 0xF) | (((qh >> 0) & 3) << 4)
            q[..., 1, :] = (ql[..., 32:] & 0xF) | (((qh >> 2) & 3) << 4)
            q[..., 2, :] = (ql[..., :32] >> 4) | (((qh >> 4) & 3) << 4)
            q[..., 3, :] = (ql[..., 32:] >> 4) | (((qh >> 6) & 3) << 4)
            sc = np.ascontiguousarray(b[..., 192:208]).view(np.int8)
            return {"d": _f16(b[..., 208:210]), "sc": sc, "q": q.reshape(self.rows, self.cols)}
        if t in ("Q2_K", "Q3_K"):
            # element 128 n + 32 j + 16 h + l: bits 2 j of qs[32 n + 16 h + l] (Q3_K: the high bit is bit
            # 4 n + j of hmask[16 h + l])
            b = self.blocks(84 if t == "Q2_K" else 110)
            nb = b.shape[1]
            qs = b[..., 16:80] if t == "Q2_K" else b[..., 32:96]
            j = np.arange(4, dtype=np.uint8).reshape(1, 1, 1, 4, 1, 1)
            q = (qs.reshape(self.rows, nb, 2, 1, 2, 16) >> (2 * j)) & 3  # (rows, nb, n, j, h, l)
            if t == "Q2_K":
                s = b[..., 0:16]
                return {"d": _f16(b[..., 80:82]), "dmin": _f16(b[..., 82:84]), "sc": s & 0xF, "mn": s >> 4,
                        "q": q.reshape(self.rows, self.cols)}
            n = np.arange(2, dtype=np.uint8).reshape(1, 1, 2, 1, 1, 1)
            q = q | (((b[..., 0:32].reshape(self.rows, nb, 1, 1, 2, 16) >> (4 * n + j)) & 1) << 2)
            # 6-bit scales: low nibbles of bytes 0 .. 7 (scales 0 .. 7) then their high nibbles (8 .. 15), the
            # high crumbs of scale 4 k + i in bits 2 k of byte 8 + i
            s = b[..., 96:108]
            lo = np.concatenate([s[..., :8] & 0xF, s[..., :8] >> 4], axis=-1)
            hi = (s[..., 8:12, None] >> (2 * np.arange(4, dtype=np.uint8))) & 3  # (rows, nb, i, k)
            sc = lo | (hi.transpose(0, 1, 3, 2).reshape(self.rows, nb, 16) << 4)
            return {"d": _f16(b[..., 108:110]), "sc": (sc.astype(np.int16) - 32).astype(np.int8),
                    "q": q.reshape(self.rows, self.cols)}
        if t == "IQ3_XXS":
            # 98 B per 256: d, qs[0 .. 63] the grid indices (4 values each, in k order), 8 words (one per 32 k): four
            # 7-bit sign fields (bits 7 l .., 8 values each) and ls (bits 28 .. 31)
            b = self.blocks(98)
            nb = b.shape[1]
            idx = np.ascontiguousarray(b[..., 2:66])
            words = np.ascontiguousarray(b[..., 66:98]).view("<u4")  # (rows, nb, 8)
            sg = ((words[..., None] >> np.array([0, 7, 14, 21], np.uint32)) & 0x7F).astype(np.uint8)  # (rows, nb, 8, 4)
            s8 = sg | (_PARITY7[sg] << 7)
            neg = ((s8[..., None] >> np.arange(8, dtype=np.uint8)) & 1).astype(bool)  # (rows, nb, 8, 4, 8)
            g = iq3xxs_grid()[idx].reshape(neg.shape)
            return {"d": _f16(b[..., 0:2]), "ls": (words >> 28).astype(np.uint8).reshape(self.rows, nb * 8),
                    "idx": idx.reshape(self.rows, nb * 64), "signs": sg.reshape(self.rows, nb * 32),
                    "q": np.where(neg, -g, g).reshape(self.rows, self.cols)}
        if t == "IQ3_S":
            # 110 B per 256: d, qs[0 .. 63] the indices' low 8 bits (4 values each, in k order), qh[0 .. 7] (bit j of
            # byte i: index 8 i + j's 9th bit), signs[0 .. 31] (bit j of byte f: value 8 f + j negative), scales[0 .. 3]
            # (group 2 i in the low nibble of byte i, 2 i + 1 in the high)
            b = self.blocks(110)
            nb = b.shape[1]
            qh = (b[..., 66:74, None] >> np.arange(8, dtype=np.uint8)) & 1  # (rows, nb, 8 groups, 8)
            idx = b[..., 2:66].astype(np.uint16) | (qh.reshape(self.rows, nb, 64).astype(np.uint16) << 8)
            sg = np.ascontiguousarray(b[..., 74:106])
            neg = ((sg[..., None] >> np.arange(8, dtype=np.uint8)) & 1).astype(bool)  # (rows, nb, 32, 8)
            g = iq3s_grid()[idx].reshape(neg.shape)
            sc = np.stack([b[..., 106:110] & 0xF, b[..., 106:110] >> 4], -1).reshape(self.rows, nb * 8)
            return {"d": _f16(b[..., 0:2]), "sc": sc, "idx": idx.reshape(self.rows, nb * 64),
                    "signs": sg.reshape(self.rows, nb * 32), "q": np.where(neg, -g, g).reshape(self.rows, self.cols)}
        if t in ("IQ2_XXS", "IQ2_XS", "IQ2_S"):
            return self._iq2_fields(t)
        if t in ("IQ1_S", "IQ1_M"):
            return self._iq1_fields(t)
        if t == "IQ4_NL":
            b = self.blocks(18)
            q = np.empty((self.rows, b.shape[1], 32), np.uint8)
            q[..., :16] = b[..., 2:] & 0xF
            q[..., 16:] = b[..., 2:] >> 4
            return {"d": _f16(b[..., 0:2]), "q": q.reshape(self.rows, self.cols)}
        if t == "IQ4_XS":
            # 136 B per 256: d, scales_h (u16: bits 2 j of group j's 6-bit scale ls), scales_l[0 .. 3] (group 2 i's low 4
            # bits in the low nibble of byte i, 2 i + 1's in the high), qs (per 32-group 16 bytes: Q4_0's order)
            b = self.blocks(136)
            nb = b.shape[1]
            sh = np.ascontiguousarray(b[..., 2:4]).view("<u2")  # (rows, nb, 1)
            hi = ((sh >> (2 * np.arange(8, dtype=np.uint16))) & 3).astype(np.uint8)  # (rows, nb, 8)
            lo = np.stack([b[..., 4:8] & 0xF, b[..., 4:8] >> 4], -1).reshape(self.rows, nb, 8)
            qs = b[..., 8:].reshape(self.rows, nb, 8, 16)
            q = np.concatenate([qs & 0xF, qs >> 4], -1)  # (rows, nb, 8, 32)
            return {"d": _f16(b[..., 0:2]), "ls": (lo | hi << 4).reshape(self.rows, nb * 8),
                    "q": q.reshape(self.rows, self.cols)}
        if t == "MXFP4":
            b = self.blocks(17)
            q = np.empty((self.rows, b.shape[1], 32), np.uint8)
            q[..., :16] = b[..., 1:] & 0xF
            q[..., 16:] = b[..., 1:] >> 4
            e = np.ascontiguousarray(b[..., 0])
            d = np.ldexp(np.float32(1), e.astype(np.int32) - 128)
            return {"e": e, "d": d.astype(np.float32), "q": q.reshape(self.rows, self.cols)}
        if t == "NVFP4":  # (36 B per 64: 4 UE4M3 scales, then per 16-group 8 bytes of Q4_0's order)
            b = self.blocks(36)
            nb = b.shape[1]
            sc = np.ascontiguousarray(b[..., :4]).reshape(self.rows, nb * 4)
            qs = b[..., 4:].reshape(self.rows, nb, 4, 8)
            q = np.concatenate([qs & 0xF, qs >> 4], -1)  # (rows, nb, 4, 16)
            return {"sc": sc, "d": UE4M3_HALF[sc], "q": q.reshape(self.rows, self.cols)}
        raise ValueError(f"{self.name}: no quantization fields for {t}")

    def _iq2_fields(self, t: str) -> dict[str, np.ndarray]:
        """The fields of IQ2_XXS (66 B per 256: d, per 32-group a word of its 4 grid indices and a word of four 7-bit
        sign fields (bits 7 l ..) and ls (bits 28 .. 31)), IQ2_XS (74 B: d, qs[32] u16 = index | sign field << 9,
        scales[8]: 16-group 2 i in the low nibble of byte i, 2 i + 1 in the high) and IQ2_S (82 B: d, qs[0 .. 31] the
        indices' low bytes, signs[32] (bit j of byte f: value 8 f + j negative), qh[8] (index 4 i + l's bits 8, 9 at bits
        2 l of byte i), scales[8] as IQ2_XS's)."""
        b = self.blocks({"IQ2_XXS": 66, "IQ2_XS": 74, "IQ2_S": 82}[t])
        nb = b.shape[1]
        out = {"d": _f16(b[..., 0:2])}
        if t == "IQ2_XXS":
            words = np.ascontiguousarray(b[..., 2:66]).view("<u4").reshape(self.rows, nb, 8, 2)
            idx = np.ascontiguousarray(words[..., 0]).view(np.uint8).reshape(self.rows, nb, 32).astype(np.uint16)
            sg = ((words[..., 1, None] >> np.array([0, 7, 14, 21], np.uint32)) & 0x7F).astype(np.uint8)
            sg = sg.reshape(self.rows, nb, 32)
            out["ls"] = (words[..., 1] >> 28).astype(np.uint8).reshape(self.rows, nb * 8)
            s8 = sg | (_PARITY7[sg] << 7)
        else:
            sc = b[..., -8:]
            out["sc"] = np.stack([sc & 0xF, sc >> 4], -1).reshape(self.rows, nb * 16)
            if t == "IQ2_XS":
                qs = np.ascontiguousarray(b[..., 2:66]).view("<u2")  # (rows, nb, 32)
                idx, sg = qs & 0x1FF, (qs >> 9).astype(np.uint8)
                s8 = sg | (_PARITY7[sg] << 7)
            else:
                qh = (b[..., 66:74, None] >> (2 * np.arange(4, dtype=np.uint8))) & 3  # (rows, nb, 8, 4)
                idx = b[..., 2:34].astype(np.uint16) | (qh.reshape(self.rows, nb, 32).astype(np.uint16) << 8)
                sg = s8 = np.ascontiguousarray(b[..., 34:66])
        neg = ((s8[..., None] >> np.arange(8, dtype=np.uint8)) & 1).astype(bool)  # (rows, nb, 32, 8)
        g = iq2_grid(t)[idx]
        out.update(idx=idx.reshape(self.rows, nb * 32), signs=sg.reshape(self.rows, nb * 32),
                   q=np.where(neg, -g, g).reshape(self.rows, self.cols))
        return out

    def _iq1_fields(self, t: str) -> dict[str, np.ndarray]:
        """The fields of IQ1_S (50 B per 256: d, qs[32] the indices' low bytes, qh[8] u16 per 32-group: index 4 i + l's
        bits 8 .. 10 at bits 3 l, the scale at bits 12 .. 14, the delta's sign at bit 15) and IQ1_M (56 B: qs[32], qh[16]
        a byte per two 8-k blocks: block 2 m's index bits 8 .. 10 and delta sign in bits 0 .. 3, block 2 m + 1's in bits
        4 .. 7, scales[8] = 4 u16: 16-group 4 m + n's scale at bits 3 n of word m, d's fp16 in the words' top nibbles,
        word m's at bits 4 m)."""
        b = self.blocks(50 if t == "IQ1_S" else 56)
        nb = b.shape[1]
        if t == "IQ1_S":
            qh = np.ascontiguousarray(b[..., 34:50]).view("<u2")  # (rows, nb, 8)
            hi = (qh[..., None] >> (3 * np.arange(4, dtype=np.uint16))) & 7  # (rows, nb, 8, 4)
            idx = b[..., 2:34].astype(np.uint16) | (hi.reshape(self.rows, nb, 32) << 8)
            out = {"d": _f16(b[..., 0:2]), "sc": ((qh >> 12) & 7).astype(np.uint8).reshape(self.rows, nb * 8),
                   "dneg": (qh >> 15).astype(np.uint8).reshape(self.rows, nb * 8)}
            dneg = np.repeat(out["dneg"].reshape(self.rows, nb * 8), 4, -1)  # (per 8-k block)
        else:
            qh = b[..., 32:48, None] >> np.array([0, 4], np.uint8)  # (rows, nb, 16, 2)
            idx = b[..., 0:32].astype(np.uint16) | ((qh & 7).reshape(self.rows, nb, 32).astype(np.uint16) << 8)
            sw = np.ascontiguousarray(b[..., 48:56]).view("<u2")  # (rows, nb, 4)
            d = (sw >> 12).astype(np.uint16) << (4 * np.arange(4, dtype=np.uint16))
            d = np.bitwise_or.reduce(d, axis=-1).astype(np.uint16)
            sc = (sw[..., None] >> (3 * np.arange(4, dtype=np.uint16))) & 7  # (rows, nb, 4, 4)
            dneg = ((qh >> 3) & 1).reshape(self.rows, nb * 32).astype(np.uint8)
            out = {"d": d.view(np.float16).astype(np.float32), "sc": sc.astype(np.uint8).reshape(self.rows, nb * 16),
                   "dneg": dneg}
        g = iq1_grid()[idx].astype(np.int8)  # (rows, nb, 32, 8)
        q = 8 * g + np.where(dneg.reshape(self.rows, nb, 32, 1) != 0, -1, 1).astype(np.int8)
        out.update(idx=idx.reshape(self.rows, nb * 32), q=q.reshape(self.rows, self.cols))
        return out

    def dequantize(self) -> np.ndarray:
        """fp32 (rows, cols) weights, computed from :meth:`fields`."""
        t = self.qtype
        if t == "F32":
            return self.raw.astype(np.float32)
        if t in ("F16", "BF16"):
            return self.raw.astype(np.float32) if t == "F16" else np.ascontiguousarray(self.raw).view(bfloat16).astype(np.float32)
        f = self.fields()
        r = self.rows
        if t == "Q4_0":
            w = f["d"][..., None] * (f["q"].reshape(r, -1, 32).astype(np.float32) - 8.0)
        elif t == "Q5_0":
            w = f["d"][..., None] * (f["q"].reshape(r, -1, 32).astype(np.float32) - 16.0)
        elif t in ("Q4_1", "Q5_1"):
            w = f["d"][..., None] * f["q"].reshape(r, -1, 32) + f["m"][..., None]
        elif t == "Q8_0":
            w = f["d"][..., None] * f["q"].reshape(r, -1, 32).astype(np.float32)
        elif t == "Q2_0":
            w = f["d"][..., None] * (f["q"].reshape(r, -1, 64).astype(np.float32) - 1.0)
        elif t in ("Q4_K", "Q5_K"):
            a = f["d"][..., None] * f["sc"]  # (r, nb, 8)
            b = f["dmin"][..., None] * f["mn"]
            w = a[..., None] * f["q"].reshape(r, -1, 8, 32) - b[..., None]
        elif t in ("Q6_K", "Q3_K"):
            a = f["d"][..., None] * f["sc"].astype(np.float32)  # (r, nb, 16)
            w = a[..., None] * (f["q"].reshape(r, -1, 16, 16).astype(np.float32) - (32.0 if t == "Q6_K" else 4.0))
        elif t == "Q2_K":
            a = f["d"][..., None] * f["sc"].astype(np.float32)  # (r, nb, 16)
            b = f["dmin"][..., None] * f["mn"].astype(np.float32)
            w = a[..., None] * f["q"].reshape(r, -1, 16, 16).astype(np.float32) - b[..., None]
        elif t == "IQ3_XXS":  # (db = d (0.5 + ls) 0.5: ggml's operation order, exact in fp32)
            db = (np.repeat(f["d"], 8, axis=-1) * (np.float32(0.5) + f["ls"].astype(np.float32))) * np.float32(0.5)
            w = db[..., None] * f["q"].reshape(r, -1, 32).astype(np.float32)
        elif t == "IQ3_S":  # (exact in fp32: d (1 + 2 sc) q has at most 20 significant bits)
            db = np.repeat(f["d"], 8, axis=-1) * (1 + 2 * f["sc"].astype(np.float32))
            w = db[..., None] * f["q"].reshape(r, -1, 32).astype(np.float32)
        elif t == "IQ2_XXS":  # (db = d (0.5 + ls) 0.25: ggml's order, exact in fp32)
            db = (np.repeat(f["d"], 8, axis=-1) * (np.float32(0.5) + f["ls"].astype(np.float32))) * np.float32(0.25)
            w = db[..., None] * f["q"].reshape(r, -1, 32).astype(np.float32)
        elif t in ("IQ2_XS", "IQ2_S"):
            db = (np.repeat(f["d"], 16, axis=-1) * (np.float32(0.5) + f["sc"].astype(np.float32))) * np.float32(0.25)
            w = db[..., None] * f["q"].reshape(r, -1, 16).astype(np.float32)
        elif t in ("IQ1_S", "IQ1_M"):  # (dl = d (2 sc + 1), then dl (g +- 1/8): exact in fp32)
            n = 32 if t == "IQ1_S" else 16
            dl = np.repeat(f["d"], 256 // n, axis=-1) * (2 * f["sc"].astype(np.float32) + 1)
            w = dl[..., None] * (f["q"].reshape(r, -1, n).astype(np.float32) * np.float32(0.125))
        elif t == "IQ4_NL":
            w = f["d"][..., None] * IQ4_VALUES[f["q"]].reshape(r, -1, 32).astype(np.float32)
        elif t in ("MXFP4", "NVFP4"):
            w = f["d"][..., None] * MXFP4_VALUES[f["q"]].reshape(r, -1, 32 if t == "MXFP4" else 16).astype(np.float32)
        elif t == "IQ4_XS":  # (dl = d (ls - 32), then dl v: ggml's order, exact in fp32)
            dl = np.repeat(f["d"], 8, axis=-1) * (f["ls"].astype(np.float32) - 32)
            w = dl[..., None] * IQ4_VALUES[f["q"]].reshape(r, -1, 32).astype(np.float32)
        else:
            raise ValueError(t)
        return np.ascontiguousarray(w, dtype=np.float32).reshape(r, self.cols)


_PARITY7 = np.array([i.bit_count() & 1 for i in range(128)], np.uint8)  # (IQ3_XXS: a sign field's 8th sign)


def iq3xxs_grid() -> np.ndarray:
    """IQ3_XXS's grid (ggml's ``iq3xxs_grid``, from gguf-py): (256, 4) int8, entry i = the 4 values of index i, each in
    {4, 12, 20, 28, 36, 44, 52, 62}."""
    from gguf.quants import IQ3_XXS

    IQ3_XXS.init_grid()
    return IQ3_XXS.grid.reshape(256, 4).astype(np.int8)


def iq3s_grid() -> np.ndarray:
    """IQ3_S's grid (ggml's ``iq3s_grid``, from gguf-py): (512, 4) int8, entry i = the 4 values of index i, each in
    {1, 3, .., 15}."""
    from gguf.quants import IQ3_S

    IQ3_S.init_grid()
    return IQ3_S.grid.reshape(512, 4).astype(np.int8)


def iq2_grid(qtype: str) -> np.ndarray:
    """The grid of IQ2_XXS, IQ2_XS or IQ2_S (ggml's ``iq2xxs_grid``, ``iq2xs_grid``, ``iq2s_grid``, from gguf-py): (256,
    512 or 1024, 8) int8, entry i = the 8 values of index i, each in {8, 25, 43}."""
    from gguf import quants

    q = {"IQ2_XXS": quants.IQ2_XXS, "IQ2_XS": quants.IQ2_XS, "IQ2_S": quants.IQ2_S}[qtype]
    q.init_grid()
    return q.grid.reshape(-1, 8).astype(np.int8)


def iq1_grid() -> np.ndarray:
    """The grid of IQ1_S and IQ1_M (ggml's ``iq1s_grid``, from gguf-py): (2048, 8) int8, entry i = the 8 values of index
    i, each in {-1, 0, 1}."""
    from gguf.quants import IQ1_S

    IQ1_S.init_grid()
    return IQ1_S.grid.reshape(2048, 8).astype(np.int8)


# IQ4_NL / IQ4_XS's 16 values (ggml's kvalues_iq4nl)
IQ4_VALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.int8)
# ggml's kvalues_mxfp4: twice the E2M1 values of the 4-bit codes (NVFP4's, MXFP4's)
MXFP4_VALUES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.int8)


def _ue4m3_half() -> np.ndarray:
    """(256,) float32: ggml's ggml_ue4m3_to_fp32 of each byte, half the UE4M3 value (bits 6-3 the exponent, bias 7;
    2-0 the mantissa; subnormals at exponent 0; 0x7F, its NaN, as 0; bit 7 ignored)."""
    x = np.arange(256)
    e, m = (x >> 3) & 0xF, (x & 7).astype(np.float64)
    v = np.where(e == 0, np.ldexp(m, -9), np.ldexp(1 + m / 8, e - 7)) * 0.5
    return np.where((x == 0) | (x == 0x7F), 0.0, v).astype(np.float32)


UE4M3_HALF = _ue4m3_half()


def unpermute_rows(n_heads: int, rows: int) -> np.ndarray:
    """Row order undoing llama.cpp's rotary permutation: HF row (h, j, i) =
    GGUF row (h, i, j) with j the rotate-half, i the pair index."""
    hd = rows // n_heads
    return np.arange(rows).reshape(n_heads, hd // 2, 2).transpose(0, 2, 1).reshape(-1)


# GGUF metadata value types: scalar struct formats / numpy dtypes (8: string, 9: array)
_KV_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_KV_STRING, _KV_ARRAY = 8, 9
# ggml tensor types: name, (weights per block, bytes per block)
_GGML_TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
               7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
               10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
               14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
               19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
               23: ("IQ4_XS", 256, 136), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 39: ("MXFP4", 32, 17),
               40: ("NVFP4", 64, 36), 42: ("Q2_0", 64, 18)}
_BLOCKS = {name: (per, nb) for name, per, nb in _GGML_TYPES.values()}
# the names of ggml's other tensor types (unsupported: their tensors raise, ``tensor``; their files' errors name them)
_GGML_NAMES = {9: "Q8_1", 15: "Q8_K", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
               34: "TQ1_0", 35: "TQ2_0", 41: "Q1_0"}
# llama.cpp's fused tensors (rows concatenated) -> the separate tensors they hold, in order (``GGUFFile`` splits them)
_FUSED = {"attn_qkv_gate": ("attn_qkv", "attn_gate"), "ssm_beta_alpha": ("ssm_beta", "ssm_alpha")}


# gguf-split's file names (llama_split_path): the model's name, the file's number, the number of files
SPLIT_NAME = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


class NotFirstFileError(ValueError):
    """A split model opened by another of its files than the first."""


def split_paths(path: str, count: int) -> list[str]:
    """The files of a model of ``count`` files (``split.count``) from its first one's path, in order (gguf-split's
    ``<prefix>-%05d-of-%05d.gguf``)."""
    if count <= 1:
        return [path]
    m = SPLIT_NAME.match(os.path.basename(path))
    if m is None or int(m.group(2)) != 1 or int(m.group(3)) != count:
        raise ValueError(f"{path}: the first of {count} files is named <prefix>-00001-of-{count:05d}.gguf")
    folder = os.path.dirname(path)
    return [os.path.join(folder, f"{m.group(1)}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]


@dataclass
class _Header:
    """A GGUF file's header as read from its mapping: the metadata, the string arrays (key -> offset of the first
    string, count) and the tensors (name, dims, ggml type, offset from the file's start)."""

    data: np.ndarray
    meta: dict[str, object]
    string_arrays: dict[str, tuple[int, int]]
    tensors: list[tuple[str, tuple[int, ...], int, int]]


def _read_header(path: str) -> _Header:
    data = np.memmap(path, dtype=np.uint8, mode="r")
    buf = memoryview(data)
    assert bytes(buf[:4]) == b"GGUF", f"{path}: not a GGUF file"
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    assert version in (2, 3), f"{path}: GGUF version {version}"
    pos = 24
    meta: dict[str, object] = {}
    arrays: dict[str, tuple[int, int]] = {}

    def string(pos: int) -> tuple[str, int]:
        n = int.from_bytes(buf[pos:pos + 8], "little")
        return bytes(buf[pos + 8:pos + 8 + n]).decode("utf-8", errors="replace"), pos + 8 + n

    for _ in range(n_kv):
        key, pos = string(pos)
        (vt,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        if vt == _KV_STRING:
            meta[key], pos = string(pos)
        elif vt == _KV_ARRAY:
            et, count = struct.unpack_from("<IQ", buf, pos)
            pos += 12
            if et == _KV_STRING:
                arrays[key] = (pos, count)
                for _ in range(count):
                    pos += 8 + int.from_bytes(buf[pos:pos + 8], "little")
            else:
                dt = np.dtype(_KV_SCALAR[et])
                meta[key] = np.frombuffer(buf, dt, count, pos)
                pos += count * dt.itemsize
        else:
            fmt = _KV_SCALAR[vt]
            (meta[key],) = struct.unpack_from(fmt, buf, pos)
            pos += struct.calcsize(fmt)
    infos = []
    for _ in range(n_tensors):
        name, pos = string(pos)
        (nd,) = struct.unpack_from("<I", buf, pos)
        dims = struct.unpack_from(f"<{nd}Q", buf, pos + 4)
        ttype, off = struct.unpack_from("<IQ", buf, pos + 4 + 8 * nd)
        pos += 16 + 8 * nd
        while len(dims) > 1 and dims[-1] == 1:  # (ggml_n_dims: llama.cpp's writer pads every tensor to 4 dimensions)
            dims = dims[:-1]
        infos.append((name, dims, ttype, off))
    align = int(meta.get("general.alignment", 32))
    base = -(-pos // align) * align
    return _Header(data, meta, arrays, [(name, dims, ttype, base + off) for name, dims, ttype, off in infos])


class GGUFFile:
    """A GGUF file parsed directly from its memory map (``gguf.GGUFReader`` builds a numpy
    array per metadata part: 11 s for a 262K-token vocabulary with 515K merges; this takes 0.3 s).

    ``meta``: the scalar and string values, numeric arrays as numpy arrays; string arrays
    (vocabulary, merges) are decoded on demand (``strings``). ``tensor(name)``: a QTensor over
    the mapped data (nothing is read until it is used), in GGUF naming. A split model (module docstring) opens from its
    first file: ``shards`` its files and their mappings, ``tensor_info``'s offsets in the file of each tensor."""

    unpermuted = False  # (a Llama's Q / K rows are as llama.cpp's converter permutes them: ``hf_model.HfModel``)
    paro_bits = 0  # (a PARO checkpoint's weight bits: ``hf_model.HfModel``)

    def __init__(self, path: str):
        self.path = path
        h = _read_header(path)
        self.data = h.data
        self.meta = h.meta
        self._string_arrays = h.string_arrays  # key -> (offset of the first string, count)
        self.arch = str(self.meta.get("general.architecture", ""))
        count = int(self.meta.get("split.count", 1))
        if count > 1 and int(self.meta.get("split.no", 0)) != 0:
            raise NotFirstFileError(f"{path}: file {int(self.meta['split.no']) + 1} of a split model (open its first "
                                    "file)")
        self.shards: list[tuple[str, np.ndarray]] = [(path, self.data)]
        self._shard: dict[str, int] = {}  # (a tensor of another file than the first: that file's index in ``shards``)
        tensors = [(t, 0) for t in h.tensors]
        for i, p in enumerate(split_paths(path, count)[1:], 1):
            if not os.path.exists(p):
                raise FileNotFoundError(f"{p} is missing: the model is split into {count} files, which must be in one "
                                        "directory")
            s = _read_header(p)
            if int(s.meta.get("split.no", -1)) != i or int(s.meta.get("split.count", 0)) != count:
                raise ValueError(f"{p}: not file {i + 1} of {count} of {path}'s model")
            self.shards.append((p, s.data))
            tensors += [(t, i) for t in s.tensors]
        if count > 1 and len(tensors) != int(self.meta.get("split.tensors.count", len(tensors))):
            raise ValueError(f"{path}: {len(tensors)} tensors in its {count} files, split.tensors.count says "
                             f"{int(self.meta['split.tensors.count'])}")
        # name -> (dims, type, offset, bytes; None: a type gguf_model does not read, "type<N>")
        self.tensor_info: dict[str, tuple[tuple[int, ...], str, int, int | None]] = {}
        for (name, dims, ttype, off), shard in tensors:
            tname, per, nb = _GGML_TYPES.get(ttype, (_GGML_NAMES.get(ttype, f"type{ttype}"), 1, None))
            n = math.prod(dims)
            nbytes = None if nb is None else n // per * nb
            fused = next((f for f in _FUSED if name.endswith(f".{f}.weight")), None)
            if fused is None or nbytes is None:
                self._place(name, (dims, tname, off, nbytes), shard)
                continue
            # (a qwen35 GDN layer's projections as llama.cpp's converter writes them: [attn_qkv | attn_gate] and
            # [ssm_beta | ssm_alpha], their rows concatenated; here the separate tensors of other files, views of
            # the rows)
            rows, row = dims[1], nbytes // dims[1]
            first = rows - int(self.arch_meta("ssm.inner_size")) if fused == "attn_qkv_gate" else rows // 2
            blk = name[:-len(f".{fused}.weight")]
            for part, r0, r1 in zip(_FUSED[fused], (0, first), (first, rows), strict=True):
                self._place(f"{blk}.{part}.weight", ((dims[0], r1 - r0), tname, off + r0 * row, (r1 - r0) * row), shard)

    def _place(self, name: str, info: tuple[tuple[int, ...], str, int, int | None], shard: int) -> None:
        self.tensor_info[name] = info
        if shard:
            self._shard[name] = shard

    def _data(self, name: str) -> np.ndarray:
        """The mapping of the file a tensor is in."""
        return self.shards[self._shard.get(name, 0)][1]

    def strings(self, key: str, first: int = 0) -> list[str]:
        """A string array of the metadata (e.g. ``tokenizer.ggml.tokens``), from index ``first`` on (the ones before
        are skipped, not decoded)."""
        pos, count = self._string_arrays[key]
        buf = memoryview(self.data)
        out = []
        for i in range(count):
            n = int.from_bytes(buf[pos:pos + 8], "little")
            if i >= first:
                out.append(bytes(buf[pos + 8:pos + 8 + n]).decode("utf-8", errors="replace"))
            pos += 8 + n
        return out

    def string_count(self, key: str) -> int:
        """The length of a string array of the metadata."""
        return self._string_arrays[key][1]

    def has_strings(self, key: str) -> bool:
        """The metadata has the string array ``key``."""
        return key in self._string_arrays

    def strings_json(self, key: str, ids: np.ndarray | None = None) -> bytes:
        """The JSON text of a string array of the metadata (C++, no Python string per element): the array, or with
        ``ids`` the object {string: id} of those elements."""
        from . import _native

        pos, count = self._string_arrays[key]
        return _native.gguf_strings_json(self.data, pos, count, None if ids is None else np.asarray(ids, np.int64))

    def arch_meta(self, key: str, default: object = None) -> object:
        """Metadata value ``<architecture>.<key>``."""
        return self.meta.get(f"{self.arch}.{key}", default)

    def __contains__(self, name: str) -> bool:
        return name in self.tensor_info

    def tensor(self, name: str) -> QTensor:
        """The tensor as (rows, cols) with the ggml blocks along the columns (a vector: one row)."""
        dims, qtype, off, nbytes = self.tensor_info[name]
        if nbytes is None:
            raise NotImplementedError(f"{name}: GGUF tensor type {qtype} is not supported")
        cols = dims[0]
        rows = math.prod(dims[1:]) if len(dims) > 1 else 1
        raw = self._data(name)[off:off + nbytes]
        if qtype in ("F32", "F16", "BF16"):
            raw = raw.view({"F32": np.float32, "F16": np.float16, "BF16": np.uint16}[qtype]).reshape(rows, cols)
        else:
            raw = raw.reshape(rows, -1)
        return QTensor(name=name, qtype=qtype, rows=rows, cols=cols, raw=raw)

    def rows(self, name: str, idx: list[int] | np.ndarray, cols: int = 0, *, prefetch: bool = True) -> np.ndarray:
        """Rows ``idx`` of a tensor dequantized (len(idx), cols) fp32, of its first ``cols`` columns (default all; a
        multiple of the format's block): an embedding lookup in the mapped file. In C++ (``_native.dequant_rows``: a
        decode step's lookup in a few us) the types of ``_native.dequant_supported`` (the plain ones, Q4_0, Q4_1, Q5_0,
        Q5_1, Q8_0, Q2_0, Q3_K .. Q6_K, IQ4_NL, IQ4_XS, MXFP4, NVFP4), the others through ``QTensor.dequantize``. ``prefetch``:
        ask for the rows' pages at once first (``_prefetch``: a syscall per row, ~1 us each; False for a table read every
        round, whose pages stay mapped)."""
        t = self.tensor(name)
        cols, idx = cols or t.cols, np.asarray(idx)
        per, nb = _BLOCKS[t.qtype]
        width = cols // per * nb if per > 1 else cols
        if prefetch and len(idx) > 1:
            self._prefetch(name, t.raw.strides[0], idx, width * t.raw.itemsize)
        raw = np.ascontiguousarray(t.raw[idx, :width])
        if _native.dequant_supported(t.qtype):
            out = np.empty((len(idx), cols), np.float32)
            _native.dequant_rows(t.qtype, raw.view(np.uint8), out)
            return out
        return QTensor(name=name, qtype=t.qtype, rows=len(idx), cols=cols, raw=raw).dequantize()

    @property
    def files(self) -> list[tuple[str, np.ndarray]]:
        """The model's files and their mappings (``_native.pack_tiles``: the packer reads the tensors of these mappings
        through separate views)."""
        return list(self.shards)

    def _mapped(self, name: str) -> tuple[np.ndarray, int, int | None] | None:
        """A tensor's (file mapping, file offset, bytes); None: a tensor of memory (``hf_model``'s computed ones);
        bytes None: of a type the reader does not support."""
        _, _, off, nbytes = self.tensor_info[name]
        return self._data(name), off, nbytes

    def tensor_file(self, name: str) -> tuple[str, np.ndarray] | None:
        """The (path, whole mapping) of the file a tensor's bytes are in (None: a tensor of memory)."""
        return self.shards[self._shard.get(name, 0)]

    def location(self, name: str) -> tuple[int, int]:
        """A tensor's (index of its file in ``files``, byte offset in that file)."""
        return self._shard.get(name, 0), self.tensor_info[name][2]

    def computed(self, name: str) -> bool:
        """Whether a tensor is computed on read (``hf_model``'s transformed tensors: each ``tensor`` computes it again,
        ``release`` gives back the pages of the tensor it is computed from)."""
        return False

    def is_paro(self, name: str) -> bool:
        """Whether a tensor is a PARO linear (``hf_model``'s: ``tensor`` gives a ``paro.ParoTensor``), known without
        reading it."""
        return False

    def _sources(self, name: str) -> list[tuple[np.ndarray, int, int | None]]:
        """The (file mapping, file offset, bytes) ranges a tensor is read from (``hf_model``'s PARO linears: their codes,
        every expert's)."""
        return [m] if (m := self._mapped(name)) is not None else []


    def _prefetch(self, name: str, stride: int, idx: np.ndarray, nbytes: int) -> None:
        """Ask for the pages of rows ``idx`` of a tensor (their first ``nbytes``; rows ``stride`` bytes apart) at once. A
        table outside the NPU image (Gemma's per-layer rows, an untied ``token_embd``) is in the page cache only once
        read, and after a reboot or under memory pressure a lookup faulted its rows in one at a time: Gemma's per-layer
        rows of 1024 tokens 152 ms from disk, 10-17 ms with their reads issued together (0.7 ms when cached)."""
        if (m := self._mapped(name)) is not None:
            _hint(m[0], "willneed", m[1] + np.unique(idx).astype(np.int64) * stride, nbytes)

    def release(self, name: str | None = None) -> None:
        """Give the mappings' resident pages back (after a loader read what it needs: the metadata, the tensors it
        converts on the host): they leave this process, stay in the system's file cache while it has room, and come
        back on the next access. (A weight image's tensors come through these mappings only where Python converts them,
        ``decode.image``'s PARO linears: ``name``, that tensor's pages, once packed; the packers read the others through
        separate views, ``_native.pack_tiles``.)"""
        for data, off, nbytes in self._sources(name) if name else ((d, 0, d.size) for _, d in self.files):
            _hint(data, "dontneed", off, nbytes)

    def willneed(self, name: str, parts: list[int] | None = None, of: int = 1) -> None:
        """Ask for a tensor's pages at once, read ahead into the file cache (a table read by scattered rows every
        decode step: its first reads would fault each page in from disk, one at a time); ``parts``: only those of its
        ``of`` equal parts (some experts' rows of a tensor of all of them)."""
        match self._mapped(name):
            case (data, off, int(nbytes)):
                n = nbytes // of
                _hint(data, "willneed", off + n * np.arange(of) if parts is None else off + n * np.asarray(parts), n)

    def populate(self, name: str) -> None:
        """Map a tensor's pages into this process now (from the page cache, or the file), so that reads of scattered
        rows find them mapped: after ``release`` each first touch of a page is a fault of ~3 us (a screened LM head's
        rows of every choice, ``decode.screen``). Linux's MADV_POPULATE_READ; elsewhere, or where the kernel has none,
        nothing: the reads fault as they come."""
        if (m := self._mapped(name)) is not None:
            _hint(m[0], "populate", m[1], m[2])


def _hint(data: np.ndarray, hint: str, offsets: np.ndarray | int, nbytes: int) -> None:
    """``_native.page_hint`` for a mapping's ranges of nbytes at the file offsets."""
    _native.page_hint(data, hint, np.atleast_1d(np.asarray(offsets, np.int64)), nbytes)


def tensor_f32(gguf: GGUFFile, name: str) -> np.ndarray:
    """A tensor of the file as a flat fp32 copy (an F32 / F16 / BF16 vector or matrix: the 16-bit types' values, not their
    bits)."""
    t = gguf.tensor(name)
    return np.asarray(t.raw if t.qtype == "F32" else t.dequantize(), np.float32).reshape(-1).copy()


def bpe_tokenizer_json(gguf: GGUFFile, pattern: str | None, *, ignore_merges: bool = False,
                       special: bool = True) -> bytes:
    """A Hugging Face tokenizer.json of a GGUF byte-level BPE vocabulary (``tokenizer.ggml.model == "gpt2"``), for
    ``gigatoken.Tokenizer.from_json``: the normal tokens (type 1) and the merges; the control and user-defined
    tokens (types 3, 4) as added tokens, recognized in a text (llama.cpp's ``parse_special``; ``special`` False: the
    control ones left out, their text encoding as text, the user-defined ones kept: text a model writes, Qwen3.5's
    ``<tool_call>``); ``pattern`` the split regex in its tokenizer.json form (one of the schemes
    gigatoken implements; None: no split, each text one piece, the caller's pieces); the text NFC-normalized first where
    the file says so (``tokenizer.ggml.normalizer.nfc``: llama.cpp's converter writes it for an NFC tokenizer.json, and
    llama.cpp then normalizes); ``ignore_merges``: a pre-token
    that is a token is not merged (Llama 3's tokenizer.json, llama.cpp's llama3 vocabulary)."""
    assert gguf.meta.get("tokenizer.ggml.model") == "gpt2", gguf.meta.get("tokenizer.ggml.model")
    types = np.asarray(gguf.meta["tokenizer.ggml.token_type"])
    key = "tokenizer.ggml.tokens"
    added = json.loads(gguf.strings_json(key, np.flatnonzero((types == 3) | (types == 4))))  # {content: id}
    if not special:
        added = {t: i for t, i in added.items() if types[i] == 4}
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    spec = {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": bool(types[i] == 3)} for t, i in added.items()],
        "normalizer": {"type": "NFC"} if gguf.meta.get("tokenizer.ggml.normalizer.nfc") else None,
        "pre_tokenizer": byte_level if pattern is None else {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False}, byte_level]},
        "post_processor": None,
        "decoder": byte_level,
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                  "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": ignore_merges,
                  "vocab": "\0vocab", "merges": "\0merges"},
    }
    text = json.dumps(spec).encode()
    return (text.replace(b'"\\u0000vocab"', gguf.strings_json(key, np.flatnonzero(types == 1)))
            .replace(b'"\\u0000merges"', gguf.strings_json("tokenizer.ggml.merges")))
