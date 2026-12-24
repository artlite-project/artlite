"""NVFP4 tiles (R = 8 or 16 rows in row groups of 8; 144 B per row and super-block, the GGUF blocks' size: 4 blocks of
64 k, each 4 UE4M3 scale bytes and 32 code bytes): IQ4_NL's tile geometry (``formats.iq4``), per super-block a unit of
144 R bytes (R 16: 2304 B, 4 per 1024-column tile, nothing else in the tile) holding

- the codes [32-k group i 8][8-k step s 4][row group g][row 8][4 B], as IQ4_NL's (a word = the 8 codes of k 32 i + 8 s ..
  of a row, byte b = codes 2 b (low nibble) and 2 b + 1 (high)), recoded losslessly: the signed nibble s of a value v (16
  int8 values, ``gguf_model.MXFP4_VALUES``: twice E2M1's) is its rank among 0, 1, 2, 3, 4, 6, 8, 12 with v's sign, -8 for
  v = -12 (-7 unused, one zero), so that v = 2 s - clip(s, 4) + 2 max(s, 6) - 12, clip(s, 4) = max(min(s, 4), -4);
- the scale codes [16-k group j 16][row] u8: the UE4M3 scale's value d (ggml's ``ggml_ue4m3_to_fp32``: half the UE4M3
  value, 0x7F as 0, bit 7 ignored; ``gguf_model.UE4M3_HALF``) recoded losslessly: 0 for d = 0, else b = (E + 11) 8 + f
  for d = 2^E (1 + f / 8) (E in -10 .. 7: every UE4M3 value, subnormals included, has 4 significant bits), so that the
  bf16 of the bits b << 4 times 2^116 is d (one multiply in the kernels, zero included).

w = d v, d per 16-k group.

Three int8 min / max and three multiplies a panel of 8 rows x 8 k, where the gathers of a table of the byte values' value
pairs (IQ4_NL's kernels) take 8 (decode, II 19 per two panels against 6) or 16 of 32 bits per two panels (prefill, 21
against 12); the odd form 4 s - clip(s, 4) - 2 clip(s, 6) takes four min / max (II 8 and 18). No min / max form of two exists.

Decode (``mmv/NVFP4``): the weight panels (``_nv_w``), then the MMUL against the x panels, per 16-k group the rows' sums c
(two k-steps: twice IQ4_NL's chains), and y += sum_j c_j d_j (bf16 d: the products exact; ``_nv_sc``), the scales converted
per super-block (``_nv_ss``).

Prefill (``gemm/NVFP4``, GemmQd on super-block units): per unit the scales of the pass's rows as bf16 [k-tile 4][tile][16-k
group 4][row 16] (``_sb``), per k-tile a loop over its panels: v as bf16, w = d v rounded once into bfp16 (``_dq``)."""

from typing import ClassVar

from ..operators import templating
from .common import DqKernels, Slot, TileFormat, dq_kernel, i32

_SCALE_MUL_CXX = "0x1p116f"  # (a scale code's bf16 bits b << 4 times this: its value)


_MMV = templating.source("artlite/formats/nvfp4.mmv.cc.jinja")  # (the decode GEMV: ``decode.gemv``)
_GEMM = templating.source("artlite/formats/nvfp4.gemm.cc.jinja")


class Nvfp4Slot(Slot):
    formats = (TileFormat("NVFP4", 23, 144, 16, 8, 144, 0, planes=4, unit_align=64, dq_row_cycles=7.0, mmv="nvfp4"),)
    sources: ClassVar[dict[str, str]] = {"mmv/NVFP4": _MMV, "gemm/NVFP4": _GEMM}

    def unit_bytes(self, fmt: str, rows: int, nsb: int) -> int:
        return self.format(fmt).unit_bytes(rows)

    # GemmQd (prefill): super-block units of whole 16-row tiles

    def planar(self, fmt: str, rows: int, kc: int) -> bool:
        return True

    def pass_tiles(self, fmt: str, rows: int, tiles: int) -> bool:
        return tiles <= 8

    def qd_scratch(self, op: object) -> dict[str, tuple[int, int]]:
        return {"ws": (1, 32 * op.n), "hb": (1, 64)}  # (ws: the unit's scales d, 16 per row, bf16)

    def qd_kernels(self, op: object, kernel: object, *, B_l1_ty: object, ws_ty: object, hb_ty: object,
                   D_ty: object) -> DqKernels:
        assert op.R == 16 and op.unit_pitch % 64 == 0, (op.R, op.unit_pitch)
        return DqKernels(hdr=None, sb=kernel("sb", [B_l1_ty, ws_ty, hb_ty, i32]),
                         dq=dq_kernel(op, kernel, B_l1_ty, ws_ty, D_ty, []), units=True)

    def qd_template_vars(self, op: object) -> dict[str, object]:
        return {"UP": op.unit_pitch, "SCALE_MUL": _SCALE_MUL_CXX}

    # the decode GEMV

    def mmv_supports(self, fmt: str, nsb: int) -> bool:
        return nsb == 4  # (two super-blocks per core)

    def mmv_parts(self, fmt: str, nsb: int) -> tuple[str, ...]:
        return (f"mmv/{fmt}",)

    def mmv_vars(self, fmt: str, tile_bytes: int, nsb: int) -> dict[str, object]:
        R = self.format(fmt).rows(tile_bytes, nsb)
        assert R == 16, R  # (2 row groups: the kernels' layout)
        return {"R4": R, "SCALE_MUL": _SCALE_MUL_CXX}


SLOT = Nvfp4Slot()
