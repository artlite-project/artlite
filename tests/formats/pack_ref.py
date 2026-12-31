"""The numpy tile packers, the reference of the C++ packer (``_native.pack_tiles``): per tile format the parts of a tile
from the GGUF fields (``QTensor.fields``) of R rows x nsb super-blocks (``PACK``), one tile (``pack_tile``), the fields
of some rows and a K chunk (``slice_fields``). The layouts: ``artlite.formats`` and its slots' docstrings. Each is a
lossless re-layout of the fields; only fp16 -> bf16 scales change (NVFP4's codes and UE4M3 scales, MXFP4's codes:
recoded), BFP16 rounds bf16 weights once."""

import functools
from collections.abc import Callable

import numpy as np
from ml_dtypes import bfloat16

from artlite.formats import (
    FORMATS,
    SB,
    awq,
    bf16,
    iq1,
    iq2,
    iq3,
    iq3s,
    iq4,
    mxfp4,
    nvfp4,
    q2k,
    q3k,
    q4,
    q4k,
    q5k,
    q6h,
    q6k,
    q8,
    q8h,
    q20,
    q50,
)
from artlite.operators import bfp16

# ----------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------


def word_order(nsb: int) -> np.ndarray:
    """k of each position of one packed row of nsb super-blocks (nibble granular)."""
    sb, s, i, j = np.meshgrid(np.arange(nsb), np.arange(4), np.arange(8), np.arange(8), indexing="ij")
    return (256 * sb + 32 * i + 8 * s + j).reshape(-1)


def nibbles(u: np.ndarray) -> np.ndarray:
    """(R, n) codes in [0, 15] -> (R, n / 2) bytes, low nibble first."""
    return (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)


def bf16_bytes(x: np.ndarray) -> np.ndarray:
    """float array (..., n) -> (..., 2n) uint8 of the bf16 values (round to nearest even)."""
    return np.ascontiguousarray(x, dtype=np.float32).astype(bfloat16).view(np.uint8).reshape(*x.shape[:-1], -1)


def sb_major(b: np.ndarray, R: int, n: int) -> np.ndarray:
    """(R, n * m) row bytes -> n slices of (R, m)."""
    return b.reshape(R, n, -1).transpose(1, 0, 2)


def words(nib: np.ndarray) -> np.ndarray:
    """(..., 8) nibbles -> (...) uint32 words, nibble j at bits 4 j."""
    return (nib.astype(np.uint32) << (4 * np.arange(8, dtype=np.uint32))).sum(-1, dtype=np.uint32)


def bf16_u16(x: np.ndarray) -> np.ndarray:
    """fp32 -> the bits of its bf16 (as uint32)."""
    return bf16_bytes(x[..., None]).view(np.uint16)[..., 0].astype(np.uint32)


def tile_parts(hw: np.ndarray, w: np.ndarray, R: int, nsb: int) -> list[np.ndarray]:
    """The parts of a K23 tile (``formats.k23``): the header words (R, nw) and the code words (R, nsb, words),
    word-major."""
    codes = np.ascontiguousarray(w.reshape(R, nsb, -1).transpose(1, 2, 0))  # [sb][word][row]
    return [np.ascontiguousarray(hw.T).view(np.uint8), codes.view(np.uint8)]


def pairs(nib: np.ndarray) -> np.ndarray:
    """(..., 2 n) nibbles -> (..., n) bytes, the first of a pair low."""
    return (nib[..., 0::2] | nib[..., 1::2] << 4).astype(np.uint8)


def q6h_fields(f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The Q6_KH plane's own fields of a Q6_K tensor's (``QTensor.fields``): d' = 16 d, sc, c = q >> 4;
    w ~ d' sc (c - 1.5)."""
    return {"d": 16 * f["d"], "sc": f["sc"], "q": f["q"] >> 4}


def q8h_fields(f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The Q8_0H plane's own fields of a Q8_0 tensor's (``QTensor.fields``), as Q4_0's: d' = 16 d, codes
    c = (q >> 4) + 8; w ~ d' (c - 7.5)."""
    return {"d": 16 * np.asarray(f["d"], np.float32), "q": (np.asarray(f["q"], np.int8) >> 4).astype(np.uint8) + 8}


# ----------------------------------------------------------------------
# The formats' packers: fmt, the fields of R rows x nsb super-blocks -> the parts of a tile
# ----------------------------------------------------------------------


def centered(d: np.ndarray, m: np.ndarray, z: int) -> np.ndarray:
    """The offset of w = d q + m with its codes around z: w = d (q - z) + (m + z d), in fp32."""
    return m.astype(np.float32) + z * d.astype(np.float32)


def _q4(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    if fmt == "Q4_1_64":
        d, m = f["d"].reshape(R, nsb, 4, 2), f["m"].reshape(R, nsb, 4, 2)
        assert np.array_equal(d[..., 0], d[..., 1]) and np.array_equal(m[..., 0], m[..., 1]), "Q4_1 not in pairs"
        hdr = np.concatenate([d[..., 0], centered(d, m, 8)[..., 0]], axis=2).reshape(R, 8 * nsb)
        return [bf16_bytes(hdr), sb_major(nibbles(f["q"][:, word_order(nsb)]), R, nsb)]
    parts = [bf16_bytes(f["d"])]
    if fmt == "Q4_1":
        parts.append(bf16_bytes(centered(f["d"], f["m"], 8)))
    parts.append(sb_major(nibbles(f["q"][:, word_order(nsb)]), R, nsb))
    return parts


def bf16_values(w: np.ndarray) -> np.ndarray:
    """A BF16 tensor's bf16 bit patterns (uint16) or an F16 / F32 tensor's values -> float32."""
    if w.dtype in (np.float16, np.float32):
        return w.astype(np.float32)
    return np.ascontiguousarray(w).view(bfloat16).astype(np.float32)


def _bf16(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    # 8 rows: MMUL panels [k8][row][exp, 8 int8] of the rows' values
    e, m = bfp16.blocks(bf16_values(f["w"]).reshape(R, 32 * nsb, 8))  # (R, k8), (R, k8, 8)
    blk = np.concatenate([e[..., None], m.view(np.uint8)], axis=-1)  # (R, k8, 9)
    return [np.ascontiguousarray(blk.transpose(1, 0, 2))]


def _q4k(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    g = 8 * nsb  # groups of the chunk (g = 8 sb + i)

    def six(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = v.reshape(R, g)
        c = v >> 4
        return nibbles(v & 15), nibbles(c[:, :g // 2] + 4 * c[:, g // 2:])

    (sl, sh), (ml, mh) = six(f["sc"]), six(f["mn"])
    # a row's record (4 nsb words: every vector load naturally aligned, the nibbles first, then the smaller parts)
    # and its code words ([sb][s][i]), each word-major: [word][row]
    per_row = np.concatenate([sl, ml, sh, mh, bf16_bytes(f["d"]), bf16_bytes(-f["dmin"])], axis=1)
    codes = nibbles(f["q"][:, word_order(nsb)]).reshape(R, nsb, 4, 8, 4)  # [row][sb][s][i][4 B]
    return [per_row.reshape(R, 4 * nsb, 4).transpose(1, 0, 2), codes.transpose(1, 3, 2, 0, 4)]


def q5k_codes(q: np.ndarray, R: int, nsb: int) -> np.ndarray:
    """Code planes [sb][plane 5][row][32 B] of 5-bit codes q (R, 256 nsb): the low nibbles of step s (plane s), then qh
    (nibble of lane l: bit s = the high bit of step s)."""
    p = q[:, word_order(nsb)].reshape(R, nsb, 4, 64)  # [row][sb][s][lane]
    ql = nibbles((p & 15).reshape(R, -1)).reshape(R, nsb, 4, 32)
    hb = (p >> 4).astype(np.uint8)
    qh = nibbles((hb[:, :, 0] | hb[:, :, 1] << 1 | hb[:, :, 2] << 2 | hb[:, :, 3] << 3).reshape(R, -1))
    return np.concatenate([ql, qh.reshape(R, nsb, 1, 32)], axis=2).transpose(1, 2, 0, 3)


def _q5k(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    codes = q5k_codes(f["q"], R, nsb)
    sc, mn = f["sc"].reshape(R, nsb, 8), f["mn"].reshape(R, nsb, 8)

    def lo(v: np.ndarray) -> np.ndarray:  # the low nibbles: [row][pair][sb][4 B]
        return nibbles((v & 15).reshape(R, -1)).reshape(R, nsb // 2, 2, 4)

    cr = nibbles(((sc >> 4) | (mn >> 4) << 2).reshape(R, -1)).reshape(R, nsb // 2, 2, 4)
    dd = bf16_bytes(f["d"]).reshape(R, nsb // 2, 2, 2).reshape(R, nsb // 2, 1, 4)
    dm = bf16_bytes(-f["dmin"]).reshape(R, nsb // 2, 1, 4)
    rec = np.concatenate([lo(sc), lo(mn), cr, dd, dm], axis=2).reshape(R, nsb // 2, 32)  # words 0..7
    return [rec.transpose(1, 0, 2), codes]


def _q6k(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    hs = 2 * nsb  # half super-blocks
    p = f["q"][:, word_order(nsb)].reshape(R, nsb, 4, 64)  # [row][sb][s][lane]
    ql = nibbles((p & 15).reshape(R, -1)).reshape(R, hs, 2, 32)  # [row][hs][step 2h, 2h + 1][lanes]
    c = p >> 4
    qh = nibbles((c[:, :, 0::2] + 4 * c[:, :, 1::2]).reshape(R, -1)).reshape(R, hs, 1, 32)  # [row][hs][lanes]
    sc = f["sc"].reshape(R, nsb, 8, 2).transpose(0, 1, 3, 2)  # [row][sb][h][i] = sc[2 i + h]
    d = np.zeros(-(-2 * nsb * R // 32) * 32, np.uint8)
    d[:2 * nsb * R] = bf16_bytes(f["d"]).reshape(-1)
    planes = np.ascontiguousarray(sc).view(np.uint8).reshape(R, nsb // 2, 32).transpose(1, 0, 2)  # [pair][row][32]
    halves = np.concatenate([ql, qh], axis=2).transpose(1, 2, 0, 3)  # [hs][ql 2h, ql 2h + 1, qh][row][32 B]
    return [d, planes, halves]


def _q2k(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    hw = np.zeros((R, q2k.header_words(nsb)), np.uint32)
    h = np.stack([f["sc"], f["mn"]], axis=2).reshape(R, nsb, 2, 2, 8)  # [sb][sc | mn][h][s]
    hw[:, :4 * nsb] = words(h).reshape(R, 4 * nsb)
    hw[:, 4 * nsb:5 * nsb] = bf16_u16(f["d"]) | (bf16_u16(f["dmin"]) << 16)
    c = f["q"].reshape(R, nsb, 16, 2, 8)  # [j][a][b]
    return tile_parts(hw, words(c[..., 0, :] + 4 * c[..., 1, :]), R, nsb)


def _q20(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    d = bf16_u16(f["d"].reshape(R, nsb, 2, 2))  # [sb][word][low | high]
    hw = (d[..., 0] | (d[..., 1] << 16)).reshape(R, q20.header_words(nsb))
    c = f["q"].reshape(R, nsb, 16, 2, 8)  # [j][a][b]
    return tile_parts(hw, words(c[..., 0, :] + 4 * c[..., 1, :]), R, nsb)


def _q3k(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    hw = np.zeros((R, q3k.header_words(nsb)), np.uint32)
    u = (f["sc"].astype(np.int16) + 32).astype(np.uint8).reshape(R, nsb, 16)
    hw[:, :2 * nsb] = words((u & 15).reshape(R, nsb, 2, 8)).reshape(R, 2 * nsb)
    cr = u >> 4
    hw[:, 2 * nsb:3 * nsb] = words(cr[..., :8] + 4 * cr[..., 8:])
    d = bf16_u16(f["d"])  # (R, nsb)
    hw[:, 3 * nsb:3 * nsb + nsb // 2] = d[:, 0::2] | (d[:, 1::2] << 16)
    c = f["q"].reshape(R, nsb, 8, 4, 8)  # [p][t][b]
    q3 = c[..., 3, :]
    nib = np.stack([c[..., t, :] + 8 * ((q3 >> t) & 1) for t in range(3)], axis=3)  # (R, nsb, p, t, b)
    return tile_parts(hw, words(nib), R, nsb)


def _q8(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    assert R % 8 == 0, R
    q = np.asarray(f["q"], np.int8).reshape(R // 8, 8, nsb, 8, 4, 8)  # [g][r][sb][i][s][8]
    codes = q.transpose(2, 0, 3, 4, 1, 5).view(np.uint8).reshape(nsb, R // 8, 2048)  # [sb][g][i][s][r][8]
    d = bf16_bytes(f["d"]).reshape(R // 8, 8, nsb, 16).transpose(2, 0, 1, 3).reshape(nsb, R // 8, 128)  # [sb][g][r][i]
    return [np.concatenate([codes, d], 2).reshape(nsb, -1)]


def iq1_entries(a: np.ndarray, nsb: int) -> np.ndarray:
    """(32, nsb, 8 i, 4 l) per-row values of the 8-k blocks -> (nsb, 1024) in panel order."""
    return a.reshape(4, 8, nsb, 8, 4).transpose(2, 3, 4, 0, 1).reshape(nsb, 1024)


def iq1_planes(bits: np.ndarray) -> np.ndarray:
    """(nsb, B, 1024) bits in panel order -> (nsb, 2 q, B, 16 m) uint32 words (HB)."""
    nsb, B = bits.shape[:2]
    w = (bits.reshape(nsb, B, 2, 16, 32).astype(np.uint32) << np.arange(32, dtype=np.uint32)).sum(-1, dtype=np.uint32)
    return np.ascontiguousarray(w.transpose(0, 2, 1, 3))


def _iq1(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    ROWS, MK, SC, D = iq1.ROWS, iq1.MK, iq1.SC, iq1.D
    LO, HB = 0, 1024  # (IQ1_M's first parts: ``formats.iq1``'s module docstring)
    assert R <= ROWS, R
    m = fmt == "IQ1_M"
    idx = np.zeros((ROWS, nsb, 8, 4), np.uint16)
    idx[:R] = f["idx"].reshape(R, nsb, 8, 4)
    e = iq1_entries(idx, nsb)
    units = np.zeros((nsb, iq1.UNITS[fmt]), np.uint8)
    if m:
        units[:, LO:LO + 1024] = e & 0xFF
        dn = np.zeros((ROWS, nsb, 8, 4), np.uint16)
        dn[:R] = f["dneg"].reshape(R, nsb, 8, 4)
        bits = [(e >> b) & 1 for b in (8, 9, 10)] + [iq1_entries(dn, nsb)]
        units[:, HB:HB + 128 * iq1.PLANES] = iq1_planes(np.stack(bits, 1)).view(np.uint8).reshape(nsb, -1)
        sc = np.zeros((ROWS, nsb, 8, 2), np.uint8)  # ([g][r][i] bytes: s0 | s1 << 4)
        sc[:R] = f["sc"].reshape(R, nsb, 8, 2)
        b = sc[..., 0] | sc[..., 1] << 4  # (row, sb, i)
        units[:, SC[fmt]:SC[fmt] + 256] = b.transpose(1, 0, 2).reshape(nsb, 256)
    else:  # (MK [e // 16][A 16 | B 16]; SC [g][r][i'] bytes: the nibbles s | dneg << 3 of groups 2 i', 2 i' + 1)
        live = iq1_entries(np.broadcast_to((np.arange(ROWS) < R)[:, None, None, None], (ROWS, nsb, 8, 4)), nsb)
        k = np.where(live, iq1.grid_masks()[e], 0).reshape(nsb, 64, 1, 16)  # (rows past R: zero masks)
        units[:, MK:MK + 2048] = np.concatenate([k & 0xFF, k >> 8], 2).astype(np.uint8).reshape(nsb, 2048)
        n = np.zeros((ROWS, nsb, 4, 2), np.uint8)
        n[:R] = (f["sc"] | f["dneg"] << 3).reshape(R, nsb, 4, 2)
        units[:, SC[fmt]:SC[fmt] + 128] = (n[..., 0] | n[..., 1] << 4).transpose(1, 0, 2).reshape(nsb, 128)
    d = np.zeros((ROWS, nsb), np.float32)
    d[:R] = f["d"]
    units[:, D[fmt]:D[fmt] + 64] = bf16_bytes(np.ascontiguousarray(d.T)[..., None]).reshape(nsb, 64)
    return [units.reshape(-1)]


def prefix_xor7(f: np.ndarray) -> np.ndarray:
    """7-bit sign fields -> their prefix XOR c (uint8, bit j = f_0 ^ .. ^ f_j)."""
    c = f.astype(np.uint8)
    for k in (1, 2, 4):
        c ^= c << k
    return c & 0x7F


def iq2_panel_order(a: np.ndarray, nsb: int) -> np.ndarray:
    """(24, nsb, 8 i, 4 l) per-row values of the 8-k blocks -> (nsb, 96 panels x 8 rows) in panel order."""
    return a.reshape(3, 8, nsb, 8, 4).transpose(2, 3, 4, 0, 1).reshape(nsb, 768)


def _iq2(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    ROWS = iq2.ROWS
    LO, SG, SC, HB, D = 0, 768, 1792, 2048, 2240  # the unit's parts (``formats.iq2``'s module docstring)
    assert R <= ROWS, R
    idx = np.zeros((ROWS, nsb, 8, 4), np.uint16)
    idx[:R] = f["idx"].reshape(R, nsb, 8, 4)
    units = np.zeros((nsb, iq2.UNIT), np.uint8)
    units[:, LO:LO + 768] = iq2_panel_order(idx & 0xFF, nsb)
    sg = np.zeros((32, nsb, 8, 4), np.uint8)  # [row][sb][i][l]
    sg[:R] = f["signs"].reshape(R, nsb, 8, 4)
    if fmt != "IQ2_S":
        sg = prefix_xor7(sg)
    if fmt == "IQ2_XXS":
        ls = np.zeros((32, nsb, 8), np.uint8)
        ls[:R] = f["ls"].reshape(R, nsb, 8)
        sg |= ((ls[..., None] >> np.arange(4, dtype=np.uint8)) & 1) << 7
    units[:, SG:SG + 1024] = sg.transpose(1, 2, 0, 3).reshape(nsb, 1024)
    if fmt != "IQ2_XXS":
        sc = np.zeros((32, nsb, 8, 2), np.uint8)
        sc[:R] = f["sc"].reshape(R, nsb, 8, 2)
        units[:, SC:SC + 256] = (sc[..., 0] | sc[..., 1] << 4).transpose(1, 2, 0).reshape(nsb, 256)
        hb = np.stack([iq2_panel_order((idx >> (8 + b)) & 1, nsb) for b in range(2)], 1)  # (nsb, b, 768)
        w = (hb.reshape(nsb, 2, 2, 12, 32).astype(np.uint32) << np.arange(32, dtype=np.uint32)).sum(-1, dtype=np.uint32)
        units[:, HB:HB + 192] = np.ascontiguousarray(w.transpose(0, 2, 1, 3)).view(np.uint8).reshape(nsb, 192)
    d = np.zeros((ROWS, nsb), np.float32)
    d[:R] = f["d"]
    d = d.astype(bfloat16).astype(np.float32) / (2 if fmt == "IQ2_XXS" else 8)  # (exact)
    units[:, D:D + 48] = bf16_bytes(np.ascontiguousarray(d.T)[..., None]).reshape(nsb, 48)
    return [units.reshape(-1)]


def ss_words(signs: np.ndarray, ls: np.ndarray) -> np.ndarray:
    """(R, n groups x 4) 7-bit sign fields, (R, n) scales -> (R, n) uint32 words: byte l = the prefix XOR of field l |
    bit l of ls << 7."""
    s = signs.reshape(*ls.shape, 4).astype(np.uint32)
    for k in (1, 2, 4):
        s ^= s << k
    s &= 0x7F
    bits = (ls[..., None].astype(np.uint32) >> np.arange(4, dtype=np.uint32)) & 1
    return ((s | bits << 7) << (8 * np.arange(4, dtype=np.uint32))).sum(-1, dtype=np.uint32)


def _iq3(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    assert nsb % 2 == 0, nsb
    U, I, S, D = iq3.Iq3Slot.unit(R)
    d = bf16_u16(f["d"]).astype(np.uint16)  # (R, nsb)
    G = -(-R // 8)
    idx = np.zeros((8 * G, nsb, 8, 4, 2), np.uint8)  # [row][sb][i][l][2]
    idx[:R] = f["idx"].reshape(R, nsb, 8, 4, 2)
    ix = idx.reshape(G, 8, nsb, 8, 2, 2, 2).transpose(2, 3, 4, 5, 0, 1, 6).reshape(nsb, I)  # [sb][i][h][l'][g][r][2]
    ss = ss_words(f["signs"], f["ls"]).reshape(R, nsb, 8).transpose(1, 2, 0)  # [sb][i][row]
    units = np.zeros((nsb, U), np.uint8)
    for sb in range(nsb):
        parts = [ix[sb], np.ascontiguousarray(ss[sb]).view(np.uint8).reshape(-1),
                 np.ascontiguousarray(d[:, sb]).view(np.uint8)]
        if sb % 2:  # (odd: [d | ss | ix], ix at the unit's end)
            units[sb, :D], units[sb, U - I - S:U - I], units[sb, U - I:] = parts[2], parts[1], parts[0]
        else:
            units[sb, :I], units[sb, I:I + S], units[sb, I + S:I + S + D] = parts
    return [units.reshape(-1)]


def _iq3s(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    assert 16 < R <= 20, R
    r2 = R - 16
    idx = np.zeros((24, nsb, 8, 2, 2, 2), np.uint16)  # [row][sb][i][h][l'][j]
    idx[:R] = f["idx"].reshape(R, nsb, 8, 2, 2, 2)
    a = np.zeros((nsb, 8, 2, 2, 48), np.uint8)
    low = (idx & 0xFF).astype(np.uint8).reshape(3, 8, nsb, 8, 2, 2, 2).transpose(2, 3, 4, 5, 0, 1, 6)  # [..][g][r][j]
    a[..., :32] = low[:, :, :, :, :2].reshape(nsb, 8, 2, 2, 32)
    a[..., 32:32 + 2 * r2] = low[:, :, :, :, 2, :r2].reshape(nsb, 8, 2, 2, -1)
    hi = (idx >> 8).astype(np.uint16).reshape(3, 8, nsb, 8, 2, 2, 2).transpose(2, 3, 4, 5, 0, 1, 6)
    mask = (hi.reshape(nsb, 8, 2, 2, 3, 16) << np.arange(16, dtype=np.uint16)).sum(-1, dtype=np.uint16)
    a[..., 40:46] = mask.view(np.uint8).reshape(nsb, 8, 2, 2, 6)
    sg = np.zeros((24, nsb, 8, 4), np.uint8)  # [row][sb][i][l]
    sg[:R] = f["signs"].reshape(R, nsb, 8, 4)
    b = np.zeros((nsb, 32, 24), np.uint8)
    s = sg.transpose(1, 2, 3, 0).reshape(nsb, 32, 24)  # [sb][i l][row]
    b[..., :16 + r2] = s[..., :16 + r2]
    c = np.zeros((nsb, 32, 4), np.uint8)
    sc = f["sc"].reshape(R, nsb, 4, 2)
    c[:, :R] = (sc[..., 0] | sc[..., 1] << 4).transpose(1, 0, 2)
    d = np.zeros((2 * -(-R // 2), nsb), np.uint16)
    d[:R] = bf16_u16(f["d"]).astype(np.uint16)
    c[:, R:R + d.shape[0] // 2] = np.ascontiguousarray(d.T).view(np.uint8).reshape(nsb, -1, 4)
    b[..., 20:] = c
    return [np.concatenate([a.reshape(nsb, -1), b.reshape(nsb, -1)], 1).reshape(-1)]


def iq4_codes(q: np.ndarray, R: int, nsb: int) -> np.ndarray:
    """(R, 256 nsb) codes -> (nsb, 128 R) bytes [sb][i][s][g][r][4 B] (``formats.iq4``'s module docstring)."""
    G = R // 8
    b = pairs(q.reshape(R, nsb, 8, 4, 8))  # [row][sb][i][s][4 B]
    return np.ascontiguousarray(b.reshape(G, 8, nsb, 8, 4, 4).transpose(2, 3, 4, 0, 1, 5)).reshape(nsb, -1)


def _iq4(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    assert R % 8 == 0, R
    parts = [iq4_codes(f["q"], R, nsb)]
    if fmt == "IQ4_NL":
        d = bf16_u16(f["d"]).astype(np.uint16).reshape(R, nsb, 8).transpose(1, 2, 0)  # [sb][i][row]
        parts.append(np.ascontiguousarray(d).view(np.uint8).reshape(nsb, -1))
    else:
        ls = f["ls"].reshape(R, nsb, 8).transpose(1, 2, 0)  # [sb][i][row]
        hi = ls >> 4
        parts += [pairs((ls & 15).reshape(nsb, -1)), pairs((hi[:, :4] | hi[:, 4:] << 2).reshape(nsb, -1)),
                  np.ascontiguousarray(bf16_u16(f["d"]).astype(np.uint16).T).view(np.uint8)]
    units = np.concatenate(parts, axis=1)
    assert units.shape[1] == FORMATS[fmt].unit_bytes(R), (fmt, R, units.shape)
    return [units.reshape(-1)]


def nvfp4_scale_codes() -> np.ndarray:
    """(256,) uint8: the scale code of each UE4M3 byte (``formats.nvfp4``'s module docstring)."""
    from artlite.gguf_model import UE4M3_HALF

    d = UE4M3_HALF.astype(np.float64)
    m, e = np.frexp(np.where(d > 0, d, 1.0))  # (d = m 2^e, m in [0.5, 1): E = e - 1, 1 + f / 8 = 2 m)
    f = np.round((2 * m - 1) * 8)
    assert np.all((2 * m - 1) * 8 == f) and np.all((e - 1 >= -10) & (e - 1 <= 7))
    return np.where(d > 0, (e - 1 + 11) * 8 + f, 0).astype(np.uint8)


def nvfp4_ranks() -> np.ndarray:
    """(16,) uint8: the tile's nibble of each GGUF code (``formats.nvfp4``'s module docstring)."""
    from artlite.gguf_model import MXFP4_VALUES as v

    s = np.searchsorted([0, 1, 2, 3, 4, 6, 8, 12], np.abs(v)) * np.sign(v)
    return (np.where(v == -12, -8, s) & 15).astype(np.uint8)


def _nvfp4(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    assert R % 8 == 0, R
    sc = nvfp4_scale_codes()[f["sc"]].reshape(R, nsb, 16).transpose(1, 2, 0)  # [sb][j][row]
    units = np.concatenate([iq4_codes(nvfp4_ranks()[f["q"]], R, nsb), np.ascontiguousarray(sc).reshape(nsb, -1)], axis=1)
    assert units.shape[1] == FORMATS[fmt].unit_bytes(R), (fmt, R, units.shape)
    return [units.reshape(-1)]


def _mxfp4(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    assert R % 8 == 0, R
    e = f["e"].reshape(R, nsb, 8).transpose(1, 2, 0)  # [sb][i][row]
    units = np.concatenate([iq4_codes(nvfp4_ranks()[f["q"]], R, nsb), np.ascontiguousarray(e).reshape(nsb, -1)], axis=1)
    assert units.shape[1] == FORMATS[fmt].unit_bytes(R), (fmt, R, units.shape)
    return [units.reshape(-1)]


def _q50(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    def plane(v: np.ndarray) -> np.ndarray:  # [pair][row][8 of sb 2 p | 8 of sb 2 p + 1]
        return np.ascontiguousarray(bf16_u16(v).astype(np.uint16).reshape(R, nsb // 2, 16).transpose(1, 0, 2)).view(np.uint8)

    m = [plane(centered(f["d"], f["m"], 16))] if fmt == "Q5_1" else []
    return [plane(f["d"]), *m, q5k_codes(f["q"], R, nsb)]


def _q6h(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    """(f: the Q6_K tensor's fields)"""
    f = q6h_fields(f)
    hw = np.zeros((R, q2k.header_words(nsb)), np.uint32)
    sc = np.ascontiguousarray(f["sc"].reshape(R, nsb, 4, 4)).view(np.uint8)  # [sb][word][byte]
    hw[:, :4 * nsb] = (sc.astype(np.uint32) << (8 * np.arange(4, dtype=np.uint32))).sum(-1, dtype=np.uint32).reshape(R, 4 * nsb)
    hw[:, 4 * nsb:5 * nsb] = bf16_u16(f["d"])
    c = f["q"].reshape(R, nsb, 16, 2, 8)  # [j][a][b]
    return tile_parts(hw, words(c[..., 0, :] + 4 * c[..., 1, :]), R, nsb)


def _q8h(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    """(f: the Q8_0 tensor's fields)"""
    return _q4("Q4_0", q8h_fields(f), R, nsb)


def awq_header(s: np.ndarray, z: np.ndarray, center: int = 8) -> np.ndarray:
    """A row's header bytes (R, 16 nsb) of scales s (fp32 of fp16) and zeros z (R, 2 nsb groups): [s | B | V hi | V lo]
    bf16, V = s (center - z) (int4: 8, int5: 16)."""
    sb = np.asarray(s, np.float32).astype(bfloat16).astype(np.float32)
    v = sb * (center - z.astype(np.float32))  # (exact: 8 bits times 5)
    vh = v.astype(bfloat16).astype(np.float32)
    return np.concatenate([bf16_bytes(sb), bf16_bytes(-sb * z.astype(np.float32)), bf16_bytes(vh),
                           bf16_bytes(v - vh)], axis=1)


def _awq(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    per_row = awq_header(f["s"].reshape(R, 2 * nsb), f["z"].reshape(R, 2 * nsb))
    codes = nibbles(f["q"][:, word_order(nsb)]).reshape(R, nsb, 4, 8, 4)  # [row][sb][s][i][4 B]
    return [per_row.reshape(R, 4 * nsb, 4).transpose(1, 0, 2), codes.transpose(1, 3, 2, 0, 4)]


def _awq5(fmt: str, f: dict[str, np.ndarray], R: int, nsb: int) -> list[np.ndarray]:
    h = awq_header(f["s"].reshape(R, 2 * nsb), f["z"].reshape(R, 2 * nsb), 16).reshape(R, 4, nsb // 2, 2, 4)
    rec = h.transpose(2, 0, 1, 3, 4).reshape(nsb // 2, R, 32)  # ([pair][row][word: s 2 | B 2 | V hi 2 | V lo 2])
    return [rec, q5k_codes(f["q"], R, nsb)]


_BY_SLOT = ((q4.SLOT, _q4), (bf16.SLOT, _bf16), (q4k.SLOT, _q4k), (q5k.SLOT, _q5k), (q6k.SLOT, _q6k), (q2k.SLOT, _q2k),
            (q20.SLOT, _q20), (q3k.SLOT, _q3k), (q8.SLOT, _q8), (iq1.SLOT, _iq1), (iq2.SLOT, _iq2), (iq3.SLOT, _iq3),
            (iq3s.SLOT, _iq3s), (iq4.SLOT, _iq4), (nvfp4.SLOT, _nvfp4), (q6h.SLOT, _q6h), (q8h.SLOT, _q8h),
            (awq.SLOT, _awq), (awq.SLOT5, _awq5), (mxfp4.SLOT, _mxfp4), (q50.SLOT, _q50))

# per tile format: the fields of R rows x nsb super-blocks -> the parts of a tile, in order
PACK: dict[str, Callable[[dict[str, np.ndarray], int, int], list[np.ndarray]]] = {
    t.name: functools.partial(fn, t.name) for s, fn in _BY_SLOT for t in s.formats}
assert set(PACK) == set(FORMATS), set(FORMATS) ^ set(PACK)


def pack_tile(fmt: str, f: dict[str, np.ndarray], tile_bytes: int) -> np.ndarray:
    """One tile from the fields of R rows x one K chunk (QTensor.fields sliced; the chunk's super-blocks
    nsb = columns / 256)."""
    q = f["w" if fmt == "BFP16" else "q"]  # (the field whose shape gives the rows and columns)
    R, nsb = q.shape[0], q.shape[1] // SB
    out = np.zeros(tile_bytes, np.uint8)
    data = np.concatenate([x.reshape(-1) for x in PACK[fmt](f, R, nsb)])
    assert data.size == FORMATS[fmt].used_bytes(R, nsb) <= tile_bytes
    out[:data.size] = data
    return out


def digit_blocks(fmt: str, v: np.ndarray, first: int, blocks: int) -> np.ndarray:
    """(rows, blocks x a block's bytes) uint8: GGUF blocks of 32 weights that add up to the digits ``first`` .. of the values v
    (``artlite::PackBlock::digits``)."""
    nbytes, most = {"MXFP4": (17, 360), "Q4_0": (18, 224), "Q4_1": (20, 224), "Q5_0": (22, 480), "Q5_1": (24, 480),
                    "Q8_0": (34, 32 * 127)}[fmt]
    out, r = np.zeros((v.size, blocks, nbytes), np.uint8), v.astype(np.float64)
    for j in range(first + blocks):
        e = np.floor(np.log2(np.abs(np.where(r == 0, 1, r)))).astype(int) - most.bit_length() + 1
        e = np.maximum(e + (np.abs(np.rint(r / 2.0**e)) > most), -14 if fmt != "MXFP4" else -126)
        n = np.rint(r / 2.0**e).astype(int)
        r = r - n * 2.0**e
        for i in np.flatnonzero(n) if j >= first else ():
            sign, left, b = np.sign(n[i]), abs(n[i]), out[i, j - first]
            if fmt == "MXFP4":
                code = np.zeros(32, np.uint8)
                code[:left // 12] = 7
                values = [0, 1, 2, 3, 4, 6, 8]
                a = max(x for x in values if x <= left % 12)
                code[30:] = values.index(a), values.index(left % 12 - a)
                code |= np.where((code > 0) & (sign < 0), 8, 0).astype(np.uint8)
                b[0], b[1:] = e[i] + 128, code[:16] | code[16:] << 4
                continue
            m = most // 32
            q = sign * np.clip(left - m * np.arange(32), 0, m)
            b[:2] = np.array([2.0**e[i]], np.float16).view(np.uint8)
            if fmt == "Q8_0":
                b[2:] = q.astype(np.int8).view(np.uint8)
            else:  # (w = d (q - z), or d q + m with m = -z d; 5 bits: the high ones apart)
                z, at = m + 1, 4 if fmt in ("Q4_1", "Q5_1") else 2
                b[2:at] = np.array([-z * 2.0**e[i]], np.float16).view(np.uint8)[:at - 2]
                if z == 16:
                    b[at:at + 4] = np.packbits(q >= 0, bitorder="little")
                b[-16:] = (q[:16] + z) % 16 | (q[16:] + z) % 16 << 4
    return out.reshape(v.size, -1)


def slice_fields(f: dict[str, np.ndarray], rows: np.ndarray, *, k0: int, cols: int, kc: int) -> dict[str, np.ndarray]:
    """Rows and the kc-column chunk at k0 of QTensor.fields() arrays (columns past ``cols``: zero fields, a K padded
    to whole chunks as the packer pads it)."""
    out = {}
    for k, v in f.items():
        per = 1 if k in ("q", "w") else cols // v.shape[1] if v.ndim == 2 else 256  # (columns per entry along K)
        x = v[rows, k0 // per:(k0 + kc) // per]
        n = kc // per - x.shape[1]
        out[k] = np.concatenate([x, np.zeros((x.shape[0], n, *x.shape[2:]), x.dtype)], axis=1) if n else x
    return out
