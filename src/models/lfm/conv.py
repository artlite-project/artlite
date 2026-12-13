"""LFM3's short convolution in the decode overlay: a job of the attention cores (``decode.attn.Attn(conv=)``: the
operator core (c, 5) of every column runs a conv layer's step between two attention layers; its D stream is the
column's only output besides the main core's C, so the conv cannot have a dedicated core).

Per conv layer and column c (its 256 channels 256 c ..: ``image.CH``), a step of S <= 4 slots:

- the "in" phase drains its rows (C objects of 64 values per slot: object j of the slots, then j + 1; j 0 .. 3 B, 4 .. 7 C,
  8 .. 11 x) into the column's two rows objects in ACT, [j][slot 4][64] bf16 (``rows_drains``), then a sync;
- a pass per sequence of the step (a step of one sequence: one pass; several sequences' slots, ``decode.step.Part``:
  one per part, in order): its X objects are ``OBJS`` (each ``XB`` bytes: metadata, then ``XPAY`` of payload), the
  ``REGION`` of the sequence's conv region (in its KV buffer), then the step's rows objects; the first one's metadata
  ``F_CONV`` and ``M_SKIP`` (the other cores skip it and the rest), payloads: taps 0 .. 3, [taps 4 .. 6 | history rows
  8, 9], history rows 0 .. 7, [rows j 0 .. 7], [rows j 8 .. 11 | unused]; a tap is [hi 256 | lo 256] bf16 (the fp32
  weight as bf16 hi + lo: ``tap_objects``), a history row 256 bf16;
- the core takes each pass's slots n and conv shift from the token object of the pass's first slot a (``decode.attn``'s
  F_TOK objects of the first kind, word ``M_CPASS``: n | shift << 8, the shift the sequence's last step's accepted
  tokens; 0 at a slot where no pass starts) and its first slot from the pass before (0, then a + n), builds the window
  [history rows shift .. shift + 5 | the pass's n rows of bx = bf16(B x), slots a ..], y_s = bf16(C_s sum_k (hi_k +
  lo_k) window[s + k]) (the sum in fp32, k in order, hi then lo; times C as bf16 hi + lo of the sum), and emits on D: y
  as [k block 32][slot n][8] bf16 (into out's packed input at slot a, ``decode.protocol.packed_slots``: ``y_dims``),
  then the new history [window rows 0 .. 5 + n] (``hist_drains``: into the sequence's region).

The history holds the previous step's 6 base rows and its rows: the next step's base starts at its accepted count
(lazy commit, as qwen35's GDN conv), so rejected drafts cost nothing and the host patches no addresses for them (a
pass's region's: by its sequence). A prefill leaves rows 0 .. 5 = its last 6 rows of bx and the next step's shift 0.
"""

import numpy as np
from ml_dtypes import bfloat16

from artlite.decode import attn
from artlite.decode.attn import TOKEN_ATT
from artlite.decode.protocol import META, SLOTS, XB, XMETA, XPAY, packed_slots
from artlite.operators import templating

CONV = XMETA.kind("lfm conv")
F_CONV = CONV.flag("F_CONV", 8)  # M_FLAGS of a conv region's first object (the other cores skip it and M_SKIP objects after it)
CONV_TOKEN = XMETA.kind("lfm conv token", extends=(TOKEN_ATT,))
M_CPASS = CONV_TOKEN.word("M_CPASS", at=45)  # a token object of the first kind: the conv pass from its slot on
CH = 256  # channels per column
WIDTH = 7  # taps (the history: WIDTH - 1 base rows and up to SLOTS step rows)
HIST = WIDTH - 1 + SLOTS  # history rows in the region
ROW = 2 * CH  # bytes of a history row
REGION = 3  # X objects of a sequence's conv region (taps, history)
OBJS = 5  # X objects of a pass: its sequence's region's, then the step's rows objects
TAP = 2 * ROW  # bytes of a tap: [hi 256 | lo 256] bf16
H8 = XPAY + 3 * TAP  # (in the region's payloads, object i's at XPAY i) history rows 8, 9: after taps 4 .. 6
D_BYTES = 128  # a D object (decode.attn's d_len at head_dim 128)
YO, HO = CH * 2 // D_BYTES, ROW // D_BYTES  # D objects of a slot's y, of a history row
assert 4 * TAP == XPAY and H8 + 2 * ROW == 2 * XPAY and 8 * ROW == XPAY and 8 * SLOTS * 128 == XPAY
assert YO == HO  # (a pass's y objects from its D objects, YO n + HO (6 + n): ``cemit``)

# state words of the operator core past the attention's (``decode.attn.STATE``): a job's (its passes, a pass's objects after
# its first: ``JOB_STATE``), then the pass's next object, its first slot (``st->c_a``), per slot its token object's
# M_CPASS (the step's passes)
STATE = attn.STATE.kind("lfm conv", extends=(attn.JOB_STATE,), exclusive_with=(attn.INK_STATE, attn.STATES_STATE))
C_CJ, C_A = STATE.words("C_CJ C_A", at=attn.A_NJX + 1)
C_PASS = STATE.block("C_PASS", SLOTS)


def tap_objects(w: np.ndarray) -> np.ndarray:
    """A layer's conv weights (hidden, WIDTH) fp32 -> per column the region's tap bytes (COLS, 7 TAP): per tap [hi | lo]
    of the column's channels (bf16 hi = bf16(w), lo = bf16(w - hi))."""
    cols = w.shape[0] // CH
    t = np.ascontiguousarray(w.reshape(cols, CH, WIDTH).transpose(0, 2, 1), np.float32)  # (col, tap, ch)
    hi = t.astype(bfloat16)
    lo = (t - hi.astype(np.float32)).astype(bfloat16)
    return np.stack([hi, lo], 2).view(np.uint8).reshape(cols, -1)


def region_bytes() -> int:
    """Bytes of a sequence's conv region of a layer and column (in its KV buffer)."""
    return REGION * XB


def rows_bytes() -> int:
    """Bytes of a column's rows objects of a conv layer (in ACT): the step's B, C and x."""
    return (OBJS - REGION) * XB


def payload(i: int) -> int:
    """Byte offset of object i's payload in a conv region (or in the rows objects)."""
    return i * XB + 4 * META


def pass_word(n: int, shift: int) -> int:
    """``M_CPASS`` of a pass of n slots whose history shifts by ``shift`` rows."""
    return n | shift << 8


def rows_drains(S: int) -> list[tuple[int, int, tuple[int, int, int, int]]]:
    """The in phase's C drains into a column's rows objects (offset, bytes, dims): rows j 0 .. 7 into the first one's
    payload, j 8 .. 11 into the second's, each C object (j, slot s) at [j][slot 4][64]."""
    dims = (32, S, 32, 128)
    return [(payload(0), 8 * S * 128, dims), (payload(1), 4 * S * 128, dims)]


def hist_drains(n: int) -> list[tuple[int, int]]:
    """The new history's D drains of a pass of n slots into its sequence's conv region (offset, bytes): rows 0 .. 7 into
    object 2's payload, the rest (rows 8, 9) after the taps in object 1's."""
    rows = WIDTH - 1 + n
    out = [(payload(2), min(rows, 8) * ROW)]
    if rows > 8:
        out.append((payload(1) + 3 * TAP, (rows - 8) * ROW))
    return out


def history_parts(o: int) -> tuple[tuple[int, int, int], ...]:
    """The history rows of the conv region at offset o: (offset, offset in the HIST rows, bytes) of rows 0 .. 7 (object
    2's payload) and rows 8, 9 (after the taps in object 1's)."""
    return (o + payload(2), 0, 8 * ROW), (o + payload(1) + 3 * TAP, 8 * ROW, 2 * ROW)


def y_bytes(n: int) -> int:
    """Bytes of the column's y of a pass of n slots."""
    return CH * n * 2


def y_dims(n: int, S: int) -> tuple[int, int, int, int] | None:
    """The dims of a pass's y drain (n slots) into out's packed input of a step of S slots ([k block][slot sp][8]: the
    pass's slots of each k block), None where they are the whole of it."""
    sp = packed_slots(S)
    return None if n == sp else (4 * n, CH // 8, 4 * sp, 4 * sp * CH // 8)


_SRC = templating.load("models/lfm/conv.cc.jinja")


class ConvJob:
    """The conv step as a job of the attention cores (``decode.attn.Attn(conv=)``): its workspace (``need`` bytes from
    a region of the attention core's scratch on), its kernels (``render``), and the hooks ``decode.attn`` calls:
    ``begin_src`` (abegin: a conv region's first object), ``token_src`` (the token objects of the first kind: the step's
    passes)."""

    flag = F_CONV
    state = STATE
    d_bytes = D_BYTES

    @staticmethod
    def layout() -> dict[str, int]:
        """Byte offsets of the conv's regions (from its base): taps, the emitted y and history (in a row: cemit), B and C
        rows."""
        out = {"taps": 0, "y": WIDTH * TAP}
        out["hist"] = out["y"] + CH * 2 * SLOTS
        out["bc"] = out["hist"] + HIST * ROW
        out["size"] = out["bc"] + XPAY
        return out

    @property
    def need(self) -> int:
        return self.layout()["size"]

    def render(self, p: str, *, X: str, consts: dict[str, int]) -> str:
        """(X: the suffix of the worker's kernels when they are page code: ``decode.attn.Attn(pages=)``; after the
        attention's workspace struct)"""
        return _SRC.render(p=p, X=X, c=self.layout(), CH=CH, WIDTH=WIDTH, ROW=ROW, TAP=TAP, XPAY=XPAY,
                           META=META, OBJS=OBJS, D_BYTES=D_BYTES, YO=YO, HO=HO, SLOTS=SLOTS, **consts)

    def begin_src(self, p: str) -> str:
        """abegin's call for an F_CONV object (x, ws in scope)."""
        return f"{p}_cbegin(x, ws);"

    def token_src(self) -> str:
        """abegin's lines for a token object of the first kind t (m, st, t in scope): its slot's pass; the step's first
        pass from slot 0."""
        return (f"st->c_pass[t] = m[{M_CPASS}];\n"
                "            st->c_a = 0;")
