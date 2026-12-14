"""What the Gated DeltaNet's decode core (``gdn.py``) and prefill operators (``gdn_prefill.py``) share: a layer's
dimensions per column (``GdnDims``), the fp32 math (``MATH``: kmath, 16 lanes, one out-of-line exp2 for all of it; ``gm`` in
the templates; ``GATE_MATH``: of 32 lanes, the decode cores' with a sigmoid output gate) and the kernel helpers
(``gdn_math.cc.jinja``, rendered with p, eps, D, gm and sigmoid, whether to define it, in an anonymous namespace: the decode
core includes them, a prefill operator renders ``helpers_source``; the helper names are under ``GDN``, one copy for the
operators of a fused program)."""

from artlite.model_config import QwenConfig
from artlite.operators import kmath, templating
from artlite.operators.design import COLS
from artlite.operators.kernel_source import kernel_prefix

D = 128  # ssm_state: k and v dims of a head
PANEL = 4096  # bytes of a state panel (128 i x 8 j fp32)

GDN = kernel_prefix("gdn")


def _math(n: int) -> dict[str, kmath.Fn]:
    """The math of n lanes (the SiLU's 32 whatever n)."""
    e2 = kmath.exp2(n, prec="fp32")
    shared = {"exp_fn": e2, "recip_fn": kmath.recip(n, steps=0, inline=False),
              "expneg_fn": kmath.expneg(n, exp_fn=e2, inline=False)}  # (``softplus_s``, ``sigmoid_s``)
    return {"exp2": e2, "exp": kmath.exp(n, exp_fn=e2), "expm1": kmath.expm1(n, exp_fn=e2),
            "softplus": kmath.softplus(n, exp_fn=e2), "sigmoid": kmath.sigmoid(n, exp_fn=e2), "silu": kmath.silu(32),
            # (a core with both: their e^(-|x|) and reciprocal out of line, once)
            "softplus_s": kmath.softplus(n, **shared), "sigmoid_s": kmath.sigmoid(n, **shared)}


MATH = _math(16)
# (a decode core with a sigmoid output gate (Qwen4's): its 8 D sigmoids a v head in calls of 32 lanes, 9.3K cycles
# against 15.5K in 16-lane ones (one fp32 chain a call, about as long at 32 lanes), for 224 B more of the math's code;
# its gates' 16 values a slot in the same calls)
GATE_MATH = _math(32)


def helpers_source(eps: float) -> str:
    """The helpers' source (with the sigmoid) for RMS norm epsilon ``eps``."""
    return templating.load("models/qwen35/gdn_math.cc.jinja").render(p=GDN, eps=repr(eps), D=D, gm=MATH, sigmoid=True)


class GdnDims:
    """A GDN layer's sizes per column for a model: HC v heads (pairs of them: even), CH conv channels, NB conv blocks of
    D channels, the column's state panels."""

    def __init__(self, cfg: QwenConfig):
        assert cfg.ssm_state == D and cfg.ssm_k_heads == 2 * COLS and cfg.ssm_v_heads % (2 * COLS) == 0
        self.hc = cfg.ssm_v_heads // COLS
        assert self.hc <= 8 and self.hc % 2 == 0
        self.ch = (4 + self.hc) * D
        self.nb = self.ch // D
        self.eps = cfg.rms_norm_eps
        self.gsig = cfg.gdn_sigmoid  # (the output gate sigmoid(z), Qwen4's; else silu(z))

    @property
    def n_panels(self) -> int:
        """State panels of a column."""
        return 16 * self.hc
