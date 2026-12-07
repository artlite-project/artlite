"""1 / x (template: ``reciprocal.cc.jinja``)."""

from __future__ import annotations

import numpy as np

from .fn import LANES, Fn, bound, check, make

# recip's bound per steps (relative; the Newton steps square a 1/17 guess's error, the fp32 products' rounding stays;
# 0: aie::inv, within 1 fp32 ULP of the correctly rounded result)
_RECIP_REL = {0: 1.1e-7, 2: 4.1e-5, 3: 1.5e-5}


def recip(lanes: int, *, domain: str = "unit", steps: int = 2, unroll: bool = False, inline: bool = True,
          late: bool = False) -> Fn:
    """1 / x of ``lanes`` fp32 lanes.

    ``steps`` 0: the scalar unit's inv of each lane (aie::inv), within 1 fp32 ULP of the correctly rounded result for any
    normal x > 0 (either ``domain``): ~1.7 cycles and ~3 instructions a lane, 27 cycles for 16 lanes out of line, where
    3 Newton steps' latency takes 159 (a sigmoid's or softplus's reciprocal); a pipelined loop runs Newton's vector
    steps at fewer cycles a lane (silu's).

    ``steps`` 2 or 3: to ~2^-16, that many Newton steps after a linear guess, ``domain`` "unit" (x in [1, 2]) or
    "normal" (normal x > 0: the mantissa's reciprocal, the exponent negated in the bits); a loop (each step needs the
    last: not pipelined; ~80 bundles less than unrolled at the same cycles) or ``unroll``ed (inlined in silu: ~7%
    faster); ``late``: its fp32 constants built where used (al::late: inlined after a call of an out-of-line caller)."""
    check("lanes", lanes, LANES)
    check("domain", domain, ("unit", "normal"))
    check("steps", steps, (0, 2, 3))
    rel = _RECIP_REL[steps]
    if steps == 0:
        dom = (2.0 ** -126, np.nextafter(2.0 ** 125, np.inf))
        return make(f"recip_{lanes}_inv" + ("" if inline else "_o"), "reciprocal.cc.jinja", inline=inline, lanes=lanes,
                    arg="float", ret="float", func="recip", params={"domain": "normal", "steps": 0, "unroll": False},
                    domain=dom, valid=dom, rel=rel,
                    variables={"N": lanes, "steps": 0, "bound": bound(None, rel), "dom": "[2^-126, 2^125]"})
    dom = (1.0, 2.0) if domain == "unit" else (2.0 ** -126, 2.0 ** 125)
    local = f"recip_{lanes}" + ("_normal" if domain == "normal" else "") + f"_n{steps}" + ("_u" if unroll else "")
    local += ("" if inline else "_o") + ("_l" if late else "")
    return make(local, "reciprocal.cc.jinja", inline=inline, lanes=lanes, arg="float", ret="float", func="recip",
                params={"domain": domain, "steps": steps, "unroll": unroll},
                domain=(dom[0], np.nextafter(dom[1], np.inf)), valid=(dom[0], np.nextafter(dom[1], np.inf)), rel=rel,
                variables={"N": lanes, "normal": domain == "normal", "steps": steps, "unroll": unroll, "late": late,
                           "bound": bound(None, rel), "dom": "[1, 2]" if domain == "unit" else "[2^-126, 2^125]"})
