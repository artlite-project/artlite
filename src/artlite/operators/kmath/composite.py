"""Functions built on exp2 and recip: e^x, e^-|x|, e^g - 1, softplus, sigmoid, silu, tanh; situ (Inkling's experts'
activation: rationals and recip) (templates: ``composite.*.cc.jinja``).
A composite calls the functions a caller names (``exp_fn``, ``recip_fn``; a caller's own, e.g. one its template
already defines) or the defaults, and its name carries the choice."""

from __future__ import annotations

import numpy as np

from .exponent import exp2
from .fn import KM, LANES, Fn, bound, check, make
from .reciprocal import recip

TANH_REL = 5.6e-5  # kmath.tanh's bound, of max(|tanh x|, 2^-8): 1 - e cancels below (2^-15.6 absolute)
EXPM1_C = tuple(np.float32(1) / np.float32(k) for k in (5040, 720, 120, 24, 6, 2))  # (e^g - 1 - g) / g^2, highest first
ATANH_C = tuple(np.float32(1) / np.float32(k) for k in (11, 9, 7, 5, 3, 1))  # atanh(s) / s in s^2, highest first
# situ's tanh: tanh(x) ~ x P(x^2) / Q(x^2), P = p0 + p1 x^2 + p2 x^4 + p3 x^6, Q = 1 + q1 x^2 + q2 x^4 + q3 x^6, of x clamped
# to 7 (tanh(7) = 1 - 1.7e-6): a weighted least-squares fit within 9e-7 of tanh
# kmath.situ(prec="bf16")'s bound, of max(|situ|, 1): its mean 3.7e-3; the largest near g = -4 with a large up term (the
# bf16 rationals' rounding, ~1% of s, through 1 + s; exact hi + lo arithmetic in the gate's terms: 1.35% at 3x the cost)
SITU_BF16 = 5.3e-2
SITU_TANH = ((0.9999956894384776, 0.12302230986947059, 0.002277031900786566, 3.930214770282807e-06),
             (0.45634080054768666, 0.021072380027093683, 0.0001423555092368685), 7.0)
# kmath.situ(64, prec="bf16")'s tanh: x P(x^2) / Q(x^2), P = p0 + p1 x^2, Q = 1 + q1 x^2 + q2 x^4, x clamped to 5 (tanh(5) =
# 1 - 9e-5): a minimax fit within 2e-3 of tanh, under the bf16 chain's rounding (SITU_TANH's degrees in the same chain: as
# accurate)
SITU_TANH12 = ((0.9990767061630178, 0.07924755394769278), (0.40918811390551524, 0.005924604625144991), 5.0)
SITU_TABLE = 13 * 32  # (kmath.situ(64, prec="bf16")'s constants: bf16 elements of the caller's table)


def _local(fn: Fn) -> str:
    return fn.name.removeprefix(KM + "_")


def _take(what: str, fn: Fn | None, default: Fn, **need: str | int | set[str] | None) -> tuple[Fn, str]:
    """The function a composite calls for ``what``: ``fn`` (a caller's, e.g. one its template already defines) or
    ``default``, checked against what the composite needs (``func``, ``lanes``, ``params``; a set: any of its values);
    and the suffix it adds to the composite's name (none for the default)."""
    fn = default if fn is None else fn
    for k, v in need.items():
        have = getattr(fn, k) if k in ("func", "lanes") else fn.params.get(k)
        if have not in (v if isinstance(v, set) else {v}):
            raise ValueError(f"kmath: {what} = {fn.name}: its {k} is {have!r}, not {v!r}")
    return fn, "" if fn.name == default.name else f"__{_local(fn)}"


def exp(lanes: int, *, arg: str = "float", neg: bool = False, exp_fn: Fn | None = None, inline: bool = True) -> Fn:
    """e^x (``neg``: e^-x) of ``lanes`` lanes as ``exp_fn``(x log2 e) (an exp2 of fp32 arguments).

    ``arg`` "float": fp32 x, x log2 e through al::log2e (~2^-16 relative: e^x off by ~1.6e-5 |x|), 1.4e-3 for x in [-87,
    88), 2^-15.9 for |x| <= 1 (``exp_fn`` default: the fp32 one).

    ``arg`` "bfloat16": bf16 x, x log2 e as the two products of x with log2 e's bf16 parts in one accumulator (al::log2e's
    values: x's lo part is 0), the bf16-level exp2 below "zero" by default (a gate's e^-x: 0.4 bf16 ULP; exactly 0 where
    -x log2 e <= -127)."""
    check("lanes", lanes, LANES)
    check("arg", arg, ("float", "bfloat16"))
    if neg and arg == "float":
        raise ValueError("kmath: exp neg = True takes a bf16 x")
    bf = arg == "bfloat16"
    e, tag = _take("exp_fn", exp_fn, exp2(lanes, below="zero", inline=True) if bf else exp2(lanes, prec="fp32"),
                   func="exp2", lanes=lanes, bias=None)
    ulp, rel = (0.4, None) if bf else (None, 1.4e-3)
    ulp, rel = (None, None) if tag else (ulp, rel)
    lo = 88.0 if not neg else -88.0
    return make(f"exp_{'b' if bf else ''}{lanes}" + ("_neg" if neg else "") + tag + ("" if inline else "_o"),
                "composite.exp.cc.jinja", inline=inline, deps=(e,), lanes=lanes, arg=arg, ret="float", func="exp",
                params={"arg": arg, "neg": neg, "exp_fn": e},
                domain=(-87.0, 88.0) if not neg else (-88.0, 87.0),
                valid=(max(e.valid[0] / 1.45, -1e38), 88.0) if not neg else (-88.0, 3e38), ulp=ulp, rel=rel,
                variables={"N": lanes, "exp2": e.name, "bf": bf, "neg": neg, "lo": lo, "bound": bound(ulp, rel)})


def expneg(lanes: int, *, exp_fn: Fn | None = None, inline: bool = True) -> Fn:
    """e^(-|x|) of ``lanes`` fp32 lanes, ``exp`` of -|x| through ``exp_fn`` (an exp2 of fp32 arguments; default: the
    fp32 one)."""
    check("lanes", lanes, LANES)
    e, tag = _take("exp_fn", exp_fn, exp2(lanes, prec="fp32"), func="exp2", lanes=lanes, bias=None,
                   below={"clamp", "zero"})
    x = exp(lanes, exp_fn=e)
    rel = None if tag else 1.4e-3
    return make(f"expneg_{lanes}{tag}" + ("" if inline else "_o"), "composite.expneg.cc.jinja", inline=inline,
                deps=(x,), lanes=lanes, arg="float", ret="float", func="expneg", params={"exp_fn": e},
                domain=(-87.0, 87.0), valid=(-1e38, 1e38), rel=rel,
                variables={"N": lanes, "exp": x.name, "bound": bound(None, rel)})


def expm1(lanes: int, *, exp_fn: Fn | None = None, inline: bool = False) -> Fn:
    """e^g - 1 of ``lanes`` fp32 lanes for g <= 0 to 2^-15.6 (``exp_fn``: an exp2 of fp32 arguments, default the
    fp32 one)."""
    check("lanes", lanes, LANES)
    e, tag = _take("exp_fn", exp_fn, exp2(lanes, prec="fp32"), func="exp2", lanes=lanes, bias=None,
                   below={"clamp", "zero"})
    x = exp(lanes, exp_fn=e)
    rel = None if tag else 2.0e-5
    return make(f"expm1_{lanes}{tag}" + ("_i" if inline else ""), "composite.expm1.cc.jinja", inline=inline,
                deps=(x,), lanes=lanes, arg="float", ret="float", func="expm1", params={"exp_fn": e},
                domain=(-87.0, 0.0), valid=(-1e38, 0.0), rel=rel,
                variables={"N": lanes, "exp": x.name, "c": [str(k) for k in EXPM1_C], "bound": bound(None, rel)})


def _logistic(func: str, lanes: int, exp_fn: Fn | None, recip_fn: Fn | None, inline: bool, rel: float | None,
              expneg_fn: Fn | None = None) -> Fn:
    check("lanes", lanes, LANES)
    t0 = expneg(lanes, exp_fn=exp_fn)
    t, ttag = _take("expneg_fn", expneg_fn, t0, func="expneg", lanes=lanes)
    e, e0 = t.params["exp_fn"], t0.params["exp_fn"]
    assert isinstance(e, Fn) and isinstance(e0, Fn)  # (``expneg``'s params)
    if e.name != e0.name:
        raise ValueError(f"kmath: {func} expneg_fn = {t.name}: not of exp_fn {e0.name}")
    # (out of line: the constants after expneg's call built where used)
    r, rtag = _take("recip_fn", recip_fn, recip(lanes, steps=0), func="recip", lanes=lanes, domain={"unit", "normal"})
    etag = "" if exp_fn is None else _take("exp_fn", exp_fn, exp2(lanes, prec="fp32"))[1]
    rel = None if etag or rtag or ttag else rel
    return make(f"{func}_{lanes}{etag}{rtag}{ttag}" + ("_i" if inline else ""), f"composite.{func}.cc.jinja", inline=inline,
                deps=(t, r), lanes=lanes, arg="float", ret="float", func=func, params={"expneg": t, "recip_fn": r},
                domain=(-80.0, 80.0), valid=(-1e38, 1e38), rel=rel,
                variables={"N": lanes, "expneg": t.name, "recip": r.name, "c": [str(k) for k in ATANH_C],
                           "bound": bound(None, rel), "late": not inline})


def softplus(lanes: int, *, exp_fn: Fn | None = None, recip_fn: Fn | None = None, expneg_fn: Fn | None = None,
             inline: bool = False) -> Fn:
    """softplus(x) = log(1 + e^x) of ``lanes`` fp32 lanes: 2^-14.6 for |x| <= 1, 2^-8.8 at |x| = 80 (the error of x
    log2 e grows with |x|; ``exp_fn``: an exp2 of fp32 arguments, default the fp32 one; ``recip_fn``: a recip on [1, 2],
    default the scalar unit's inv, inlined; ``expneg_fn``: ``expneg`` of that exp_fn, default inlined: out-of-line ones
    of both, which a core's sigmoid can call too, hold their code once)."""
    return _logistic("softplus", lanes, exp_fn, recip_fn, inline, 2.3e-3, expneg_fn)


def _sigmoid_bf16(lanes: int, exp_fn: Fn | None, inline: bool) -> Fn:
    check("lanes", lanes, LANES)
    e, tag = _take("exp_fn", exp_fn, exp2(lanes, below="zero", inline=True), func="exp2", lanes=lanes, bias=None,
                   below="zero")
    x = exp(lanes, arg="bfloat16", neg=True, exp_fn=e)
    ulp = None if tag else 0.74
    return make(f"sigmoid_b{lanes}{tag}" + ("_i" if inline else ""), "composite.sigmoid_bf16.cc.jinja", inline=inline,
                deps=(x,), lanes=lanes, arg="bfloat16", ret="bfloat16", func="sigmoid",
                params={"prec": "bf16", "exp_fn": e}, domain=(-87.0, 100.0), valid=(-87.0, 3e38), ulp=ulp,
                variables={"N": lanes, "exp": x.name, "bound": bound(ulp, None)})


def sigmoid(lanes: int, *, prec: str = "fp32", exp_fn: Fn | None = None, recip_fn: Fn | None = None,
            expneg_fn: Fn | None = None, inline: bool = False) -> Fn:
    """sigmoid(x) = 1 / (1 + e^-x) of ``lanes`` lanes.

    ``prec`` "fp32": of fp32 x, as accurate as softplus (``exp_fn``, ``recip_fn``, ``expneg_fn``: as softplus').

    ``prec`` "bf16": of bf16 x, rounded to bf16 (a gate): 0.74 bf16 ULP for x in [-87, 100) (0.64 for |x| <= 20); e^-x
    through ``exp``'s bf16 form (``exp_fn``: an exp2 of fp32 arguments with below "zero"; default the bf16-level one,
    inlined), the reciprocal aie::inv."""
    check("prec", prec, ("fp32", "bf16"))
    if prec == "bf16":
        if recip_fn is not None or expneg_fn is not None:
            raise ValueError("kmath: sigmoid prec bf16 takes aie::inv and its exp, no recip_fn or expneg_fn")
        return _sigmoid_bf16(lanes, exp_fn, inline)
    return _logistic("sigmoid", lanes, exp_fn, recip_fn, inline, 1.8e-3, expneg_fn)


def tanh(lanes: int, *, inline: bool = False) -> Fn:
    """tanh(x) of ``lanes`` fp32 lanes for |x| < 2^127: (1 - e) / (1 + e) with x's sign, e = e^-2|x| (``exp`` of the fp32
    exp2), 1 / (1 + e) by ``recip``'s aie::inv; 2^-14.1 of max(|tanh x|, 2^-8), 2^-15.6 absolute. One fp32 chain a
    call: an array runs it out of line in a loop (Inkling's decode blend: 288 values in 64-lane calls take 1788 cycles,
    6.2 a value; a 32-lane call 7.3 a value, a 16-lane one 11.7; inlined into the loop the chain's frame spills ~6 KB)."""
    check("lanes", lanes, LANES)
    x = exp(lanes, exp_fn=exp2(lanes, prec="fp32", inline=True))
    r = recip(lanes, steps=0)
    big = float(np.float32(2.0 ** 127) * np.float32(0.99999994))
    return make(f"tanh_{lanes}" + ("_i" if inline else ""), "composite.tanh.cc.jinja", inline=inline, deps=(x, r),
                lanes=lanes, arg="float", ret="float", func="tanh", params={"exp": x, "recip_fn": r},
                domain=(-16.0, 16.0), valid=(-big, big), rel=TANH_REL, floor=2.0 ** -8,
                variables={"N": lanes, "exp": x.name, "recip": r.name, "bound": bound(None, TANH_REL)})


def silu(lanes: int, *, exp_fn: Fn | None = None, recip_fn: Fn | None = None, inline: bool = False) -> Fn:
    """silu(x) of ``lanes`` bf16 lanes -> fp32 (~16 cycles per element: fp32 math through bf16 products; relative
    error up to 1.7e-3 for x >= 0, 3.9e-3 below). The gather table is ~1 cycle: ``act(SILU)``'s bf16 is off by up to
    2^-8, ``act(SILU, f32=True)`` by 4.8e-4 and 6.9e-4, so a core with room for the table uses that. ``exp_fn``: an exp2 of fp32
    arguments that clamps (the argument reaches -3e38; default the bf16-level one, inlined); ``recip_fn``: a recip on
    [1, 2] (default 2 steps unrolled, inlined)."""
    check("lanes", lanes, LANES)
    e, etag = _take("exp_fn", exp_fn, exp2(lanes, inline=True), func="exp2", lanes=lanes, bias=None,
                    below={"clamp", "zero"})
    r, rtag = _take("recip_fn", recip_fn, recip(lanes, unroll=True), func="recip", lanes=lanes, domain="unit")
    x = exp(lanes, exp_fn=e)
    return make(f"silu_{lanes}{etag}{rtag}" + ("_i" if inline else ""), "composite.silu.cc.jinja", inline=inline,
                deps=(x, r), lanes=lanes, arg="bfloat16", ret="float", func="silu",
                params={"exp_fn": e, "recip_fn": r}, domain=(-80.0, 80.0), valid=(-1e38, 1e38),
                rel=None if etag or rtag else 4.5e-3,
                variables={"N": lanes, "exp": x.name, "recip": r.name})


def situ_coefficients(linear_beta: float) -> np.ndarray:
    """situ's terms tanh(g / 4), tanh(u / lb) (``SITU_TANH``) on the unscaled input: per term [clamp, p0 .. p3, q1 .. q3]
    (2, 8) fp32, the term's scale s in its coefficients (p_k s^(2k + 1), q_k s^(2k)), the second's P times 2 lb."""
    p, q, c = SITU_TANH
    out = []
    for b, m in ((4.0, 1.0), (linear_beta, 2 * linear_beta)):
        s = 1 / b
        out.append([c * b, *(m * pk * s ** (2 * k + 1) for k, pk in enumerate(p)),
                    *(qk * s ** (2 * k + 2) for k, qk in enumerate(q))])
    return np.array(out, np.float32)


def situ_table(linear_beta: float) -> np.ndarray:
    """kmath.situ(64, prec="bf16")'s constants, each a bf16 value (as fp32): per term (tanh(g / 4), tanh(u / lb):
    ``SITU_TANH12`` on the unscaled input, the second's P times 2 lb) [clamp, -clamp, p0, p1, q1, q2], the first's then 1
    (13: the table's 32-lane vectors in order)."""
    (p0, p1), (q1, q2), x = SITU_TANH12
    out = []
    for b, m in ((4.0, 1.0), (linear_beta, 2 * linear_beta)):
        out += [x * b, -x * b, m * p0 / b, m * p1 / b ** 3, q1 / b ** 2, q2 / b ** 4] + ([1.0] if b == 4.0 else [])
    v = np.array(out, np.float32).view(np.uint32).astype(np.uint64)
    return (((v + 0x7FFF + ((v >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)


def situ(lanes: int = 16, *, beta: float, linear_beta: float, prec: str = "fp32", hold: bool = False) -> Fn:
    """situ(g, u) = b tanh(g / b) sigmoid(g) lb tanh(u / lb) (b = ``beta``, lb = ``linear_beta``: Inkling's experts'
    activation) of n fp32 values (an array function: g in place, u, n a multiple of 16), within 3e-4 of
    max(|situ|, 1) (its output rounds to bf16 in a GEMV's hold buffer: 2e-3): with s = tanh(g / 4) the gate term is
    2 s (1 + s)^2 / (1 + s^2) (sigmoid(g) = (1 + tanh(g / 2)) / 2 in the half angle: 1 + tanh(g / 2) itself cancels
    for g below -8, 1e-3 off with fp32 products of 2^-16), so b is 4; two rationals (``SITU_TANH``) and one reciprocal
    (2 Newton steps), 30 fp32 products per 16 values, out of line. (Both terms as one 32-lane chain: 15% more code and
    2.2 KB of stack under a decode main core's collect.) ``prec`` "bf16": the same form in bf16
    arithmetic on two bf16 vectors of 32 (a vector function of g and u: ``arg`` "bfpair"; the decode's MoE rounds; not
    inlined: the coefficients' broadcasts held across a caller's loop spill), within SITU_BF16 of max(|situ|, 1).
    ``lanes`` 64 with "bf16": as accurate in two pipelined passes over arrays, 64 values a step
    (``composite.situ_nd.cc.jinja``: the parts ``_table``, ``_nd``, ``_q``; ~1 cycle a value, the 32-lane vector
    function ~4): the DiT's output core and the prefill's gate / up epilogue. ``hold``: ``_nd`` loads its constants
    before its loop, which spills them, instead of in each step (II 53 both ways): the epilogue's loop, whose step count
    is a run-time value, does not pipeline with those loads (104 cycles a step)."""
    check("beta", beta, (4.0,))
    check("prec", prec, ("fp32", "bf16"))
    tag = f"{linear_beta:g}".replace(".", "p")
    c = situ_coefficients(linear_beta)
    if prec == "bf16" and lanes == 64:
        return make(f"situ64_{tag}{'_held' if hold else ''}", "composite.situ_nd.cc.jinja", inline=True, lanes=lanes,
                    arg="bfpair", ret="accum", func="situ", params={"beta": beta, "linear_beta": linear_beta, "prec": prec},
                    domain=(-1e4, 1e4), valid=(-3e38, 3e38), rel=SITU_BF16, floor=1.0,
                    variables={"lb": f"{linear_beta:g}", "x": f"{SITU_TANH12[2]:g}", "table": SITU_TABLE,
                               "c": [f"{v:.9e}f" for v in situ_table(linear_beta)], "bound": bound(None, SITU_BF16),
                               "hold": hold})
    if prec == "bf16":
        check("lanes", lanes, (32,))
        return make(f"situ_bf16_{tag}", "composite.situ_bf16.cc.jinja", inline=False,
                    lanes=lanes, arg="bfpair", ret="bfloat16", func="situ",
                    params={"beta": beta, "linear_beta": linear_beta, "prec": prec}, domain=(-1e4, 1e4),
                    valid=(-3e38, 3e38), rel=SITU_BF16, floor=1.0,
                    variables={"lb": f"{linear_beta:g}", "c": [f"{v:.9e}f" for v in c.reshape(-1)],
                               "bound": bound(None, SITU_BF16)})
    check("lanes", lanes, (16,))
    r = recip(lanes, domain="normal", steps=2)
    rel = 3e-4
    return make(f"situ_{lanes}_{tag}", "composite.situ.cc.jinja",
                inline=False, deps=(r,), lanes=lanes, arg="pair", ret="float", func="situ",
                params={"beta": beta, "linear_beta": linear_beta}, domain=(-1e4, 1e4),
                valid=(-3e38, 3e38), rel=rel, floor=1.0,
                variables={"N": lanes, "lb": f"{linear_beta:g}", "recip": r.name,
                           "c": [f"{v:.9e}f" for v in c.reshape(-1)], "bound": bound(None, rel)})
