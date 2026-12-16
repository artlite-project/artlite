"""The object counts of a group: how many X and A objects follow an X object, as the cores count them. One description
(``Expr`` statements over a phase's metadata words, a core's state words and its locals) that the cores render into
their ``begin`` functions (C++: ``c``) and the tests evaluate (Python: ``run``), so that no count is written twice.

A main core's phase (``decode.protocol``: F_MAIN, not F_LOADR) is followed by its input objects: M_NX strips, 2^lper
of them per object in a packed design (``input_lper``, of the input's slots per k block ``input_sp``; a combine's
objects whole; the host's fills push as many, ``protocol.input_objects``), under its norm-weight A objects with F_NORM
(``NX_PER_NORM`` input strips each), then its M_NT A objects (tiles; an expert object's chain head's: M_NTH). The main
core's trip counts (``design.hbegin.cc.jinja``) take ``input_sp`` and ``input_lper`` as rendered here; every model
core takes the phase's objects in the main core's order (``PhaseSkip``: its ``begin`` statements, its norm-weight
object's ``anb``; a core that takes X alone, ``inputs``). Another core's object is followed by M_SKIP X objects and
M_NASKIP A objects (``design.main.cc.jinja``'s ``begin``).

The expressions keep C's int semantics where they matter (``>>`` of a nonnegative value, ``/`` of nonnegative values).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence

from .protocol import (
    F_COMB,
    F_EXPERT,
    F_NORM,
    F_POST,
    M_FLAGS,
    M_NS,
    M_NT,
    M_NTH,
    M_NX,
    M_SP,
    lper_table,
)

Env = dict[str, object]  # (``run``) "m": a metadata object's words, "st": a core's state words by name, the locals


class Expr:
    """An int expression: ``c()`` its C++ text, ``__call__(env)`` its value."""

    def __init__(self, c: str, f: Callable[[Env], int]):
        self._c, self._f = c, f

    def c(self) -> str:
        return self._c

    def __call__(self, env: Env) -> int:
        return int(self._f(env))

    def _bin(self, o: Expr | int, op: str, f: Callable[[int, int], int]) -> Expr:
        o = lift(o)
        return Expr(f"({self._c} {op} {o._c})", lambda e: f(self(e), o(e)))

    def __add__(self, o: Expr | int) -> Expr:
        return self._bin(o, "+", lambda a, b: a + b)

    def __sub__(self, o: Expr | int) -> Expr:
        return self._bin(o, "-", lambda a, b: a - b)

    def __rshift__(self, o: Expr | int) -> Expr:
        return self._bin(o, ">>", lambda a, b: a >> b)

    def __lshift__(self, o: Expr | int) -> Expr:
        return self._bin(o, "<<", lambda a, b: a << b)

    def __and__(self, o: Expr | int) -> Expr:
        return self._bin(o, "&", lambda a, b: a & b)

    def div(self, n: int) -> Expr:
        """Division by a positive constant (C's, of a nonnegative value)."""
        return Expr(f"({self._c} / {n})", lambda e: self(e) // n)


def lift(v: Expr | int) -> Expr:
    return v if isinstance(v, Expr) else Expr(str(v), lambda e: v)


def meta(word: int) -> Expr:
    """A metadata word of the X object (``m``)."""
    return Expr(f"m[{word}]", lambda e: e["m"][word])


def flag(f: int) -> Expr:
    """The X object's flags (``flags``, its M_FLAGS) with ``f``'s bits: a condition."""
    return Expr(f"(flags & {f})", lambda e: int(e["m"][M_FLAGS]) & f)


def bit(f: int) -> Expr:
    """1 if the X object's flags have any of ``f``'s bits, else 0."""
    return Expr(f"((flags & {f}) ? 1 : 0)", lambda e: 1 if int(e["m"][M_FLAGS]) & f else 0)


def eq(a: Expr | int, b: Expr | int) -> Expr:
    a, b = lift(a), lift(b)
    return Expr(f"({a.c()} == {b.c()})", lambda e: int(a(e) == b(e)))


def state(name: str) -> Expr:
    """A state word of the core (``st->name``)."""
    return Expr(f"st->{name}", lambda e: e["st"][name])


def local(name: str) -> Expr:
    return Expr(name, lambda e: e[name])


def sel(cond: Expr, a: Expr | int, b: Expr | int) -> Expr:
    """cond ? a : b."""
    a, b = lift(a), lift(b)
    return Expr(f"({cond.c()} ? {a.c()} : {b.c()})", lambda e: a(e) if cond(e) else b(e))


def lower(a: Expr | int, n: int) -> Expr:
    """min(a, n)."""
    a = lift(a)
    return Expr(f"({a.c()} > {n} ? {n} : {a.c()})", lambda e: min(a(e), n))


def ceil_shift(n: Expr | int, s: Expr | int) -> Expr:
    """ceil(n / 2^s) of a nonnegative n (s 0: n)."""
    if isinstance(s, int) and s == 0:
        return lift(n)
    n, s = lift(n), lift(s)
    return Expr(f"(({n.c()} + (1 << {s.c()}) - 1) >> {s.c()})", lambda e: (n(e) + (1 << s(e)) - 1) >> s(e))


def lper(sp: Expr, slots: int) -> Expr:
    """log2 of an input object's strips in a packed design of ``slots``: an object holds the k blocks of slots / sp
    strips (sp: the input's slots per k block, ``protocol.packed_slots``; sp == slots or any other value: 0, whole
    objects)."""
    table = lper_table(slots)
    text = "0"
    for v, b in sorted(table.items(), key=lambda t: t[1]):
        text = f"({sp.c()} == {v} ? {b} : {text})"
    return Expr(text, lambda e: table.get(sp(e), 0))


# -- statements ---------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Let:
    name: str
    value: Expr


@dataclasses.dataclass(frozen=True)
class Set:
    word: str
    value: Expr


@dataclasses.dataclass(frozen=True)
class If:
    cond: Expr
    then: tuple
    orelse: tuple = ()


Stmt = Let | Set | If


def _bare(text: str) -> str:
    """The text without its outer parentheses where they enclose all of it."""
    if not (text.startswith("(") and text.endswith(")")):
        return text
    depth = 0
    for i, ch in enumerate(text):
        depth += {"(": 1, ")": -1}.get(ch, 0)
        if depth == 0 and i < len(text) - 1:
            return text
    return text[1:-1]


def c(body: Sequence[Stmt], indent: str = "") -> str:
    """The statements as C++ (``m``, ``flags`` and ``st`` in scope), one per line."""
    out = []
    for s in body:
        if isinstance(s, Let):
            out.append(f"{indent}const int {s.name} = {_bare(s.value.c())};")
        elif isinstance(s, Set):
            out.append(f"{indent}st->{s.word} = {_bare(s.value.c())};")
        else:
            out.append(f"{indent}if ({_bare(s.cond.c())}) {{")
            out.append(c(s.then, indent + "    "))
            if s.orelse:
                out.append(f"{indent}}} else {{")
                out.append(c(s.orelse, indent + "    "))
            out.append(f"{indent}}}")
    return "\n".join(line for line in out if line)


def run(body: Sequence[Stmt], env: Env) -> Env:
    """The statements on ``env`` (its "st" updated in place, its locals added)."""
    for s in body:
        if isinstance(s, Let):
            env[s.name] = s.value(env)
        elif isinstance(s, Set):
            env["st"][s.word] = s.value(env)
        else:
            run(s.then if s.cond(env) else s.orelse, env)
    return env


# -- the phase's objects ------------------------------------------------------------------------------------------


def input_sp(slots: int) -> Expr:
    """A phase's input slots per k block in a packed design (``protocol.packed_slots``): the host's M_SP in a design of 8
    or 16 slots (a phase's own: whole octets for some of them), packed_slots(M_NS) in one of 4."""
    if slots >= 8:
        return meta(M_SP)
    S = meta(M_NS)
    return sel(eq(S, 1), 1, sel(eq(S, 2), 2, 4))


def input_lper(*, packed: bool, slots: int, moe: bool = False, sp: Expr | None = None) -> Expr:
    """log2 of a phase's input objects' strips: lper of the input's slots per k block (``sp``: an expression of it,
    default ``input_sp``) in a packed design, else 0 (an object a strip); ``moe``: an MoE design's combine (F_COMB)
    takes whole objects, a slot's half's partials each."""
    if not packed:
        return lift(0)
    lp = lper(input_sp(slots) if sp is None else sp, slots)
    return sel(flag(F_COMB), 0, lp) if moe else lp


@dataclasses.dataclass(frozen=True)
class PhaseSkip:
    """How a model core takes a main core's phase (F_MAIN, not F_LOADR) to skip it, in the main core's order: (``post``)
    an F_POST phase's partial sums object first (S nps), then the input objects: under the norm-weight objects with F_NORM
    (or F_POST; S nno of them, S xl the strips left, each object's inputs S nxn: ``anb``) or else S nxskip, then S naskip
    A objects (M_NT; ``expert``: an expert object's chain head's, M_NTH). ``states``: a states design's F_STATES phases
    (fp32 state objects, an object each, under one norm-weight object at most; a partial sums object first with F_COEF)
    and F_INK phases (after the tiles the step's taps A object, a history X object per part of the step, S nparts, and
    the queries' A object: S nxskip2, S naskip2). A core that takes X alone counts ``inputs``."""

    slots: int
    packed: bool
    npn: int  # input objects per norm-weight object
    post: bool = False
    states: bool = False
    expert: bool = False
    moe: bool = False  # (an MoE design's: its combines' whole objects, ``input_lper``)
    flags: dict[str, int] = dataclasses.field(default_factory=dict)  # (``states``) F_STATES, F_COEF, F_INK, M_INKN

    def _lper(self) -> tuple[Stmt, ...]:
        """The input's slots per k block and lper as locals (``sp``, ``lper``) of a packed design."""
        if not self.packed:
            return ()
        return (Let("sp", input_sp(self.slots)),
                Let("lper", input_lper(packed=True, slots=self.slots, moe=self.moe, sp=local("sp"))))

    def inputs(self, name: str, *, word: bool = True) -> tuple[Stmt, ...]:
        """The statements that count a phase's input objects into ``name``: a state word (``word``) or a local (a core
        that takes X alone: of a design without post or states phases)."""
        assert not (self.post or self.states), "a core that takes X alone: no F_POST or F_STATES phases"
        n = ceil_shift(meta(M_NX), local("lper") if self.packed else 0)
        return (*self._lper(), Set(name, n) if word else Let(name, n))

    def input_objects(self, m: Sequence[int]) -> int:
        """(``inputs``) A phase's input objects (``m``: its metadata words)."""
        return run(self.inputs("n", word=False), {"m": m})["n"]

    def begin(self) -> tuple[Stmt, ...]:
        """The statements of the core's ``begin`` on a phase's metadata object (its counts cleared before)."""
        nx = local("nx")
        lp = local("lper") if self.packed else 0
        norm = flag(F_NORM | (F_POST if self.post else 0))
        head = (Let("nx", meta(M_NX)), *self._lper())
        plain = ((Set("lper", local("lper")),) if self.packed else ()) + ((Set("nps", bit(F_POST)),) if self.post else ())
        plain += (If(norm, (Set("nno", (nx + (self.npn - 1)).div(self.npn)), Set("xl", nx)),
                     (Set("nxskip", ceil_shift(nx, lp)),)),
                  Set("naskip", sel(flag(F_EXPERT), meta(M_NTH), meta(M_NT)) if self.expert else meta(M_NT)))
        if not self.states:
            return (*head, *plain)
        f = self.flags
        ink = If(flag(f["F_INK"]), (Set("naskip", state("naskip") + 1), Set("nxskip2", state("nparts")),
                                     Set("naskip2", sel((meta(f["M_INKN"]) >> 12) & 15, 1, 0))))
        sts = (Set("lper", lift(0)), Set("nps", bit(f["F_COEF"])), Set("nno", bit(F_NORM)), Set("xl", nx),
               Set("nxskip", sel(flag(F_NORM), 0, nx)), Set("naskip", meta(M_NT)))
        return (*head, If(flag(f["F_STATES"]), sts, (*plain, ink)))

    def anb(self) -> tuple[Stmt, ...]:
        """The statements of a norm-weight object (``anb``): the input objects under it (S nxn), the strips left (S xl);
        (states) an F_STATES phase's one object takes them all."""
        left = local("left")
        n = lower(left, self.npn)
        if self.states:
            n = sel(eq(state("nno"), 1), left, n)
        return (Let("left", state("xl")), Let("n", n),
                Set("nxn", ceil_shift(local("n"), state("lper") if self.packed else 0)), Set("xl", left - local("n")))

    def counts(self, m: Sequence[int], *, nparts: int = 1) -> tuple[int, int]:
        """(X, A) objects after a phase's metadata object, the core's walk of them (``begin``, then per norm-weight
        object ``anb``)."""
        st: dict[str, int] = dict.fromkeys(("lper", "nps", "nno", "xl", "nxn", "nxskip", "naskip", "nxskip2", "naskip2"),
                                           0) | {"nparts": nparts}
        run(self.begin(), {"m": m, "st": st})
        x = st["nps"] + st["nxskip"] + st["nxskip2"]
        for _ in range(st["nno"]):
            run(self.anb(), {"m": m, "st": st})
            x += st["nxn"]
        return x, st["nno"] + st["naskip"] + st["naskip2"]
