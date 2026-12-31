"""The control code of a design's cores as one C++ file (Peano's clang++ compiles it once, lld links it per core).

Input: a lowered module (``lower``): every core's structured body (``For``, ``Forever``, ``If``, ``Call``, ``Acquire``,
``Release``, ``Let``, ``UseLock``; parameter reads are loads), its device's ports (a FIFO end's buffers in turn and the
locks it takes and gives), its locks (with ids) and the kernels' argument types. Addresses are not needed: a buffer is an
extern symbol named after its role in the function (``b0``, ``b1``, ... in order of first use), which each core's linker
script places (``link.script``).

Choices (the figures: bytes, and the cycles of the control code without the kernels', of the prefills' and decode
overlays' core functions as Peano compiles them):

- Cores whose code is the same text (same statements, lock ids as the core sees them, kernels and constants; only their
  buffers' names differ) share one function, named after its first core: ``core_<column>_<row>`` in a design of one
  device, ``<device>_core_<column>_<row>`` in a fused one (the page linker tells control code from kernels by this name).
- ``Acquire``: the end's acquire lock (greater or equal: the objects the core does not hold yet) and the end's current
  buffers. ``Release``: its release lock, after which the end's next buffer is the current one.
- The current buffer is known here (``_Core.at``), so that a call names it, except for an end that a loop leaves at
  another buffer than it found, or one side of a branch at another than the other: that end is a variable in the whole
  function (``_Core.carried``). An end of two buffers goes to its other one by an exclusive or with a symbol, both
  addresses' (``x0``: ``Program.turns``): one register, no copies.
- An innermost loop of a constant count has its body written once per turn of its ends' buffers where the count allows
  it (``_Core.copies``: nearly always twice), and needs no variable. Rolled, the variables are carried through the loop
  and around its calls: 19-34% more cycles in a prefill's matrix products, for 13% fewer bytes. Written here rather than
  asked for by a pragma: Peano leaves a loop that it unrolled by a pragma alone, but dissolves one of two passes. No other
  loop is unrolled (``link.compile_cores``): writing out those of four passes grows a matrix product's function by 8-26%
  for 3% fewer cycles.
- A loop without calls (a FIFO's skip loop: acquire, release) could be a zero-overhead loop, whose setup and end are
  padded to full bundles: 12% more bytes in the decode overlays, no fewer cycles (its lock instructions keep their
  distance either way). It is a branch loop (``BRANCH_LOOP``, a hint of Peano's), and so is a loop that ends with one:
  LLVM's CodeGenPrepare merges their two latches into one branch, which keeps only the outer loop's hints. No compiler
  flag for this: an explicit one takes precedence over every hint. Loops with calls are never zero-overhead loops.
- A load (a parameter, a loop's count) stays behind every acquire in front of it: until this core has the lock, the
  sequence or another core may still write the word (a decode overlay's helper core writes the main core's loop counts,
  at an address that a command gave it). It may go before the releases in front of it, and does (``_simplified``). So the
  lock instructions are those that Peano orders with every access to memory, not those that it orders with one object
  (``__builtin_aie2p_acquire_ptr``).
- A lock id in core code is 0-15 for a lock of the south neighbour, 16-31 west, 32-47 north, 48-63 the core's own
  (``lock_id``; on AIE2P a core's own tile is its "east" memory). Acquire greater or equal is the lock instruction with a
  negated value.
- Computed values (``Let``: ``OPERATIONS``) are ``uint32_t``, so that they wrap around; a signed operation casts its
  operands. Loop counters are ``int32_t``.
- A core with ``Core.compact`` is compiled for size (``minsize``: among others its loops keep their headers in one
  place).
- The file includes nothing: the lock instructions are Peano's builtins, and ``aie2pintrin.h`` alone takes over a second
  to compile.

Anything else in a body raises ``NotImplementedError``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd, lcm

from . import model as M

LOCKS = 16  # (a core tile's)
SOUTH, WEST, NORTH, OWN = (LOCKS * i for i in range(4))
FIRST_CORE_ROW = 2
OPERATIONS = {  # -> (its operands' type, its C++ expression of them)
    "add": ("u32", "{} + {}"), "sub": ("u32", "{} - {}"), "mul": ("u32", "{} * {}"), "and": ("u32", "{} & {}"),
    "eq": ("u32", "{} == {}"), "ne": ("u32", "{} != {}"), "select": ("u32", "{} ? {} : {}"),
    "lt": ("i32", "{} < {}"), "le": ("i32", "{} <= {}"), "gt": ("i32", "{} > {}"), "ge": ("i32", "{} >= {}"),
    "max": ("i32", "{0} > {1} ? {0} : {1}"), "min": ("i32", "{0} < {1} ? {0} : {1}"), "shr": ("i32", "{} >> {}")}
_LOCK_CALLS = {"acquire": "acquire", "acquire_eq": "acquire_equal", "release": "release"}
_HEAD = """\
// The control code of the cores (artlite/array/cores.py): per function its cores; b0, b1, ... are the buffers that each
// core's linker script places; e0, e1, ... the current buffers of the FIFO ends that a loop moves on, x0, x1, ... what
// takes an end of two buffers to its other one.
using int32_t = __INT32_TYPE__;
using uint32_t = __UINT32_TYPE__;
using uintptr_t = __UINTPTR_TYPE__;
#define INLINE [[gnu::always_inline]] inline
#define BRANCH_LOOP _Pragma("clang loop hint(enable-aie-hardware-loops, 0)")
INLINE void acquire(int32_t lock, int32_t n) { __builtin_aie2p_acquire(lock, -n); }
INLINE void acquire_equal(int32_t lock, int32_t n) { __builtin_aie2p_acquire(lock, n); }
INLINE void release(int32_t lock, int32_t n) { __builtin_aie2p_release(lock, n); }
INLINE int32_t *other(int32_t *p, int32_t const *x) { return (int32_t *)(uintptr_t(p) ^ uintptr_t(x)); }
"""


@dataclass
class Program:
    """The cores' C++ file and where each core is in it."""

    text: str
    function: dict[tuple[str, M.Tile], str]  # (device, tile) -> its core's C++ function
    symbols: dict[tuple[str, M.Tile], dict[str, str]]  # (device, tile) -> {extern symbol of the function: buffer name}
    turns: dict[tuple[str, M.Tile], dict[str, tuple[str, str]]]  # -> {extern symbol: the two of ``symbols`` whose
    # addresses' exclusive or is its address}


def lock_id(tile: M.Tile, lock: M.Lock) -> int:
    """The id by which the core ``tile`` names ``lock``."""
    (col, row), (lcol, lrow) = tile, lock.tile
    if lock.id is None or not 0 <= lock.id < LOCKS:
        raise NotImplementedError(f"lock {lock.name}: id {lock.id}")
    if (lcol, lrow) == (col, row):
        base = OWN
    elif (lcol, lrow) == (col, row - 1) and lrow >= FIRST_CORE_ROW:
        base = SOUTH
    elif (lcol, lrow) == (col - 1, row):
        base = WEST
    elif (lcol, lrow) == (col, row + 1):
        base = NORTH
    else:
        raise NotImplementedError(f"lock {lock.name} of tile {lock.tile}: not reachable from the core {tile}")
    return base + lock.id


def _passes(s: M.For | M.Forever) -> int | None:
    """How often the loop runs (None: known only at run time, or for ever)."""
    if isinstance(s, M.Forever):
        return None
    if isinstance(s.step, int) and s.step <= 0:
        raise NotImplementedError(f"a loop with step {s.step}")
    if not (isinstance(s.start, int) and isinstance(s.stop, int) and isinstance(s.step, int)):
        return None
    return len(range(s.start, s.stop, s.step))


def _reads(body: list[M.Statement], value: str) -> bool:
    """Whether a statement of ``body`` has ``value`` as an operand."""
    for s in M.statements(body):
        operands: Sequence[int | str] = ()
        if isinstance(s, M.Call | M.Let):
            operands = s.args
        elif isinstance(s, M.For):
            operands = s.start, s.stop, s.step
        elif isinstance(s, M.If):
            operands = s.cond,
        if value in operands:
            return True
    return False


def _simplified(body: list[M.Statement]) -> list[M.Statement]:
    """``body`` without what costs code for nothing. Loops: those of no pass are left out; one whose counter nothing
    reads and whose whole body is such a loop too becomes one with it, and an endless loop is not repeated by a loop
    that is its whole body. Loads: before the releases in front of them, so that a loop's count is there when its test
    needs it."""
    out: list[M.Statement] = []
    for s in body:
        at = len(out)
        if isinstance(s, M.If):
            s = M.If(s.cond, _simplified(s.then), _simplified(s.orelse))
        elif isinstance(s, M.Forever):
            s = M.Forever(_simplified(s.body))
            if (inner := _repeated(s)) is not None:
                s = M.Forever(inner.body)
        elif isinstance(s, M.For):
            n = _passes(s)
            if n == 0:
                continue
            s = M.For(s.var, s.start, s.stop, s.step, _simplified(s.body))
            if n is not None and (inner := _repeated(s)) is not None and not _reads(s.body, s.var):
                total = n * (_passes(inner) or 0)
                if total < 1 << 31:  # (an int32_t counts them)
                    s = M.For(s.var, 0, total, 1, inner.body)
        elif isinstance(s, M.Let) and s.op == "load":
            while at and isinstance(out[at - 1], M.Release):
                at -= 1
        out.insert(at, s)
    return out


def _repeated(s: M.For | M.Forever) -> M.For | None:
    """The loop that is all of the body of ``s``, if its count is constant and nothing reads its counter."""
    if len(s.body) == 1 and isinstance(t := s.body[0], M.For) and _passes(t) is not None and not _reads(
            t.body, t.var):
        return t
    return None


class _Core:
    """The C++ body of one core, with its buffers' role names."""

    def __init__(self, device: M.Device, core: M.Core, *, ports: dict[str, M.Port], locks: dict[str, M.Lock],
                 buffers: dict[str, M.Buffer]) -> None:
        self.device, self.tile, self.compact = device, core.tile, core.compact
        self.ports, self.locks, self.buffers = ports, locks, buffers
        self.roles: dict[str, str] = {}  # buffer name -> its symbol in this function
        self.at: Counter[str] = Counter()  # FIFO end -> how many buffers on it is from its first, or from its variable
        self.variables: dict[str, list[str]] = {}  # end -> its current buffer's variable; more than two buffers: and the
        # next ones'
        self.turns: dict[str, tuple[str, str]] = {}  # an end of two buffers' symbol (``Program.turns``)
        self.declarations: list[str] = []  # (the variables', at the function's start)
        self.calls: set[str] = set()
        self.lines: list[str] = []
        self.values: dict[str, tuple[str, str]] = {}  # "%name" -> (C++ expression, "u32" | "i32" | "ptr")
        self.objects: dict[str, M.MemType] = {}  # "%name" -> the type of the object it points to
        self.counts = {"v": 0, "i": 0}
        body = _simplified(core.body)
        self.used = {a for s in M.statements(body) if isinstance(s, M.Call) for a in s.args}
        self.carries: dict[int, list[str]] = {}  # (by a loop's or branch's id)
        self.moving = {*self.carried(body)}
        self.block(body, 1, Counter())

    def role(self, buffer: str) -> str:
        if buffer not in self.buffers:
            raise ValueError(f"core {self.tile} of {self.device.name}: no buffer {buffer}")
        return self.roles.setdefault(buffer, f"b{len(self.roles)}")

    def lock(self, name: str) -> int:
        return lock_id(self.tile, self.locks[name])

    # --- the ends' buffers in turn

    def ring(self, end: str) -> int:
        return len(self.ports[end].buffers)

    def turned(self, body: list[M.Statement]) -> dict[str, int | None]:
        """FIFO end -> how many buffers on ``body`` leaves it (0: at the one it found; None: known only at run time)."""
        out: dict[str, int | None] = {}

        def turn(end: str, n: int | None) -> None:
            before = out.get(end, 0)
            out[end] = None if n is None or before is None else (before + n) % self.ring(end)

        for s in body:
            if isinstance(s, M.Release):
                turn(s.end, s.count)
            elif isinstance(s, M.For):
                n = _passes(s)
                for end, r in self.turned(s.body).items():
                    turn(end, 0 if r == 0 else None if n is None or r is None else n * r)
            elif isinstance(s, M.If):
                then, orelse = self.turned(s.then), self.turned(s.orelse)
                for end in then | orelse:
                    turn(end, r if (r := then.get(end, 0)) == orelse.get(end, 0) else None)
        return out

    def idle(self, s: M.For | M.Forever, end: str) -> bool:
        """Whether no call gets an object of ``end`` that a pass of ``s`` takes."""
        return not any(x.end == end and not self.used.isdisjoint(x.objects)
                       for x in M.statements(s.body) if isinstance(x, M.Acquire))

    def copies(self, s: M.For | M.Forever) -> int:
        """How often ``s``'s body is written in a pass of the C++ loop: as often as its ends need to be back at their
        buffers, if ``s`` is an innermost loop with a constant count that is a multiple of it, else once."""
        n = _passes(s)
        if n is None or any(isinstance(x, M.For | M.Forever | M.If) for x in s.body):
            return 1
        period = lcm(*(self.ring(end) // gcd(self.ring(end), r) for end, r in self.turned(s.body).items()
                       if r is not None and r != 0 and not self.idle(s, end)))
        return period if n % period == 0 else 1

    def carried(self, body: list[M.Statement]) -> list[str]:
        """The FIFO ends that are variables for the loops and branches of ``body`` (each one's: ``carries``): a pass of the
        C++ loop may leave them at another buffer than it found, or a branch's sides at different ones. Such a statement
        finds the variables at the ends' buffers and leaves them so (``settle``), and so does every one around it. Not for
        an end whose objects no call in a loop of a constant count gets: what matters is only where the loop leaves it.
        In order of appearance, so that cores that differ in their ends' names only have the same text."""
        out: list[str] = []
        for s in body:
            if isinstance(s, M.If):
                then, orelse = self.turned(s.then), self.turned(s.orelse)
                ends = [end for end in then | orelse if then.get(end, 0) != orelse.get(end, 0)]
                ends += self.carried([*s.then, *s.orelse])
            elif isinstance(s, M.For | M.Forever):
                n, ends = _passes(s), self.carried(s.body)
                if n != 1 and self.copies(s) == 1:
                    ends += [end for end, r in self.turned(s.body).items()
                             if r != 0 and (n is None or not self.idle(s, end))]
            else:
                continue
            self.carries[id(s)] = list(dict.fromkeys(ends))
            out += self.carries[id(s)]
        return out

    def variable(self, end: str) -> list[str]:
        """``variables`` of the end, declared at the function's start."""
        if end not in self.variables:
            i, symbols = len(self.variables), [self.role(b) for b in self.ports[end].buffers]
            names = [f"e{i}"]
            if len(symbols) == 2:
                x = f"x{len(self.turns)}"
                self.turns[x] = symbols[0], symbols[1]
                names.append(f"other(e{i}, {x})")
                self.declarations.append(f"int32_t *e{i} = {symbols[0]};  // {x}: to {symbols[1]} and back")
            else:
                names += [f"e{i}_{k}" for k in range(1, len(symbols))]
                self.declarations.append("int32_t " + ", ".join(f"*{v} = {b}" for v, b in zip(names, symbols)) + ";")
            self.variables[end] = names
        return self.variables[end]

    def current(self, end: str, i: int) -> str:
        """The buffer of the end's object ``i`` from now, as a C++ expression."""
        k = (self.at[end] + i) % self.ring(end)
        return self.variable(end)[k] if end in self.moving else self.role(self.ports[end].buffers[k])

    def settle(self, ends: list[str], pad: str) -> None:
        """Moves the variables of ``ends`` on to where the ends are."""
        for end in ends:
            n = self.at[end] % self.ring(end)
            self.at[end] = 0
            if not n:
                continue
            names = self.variable(end)
            if len(names) == 2:
                self.lines.append(f"{pad}{names[0]} = {names[1]};")
            else:
                kept = " ".join(f"int32_t *const t{i} = {v};" for i, v in enumerate(names[:n]))
                moves = " ".join(f"{a} = {b};" for a, b in zip(names, [*names[n:], *(f"t{i}" for i in range(n))]))
                self.lines.append(f"{pad}{{ {kept} {moves} }}")

    # --- values

    def value(self, v: int | str, want: str) -> str:
        """``v`` as a C++ expression of the kind ``want`` ("u32", "i32" or "ptr")."""
        if isinstance(v, int):
            if want == "ptr" or not -(1 << 31) <= v < 1 << 32:
                raise NotImplementedError(f"the constant {v} as a {want}")
            return f"{v & 0xFFFFFFFF}u" if want == "u32" else str((v + (1 << 31)) % (1 << 32) - (1 << 31))
        if v.startswith("@"):
            if want != "ptr":
                raise NotImplementedError(f"the buffer {v} as a {want}")
            return self.role(v[1:])
        expr, kind = self.values[v]
        if kind == want:
            return expr
        if "ptr" in (kind, want):
            raise NotImplementedError(f"{v} is a {kind}, used as a {want}")
        return f"{'int32_t' if want == 'i32' else 'uint32_t'}({expr})"

    def define(self, var: str, kind: str, prefix: str = "v") -> str:
        name = f"{prefix}{self.counts[prefix]}"
        self.counts[prefix] += 1
        self.values[var] = (name, kind)
        return name

    # --- statements

    def block(self, body: list[M.Statement], depth: int, held: Counter[str]) -> None:
        """``body``'s statements at indentation ``depth``; ``held``: the objects held per end, updated."""
        pad = "  " * depth
        for s in body:
            out = self.lines.append
            if isinstance(s, M.Call):
                out(f"{pad}{s.function}({self.arguments(s)});")
            elif isinstance(s, M.Acquire):
                self.acquire(s, pad, held)
            elif isinstance(s, M.Release):
                held[s.end] -= s.count
                out(f"{pad}release({self.lock(self.ports[s.end].release)}, {s.count});")
                self.at[s.end] += s.count
            elif isinstance(s, M.For | M.Forever):
                self.loop(s, depth, held)
            elif isinstance(s, M.If):
                self.branch(s, depth, held)
            elif isinstance(s, M.Let):
                expr = self.let(s)
                out(f"{pad}uint32_t const {self.define(s.var, 'u32')} = {expr};")
            elif isinstance(s, M.UseLock):
                call = _LOCK_CALLS.get(s.action)
                if call is None or not isinstance(s.value, int):
                    raise NotImplementedError(f"lock action {s.action} with value {s.value}")
                out(f"{pad}{call}({self.lock(s.lock)}, {s.value});")
            else:
                raise NotImplementedError(f"statement {type(s).__name__} in a core's body")

    def once(self, body: list[M.Statement], depth: int, held: Counter[str]) -> None:
        """A loop's body: it leaves held what it found."""
        inner = Counter(held)
        self.block(body, depth, inner)
        if inner != held:
            raise ValueError(f"core {self.tile}: a loop whose passes leave other objects held than they find")

    def acquire(self, s: M.Acquire, pad: str, held: Counter[str]) -> None:
        port = self.ports[s.end]
        if len(s.objects) > len(port.buffers):
            raise ValueError(f"{len(s.objects)} objects of {s.end}, which has {len(port.buffers)}")
        for b in port.buffers:  # (used or not: ``coredump`` names a core's memory by its symbols)
            self.role(b)
        if n := len(s.objects) - held[s.end]:  # (0 would wait for a lock at 0)
            self.lines.append(f"{pad}acquire({self.lock(port.acquire)}, {n});")
        held[s.end] = len(s.objects)
        for i, name in enumerate(s.objects):
            if name not in self.used:
                continue
            self.objects[name] = self.buffers[port.buffers[0]].type
            buffer = self.current(s.end, i)
            if s.end in self.moving:  # (the variable may move on while the object is held)
                self.lines.append(f"{pad}int32_t *const {self.define(name, 'ptr')} = {buffer};")
            else:
                self.values[name] = (buffer, "ptr")

    def loop(self, s: M.For | M.Forever, depth: int, held: Counter[str]) -> None:
        pad, n, copies = "  " * depth, _passes(s), self.copies(s)
        if isinstance(s, M.For) and n == copies:  # (its passes one after another)
            assert isinstance(s.start, int) and isinstance(s.step, int)
            for k in range(n):
                self.values[s.var] = (str(s.start + k * s.step), "i32")
                self.once(s.body, depth, held)
            return
        carried = self.carries[id(s)]
        self.settle(carried, pad)
        head, counters = "for (;;)", [""]  # (the counter in each copy of the body)
        if isinstance(s, M.For):
            i = self.define(s.var, "i32", "i")
            start, stop, step, counters = s.start, s.stop, s.step, [i] * copies
            if n is not None and not _reads(s.body, s.var):  # (by 1: Peano's test is an instruction shorter than by 2)
                start, stop, step = 0, n // copies, 1
            elif copies > 1:
                assert isinstance(step, int)
                counters = [f"({i} + {k * step})" if k else i for k in range(copies)]
                step *= copies
            first, end = self.value(start, "i32"), self.value(stop, "i32")
            advance = f"++{i}" if step == 1 else f"{i} += {self.value(step, 'i32')}"
            head = f"for (int32_t {i} = {first}; {i} < {end}; {advance})"
        if _branch(s):
            self.lines.append(f"{pad}BRANCH_LOOP")
        self.lines.append(f"{pad}{head} {{")
        at = Counter(self.at)
        for counter in counters:
            if isinstance(s, M.For):
                self.values[s.var] = (counter, "i32")
            self.once(s.body, depth + 1, held)
        self.settle(carried, pad + "  ")
        self.lines.append(f"{pad}}}")
        for fifo, r in self.turned(s.body).items():
            if fifo not in carried:
                self.at[fifo] = at[fifo] + (n or 0) * (r or 0)

    def branch(self, s: M.If, depth: int, held: Counter[str]) -> None:
        pad, carried = "  " * depth, self.carries[id(s)]
        self.settle(carried, pad)
        self.lines.append(f"{pad}if ({self.value(s.cond, 'u32')}) {{")
        at, then, orelse = Counter(self.at), Counter(held), Counter(held)
        self.block(s.then, depth + 1, then)
        self.settle(carried, pad + "  ")
        if s.orelse:
            self.at = at
            self.lines.append(f"{pad}}} else {{")
            self.block(s.orelse, depth + 1, orelse)
            self.settle(carried, pad + "  ")
        self.lines.append(f"{pad}}}")
        if then != orelse:
            raise ValueError(f"core {self.tile}: a branch that leaves other objects held than its other side")
        held.clear()
        held.update(then)

    def let(self, s: M.Let) -> str:
        if s.op == "load":
            buffer, index = s.args
            if not (isinstance(buffer, str) and buffer.startswith("@") and isinstance(index, int)):
                raise NotImplementedError(f"load of {buffer}[{index}]")
            name = buffer[1:]
            symbol = self.role(name)
            if self.buffers[name].type.item_bytes != 4:
                raise NotImplementedError(f"load from {buffer}: its elements are not 32 bits")
            return f"{symbol}[{index}]"
        want, expression = OPERATIONS[s.op]
        return expression.format(*(self.value(v, want) for v in s.args))

    def arguments(self, s: M.Call) -> str:
        types = self.device.functions.get(s.function)
        if types is None or len(types) != len(s.args):
            raise ValueError(f"call of {s.function} with {len(s.args)} arguments, declared: {types}")
        self.calls.add(s.function)
        text = ", ".join(self.value(a, "ptr" if isinstance(t, M.MemType) else "i32") for a, t in zip(s.args, types))
        for i, (a, t) in enumerate(zip(s.args, types)):
            if not isinstance(a, str):
                continue
            given = self.buffers[a[1:]].type if a.startswith("@") else self.objects.get(a)
            if given is not None and isinstance(t, M.MemType) and (given.dtype, given.elements) != (t.dtype, t.elements):
                raise ValueError(f"core {self.tile}: argument {i} of {s.function} is a {t}, given a {given}")
        return text


def _branch(s: M.For | M.Forever) -> bool:
    """Whether the loop asks for no hardware loop (module docstring)."""
    if s.body and isinstance(s.body[-1], M.For | M.Forever) and _branch(s.body[-1]):
        return True
    return isinstance(s, M.For) and not any(isinstance(x, M.Call) for x in M.statements(s.body))


def _declaration(name: str, types: list[M.MemType | str]) -> str:
    if other := [t for t in types if not isinstance(t, M.MemType) and t != "i32"]:
        raise NotImplementedError(f"kernel {name} with an argument of type {other[0]}")
    return f"void {name}({', '.join('void *' if isinstance(t, M.MemType) else 'int32_t' for t in types)});"


def source(module: M.Module) -> Program:
    """The C++ file of the control code of every core of ``module``."""
    functions: dict[tuple[bool, str], str] = {}  # (compact, body) of a function -> its name
    users: dict[str, list[str]] = {}  # function -> its cores, for the comment
    declarations: dict[str, str] = {}
    program = Program("", {}, {}, {})
    for device in module.devices:
        prefix = "" if device.name == "main" else f"{device.name}_"
        ports = {p.name: p for p in device.ports}
        if len(ports) != len(device.ports):
            raise ValueError(f"device {device.name}: two ports of one name")
        locks, buffers = {k.name: k for k in device.locks}, {b.name: b for b in device.buffers}
        for core in device.cores:
            c = _Core(device, core, ports=ports, locks=locks, buffers=buffers)
            for k in c.calls:
                d = _declaration(k, device.functions[k])
                if declarations.setdefault(k, d) != d:
                    raise NotImplementedError(f"kernel {k} with two signatures")
            at = (device.name, core.tile)
            col, row = core.tile
            text = "\n".join([*(f"  {d}" for d in c.declarations), *c.lines])
            name = program.function[at] = functions.setdefault((c.compact, text), f"{prefix}core_{col}_{row}")
            users.setdefault(name, []).append(f"{device.name} ({col}, {row})")
            program.symbols[at] = {s: b for b, s in c.roles.items()}
            program.turns[at] = c.turns

    out = [_HEAD, 'extern "C" {', *(declarations[k] for k in sorted(declarations))]
    for kind, tables in (("b", program.symbols), ("x", program.turns)):
        if most := max(map(len, tables.values()), default=0):
            out.append(f"extern int32_t {', '.join(f'{kind}{i}[]' for i in range(most))};")
    for (compact, text), name in functions.items():
        cores = users[name] if len(users[name]) <= 4 else [*users[name][:3], f"... {len(users[name])} cores"]
        out += ["", f"// {', '.join(cores)}", f"{'[[clang::minsize]] ' * compact}void {name}() {{", text, "}"]
    program.text = "\n".join([*out, "}", ""])
    return program
