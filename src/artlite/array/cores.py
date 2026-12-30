"""The control code of a design's cores as one C++ file (Peano's clang++ compiles it once, lld links it per core).

Input: a lowered module (``lower``): every core's structured body (``For``, ``Forever``, ``If``, ``Call``, ``Acquire``,
``Release``, ``Let``, ``UseLock``; parameter reads are loads), its device's ports (a FIFO end's buffers in turn and the
locks it takes and gives), its locks (with ids) and the kernels' argument types. Addresses are not needed: a buffer is an
extern symbol named after its role in the function (``b0``, ``b1``, ... in order of first use), which each core's linker
script places (``link.script``).

Choices:

- Cores whose code is the same text (same statements, lock ids as the core sees them, kernels and constants; only their
  buffers' names differ) share one function, named after its first core: ``core_<column>_<row>`` in a design of one
  device, ``<device>_core_<column>_<row>`` in a fused one (the page linker tells control code from kernels by this name).
- ``Acquire``: the end's acquire lock (greater or equal: the objects the core does not hold yet) and the end's current
  buffers. ``Release``: its release lock, then the end's buffers rotate by as many. An end with one buffer is that buffer.
- A lock id in core code is 0-15 for a lock of the south neighbour, 16-31 west, 32-47 north, 48-63 the core's own
  (``lock_id``; on AIE2P a core's own tile is its "east" memory). Acquire greater or equal is the lock instruction with a
  negated value, which Peano's ``acquire_greater_equal`` does.
- Computed values (``Let``: ``OPERATIONS``) are ``uint32_t``, so that they wrap around; a signed operation casts its
  operands. Loop counters are ``int32_t``.
- Hardware loops, loop by loop: a loop without calls (a FIFO's skip loop: acquire, release) could be a zero-overhead
  loop, which is padded with full bundles (112-240 B more per function) to save a few cycles of a wait for an object. It
  is a branch loop (``BRANCH_LOOP``, a hint of Peano's) unless the design asks for the other (``For.hardware``). A loop
  that ends with such a loop has the hint too: LLVM's CodeGenPrepare merges their two latches into one branch, which
  keeps only the outer loop's hints. No compiler flag for this: an explicit one takes precedence over every hint.
- Unrolling, loop by loop: a FIFO end with several buffers rotates at every release. An innermost loop of a constant
  count that leaves an end at another buffer than it found is unrolled by the ends' period where the count allows it
  (``_Core.period``): then every buffer in it is a constant address. Rolled, the compiler carries all the rotating pointers
  through the loop and spills them around its calls (measured: 1% of a prefill's time). No other loop is unrolled
  (``link.compile_cores``), and a loop the design keeps rolled (``For.unroll`` False) has ``unroll(disable)``.

- A core with ``Core.compact`` is compiled for size (``minsize``: among others its loops keep their headers in one place).

Anything else in a body raises ``NotImplementedError``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import gcd, lcm

from . import model as M

LOCKS = 16  # (a core tile's)
SOUTH, WEST, NORTH, OWN = (LOCKS * i for i in range(4))
FIRST_CORE_ROW = 2
_LOCK_CALLS = {"acquire": "acquire_greater_equal", "acquire_eq": "acquire_equal", "release": "release"}
OPERATIONS = {  # -> (its operands' type, its C++ expression of them)
    "add": ("u32", "{} + {}"), "sub": ("u32", "{} - {}"), "mul": ("u32", "{} * {}"), "and": ("u32", "{} & {}"),
    "eq": ("u32", "{} == {}"), "ne": ("u32", "{} != {}"), "select": ("u32", "{} ? {} : {}"),
    "lt": ("i32", "{} < {}"), "le": ("i32", "{} <= {}"), "gt": ("i32", "{} > {}"), "ge": ("i32", "{} >= {}"),
    "max": ("i32", "{0} > {1} ? {0} : {1}"), "min": ("i32", "{0} < {1} ? {0} : {1}"), "shr": ("i32", "{} >> {}")}


@dataclass
class Program:
    """The cores' C++ file and where each core is in it."""

    text: str
    function: dict[tuple[str, M.Tile], str]  # (device, tile) -> its core's C++ function
    symbols: dict[tuple[str, M.Tile], dict[str, str]]  # (device, tile) -> {extern symbol of the function: buffer name}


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


class _Core:
    """The C++ body of one core, with its buffers' role names."""

    def __init__(self, device: M.Device, core: M.Core, *, ports: dict[str, M.Port], locks: dict[str, M.Lock],
                 buffers: dict[str, M.Buffer]) -> None:
        self.device, self.tile, self.compact = device, core.tile, core.compact
        self.ports, self.locks, self.buffers = ports, locks, buffers
        self.roles: dict[str, str] = {}  # buffer name -> its symbol in this function
        self.ends: dict[str, list[str]] = {}  # end name -> its current buffer and the next ones: variables, or a symbol
        self.declarations: list[str] = []  # (the ends' variables, at the function's start)
        self.calls: set[str] = set()
        self.lines: list[str] = []
        self.values: dict[str, tuple[str, str]] = {}  # "%name" -> (C++ expression, "u32" | "i32" | "ptr")
        self.objects: dict[str, M.MemType] = {}  # "%name" -> the type of the object it points to
        self.counts = {"v": 0, "i": 0}
        self.body(core.body, 1, Counter())

    def role(self, buffer: str) -> str:
        if buffer not in self.buffers:
            raise ValueError(f"core {self.tile} of {self.device.name}: no buffer {buffer}")
        name = self.roles.get(buffer)
        if name is None:
            name = self.roles[buffer] = f"b{len(self.roles)}"
        return name

    def lock(self, name: str) -> int:
        return lock_id(self.tile, self.locks[name])

    def end(self, name: str) -> tuple[M.Port, list[str]]:
        """(the port of the FIFO end ``name``, its ``ends`` entry)."""
        port = self.ports[name]
        current = self.ends.get(name)
        if current is None:
            current = symbols = [self.role(b) for b in port.buffers]
            if len(symbols) > 1:
                var = f"e{len(self.ends)}"
                current = [var, *(f"{var}_{i}" for i in range(1, len(symbols)))]
                self.declarations.append("int32_t " + ", ".join(f"*{v} = {s}" for v, s in zip(current, symbols)) + ";"
                                         f"  // takes lock {self.lock(port.acquire)}, gives {self.lock(port.release)}")
            self.ends[name] = current
        return port, current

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

    def body(self, body: list[M.Statement], depth: int, held: Counter[str]) -> None:
        """``body``'s statements at indentation ``depth``; ``held``: the objects held per end, updated."""
        pad = "  " * depth
        for s in body:
            out = self.lines.append
            if isinstance(s, M.Call):
                out(f"{pad}{s.function}({self.arguments(s)});")
            elif isinstance(s, M.Acquire):
                port, current = self.end(s.end)
                if len(s.objects) > len(port.buffers):
                    raise ValueError(f"{len(s.objects)} objects of {s.end}, which has {len(port.buffers)}")
                out(f"{pad}acquire_greater_equal({self.lock(port.acquire)}, {len(s.objects) - held[s.end]});")
                held[s.end] = len(s.objects)
                for name, var in zip(s.objects, current):
                    self.objects[name] = self.buffers[port.buffers[0]].type
                    if len(port.buffers) == 1:
                        self.values[name] = (var, "ptr")
                    else:
                        out(f"{pad}int32_t *const {self.define(name, 'ptr')} = {var};")
            elif isinstance(s, M.Release):
                held[s.end] -= s.count
                port, current = self.end(s.end)
                out(f"{pad}release({self.lock(port.release)}, {s.count});")
                n = s.count % len(current)
                if n:
                    kept = " ".join(f"int32_t *const t{i} = {v};" for i, v in enumerate(current[:n]))
                    moves = " ".join(f"{a} = {b};" for a, b in zip(current, [*current[n:], *(f"t{i}" for i in range(n))]))
                    out(f"{pad}{{ {kept} {moves} }}")
            elif isinstance(s, M.For):
                if isinstance(s.step, int) and s.step <= 0:
                    raise NotImplementedError(f"a loop with step {s.step}")
                start, stop, step = (self.value(v, "i32") for v in (s.start, s.stop, s.step))
                i = self.define(s.var, "i32", "i")
                if not s.unroll:
                    out(f"{pad}#pragma clang loop unroll(disable)")
                elif (n := self.period(s)) > 1:
                    out(f"{pad}#pragma clang loop unroll_count({n})")
                advance = f"++{i}" if s.step == 1 else f"{i} += {step}"
                if _branch(s):
                    out(f"{pad}BRANCH_LOOP")
                out(f"{pad}for (int32_t {i} = {start}; {i} < {stop}; {advance}) {{")
                self.loop(s.body, depth, held)
                out(f"{pad}}}")
            elif isinstance(s, M.Forever):
                if _branch(s):
                    out(f"{pad}BRANCH_LOOP")
                out(f"{pad}for (;;) {{")
                self.loop(s.body, depth, held)
                out(f"{pad}}}")
            elif isinstance(s, M.If):
                out(f"{pad}if ({self.value(s.cond, 'u32')}) {{")
                then, orelse = Counter(held), Counter(held)
                self.body(s.then, depth + 1, then)
                if s.orelse:
                    self.lines.append(f"{pad}}} else {{")
                    self.body(s.orelse, depth + 1, orelse)
                self.lines.append(f"{pad}}}")
                if then != orelse:
                    raise ValueError(f"core {self.tile}: a branch that leaves other objects held than its other side")
                held.clear()
                held.update(then)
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

    def loop(self, body: list[M.Statement], depth: int, held: Counter[str]) -> None:
        """A loop's body: it leaves held what it found."""
        inner = Counter(held)
        self.body(body, depth + 1, inner)
        if inner != held:
            raise ValueError(f"core {self.tile}: a loop whose passes leave other objects held than they find")

    def period(self, s: M.For) -> int:
        """After how many iterations of ``s`` its FIFO ends are back at their buffers, if ``s`` is an innermost loop with
        a constant count that is a multiple of it (else 1: not to be unrolled)."""
        if not (isinstance(s.start, int) and isinstance(s.stop, int) and isinstance(s.step, int)) or any(
                isinstance(x, M.For | M.Forever | M.If) for x in s.body):
            return 1
        released: Counter[str] = Counter()
        for x in s.body:
            if isinstance(x, M.Release):
                released[x.end] += x.count
        n = lcm(*(k // gcd(k, r) for end, r in released.items() for k in [len(self.ports[end].buffers)]))
        return n if len(range(s.start, s.stop, s.step)) % n == 0 else 1

    def let(self, s: M.Let) -> str:
        if s.op == "load":
            buffer, index = s.args
            if not (isinstance(buffer, str) and buffer.startswith("@") and isinstance(index, int)):
                raise NotImplementedError(f"load of {buffer}[{index}]")
            if self.buffers[buffer[1:]].type.item_bytes != 4:
                raise NotImplementedError(f"load from {buffer}: its elements are not 32 bits")
            return f"{self.role(buffer[1:])}[{index}]"
        want, expression = OPERATIONS[s.op]
        return expression.format(*(self.value(v, want) for v in s.args))

    def arguments(self, s: M.Call) -> str:
        types = self.device.functions.get(s.function)
        if types is None or len(types) != len(s.args):
            raise ValueError(f"call of {s.function} with {len(s.args)} arguments, declared: {types}")
        self.calls.add(s.function)
        text = ", ".join(self.value(a, "ptr" if isinstance(t, M.MemType) else "i32") for a, t in zip(s.args, types))
        for i, (a, t) in enumerate(zip(s.args, types)):
            given = None if not isinstance(a, str) else self.buffers[a[1:]].type if a.startswith("@") else self.objects.get(a)
            if given is not None and isinstance(t, M.MemType) and (given.dtype, given.elements) != (t.dtype, t.elements):
                raise ValueError(f"core {self.tile}: argument {i} of {s.function} is a {t}, given a {given}")
        return text


def _branch(s: M.For | M.Forever) -> bool:
    """Whether the loop asks for no hardware loop (module docstring)."""
    if s.body and isinstance(s.body[-1], M.For | M.Forever) and _branch(s.body[-1]):
        return True
    single = not any(isinstance(x, M.Call | M.For | M.Forever | M.If) for x in s.body)
    return isinstance(s, M.For) and single and not s.hardware


def _declaration(name: str, types: list[M.MemType | str]) -> str:
    if other := [t for t in types if not isinstance(t, M.MemType) and t != "i32"]:
        raise NotImplementedError(f"kernel {name} with an argument of type {other[0]}")
    return f"void {name}({', '.join('void *' if isinstance(t, M.MemType) else 'int32_t' for t in types)});"


def source(module: M.Module) -> Program:
    """The C++ file of the control code of every core of ``module``."""
    functions: dict[tuple[bool, str, str], int] = {}  # (compact, declarations, body) of a function -> its number
    names: list[str] = []
    compact: list[bool] = []
    bodies: list[str] = []
    users: list[list[str]] = []  # per function: its cores, for the comment
    declarations: dict[str, str] = {}
    function: dict[tuple[str, M.Tile], str] = {}
    symbols: dict[tuple[str, M.Tile], dict[str, str]] = {}
    most = 0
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
            key = (c.compact, "\n".join(f"  {d}" for d in c.declarations), "\n".join(c.lines))
            at = (device.name, core.tile)
            col, row = core.tile
            n = functions.setdefault(key, len(functions))
            if n == len(names):
                names.append(f"{prefix}core_{col}_{row}")
                bodies.append("\n".join(filter(None, key[1:])))
                compact.append(c.compact)
                users.append([])
            users[n].append(f"{device.name} ({col}, {row})")
            function[at] = names[n]
            symbols[at] = {s: b for b, s in c.roles.items()}
            most = max(most, len(c.roles))

    out = ["// The control code of the cores (artlite/array/cores.py): per function its cores; b0, b1, ... are the",
           "// buffers that each core's linker script places; e0, e1, ... the current (and next) buffers of its FIFO ends.",
           "#include <aie2pintrin.h>",
           "#include <stdint.h>",
           '#define BRANCH_LOOP _Pragma("clang loop hint(enable-aie-hardware-loops, 0)")',
           "",
           'extern "C" {',
           *(declarations[k] for k in sorted(declarations))]
    if most:
        out.append(f"extern int32_t {', '.join(f'b{i}[]' for i in range(most))};")
    for i, body in enumerate(bodies):
        cores = users[i] if len(users[i]) <= 4 else [*users[i][:3], f"... {len(users[i])} cores"]
        out += ["", f"// {', '.join(cores)}", f"{'[[clang::minsize]] ' * compact[i]}void {names[i]}() {{", body, "}"]
    out += ["}", ""]
    return Program("\n".join(out), function, symbols)
