"""Regenerate ``aie2p_isa.py``: the issue slot of each AIE2P assembly mnemonic and the register / memory ports that
ops of several slots share, from llvm-aie's TableGen sources at the commit of the installed llvm-aie wheel.

    python -m artlite.gen_isa_tables [--llvm-aie DIR] [--tblgen PATH] [--check]

Run it after a toolchain upgrade (skill ``update-deps``). It needs an llvm-aie checkout that has the wheel's commit
(default: ``llvm-aie`` next to Artlite; ``git fetch`` there when the commit is missing) and its ``llvm-tblgen``
(default: the checkout's ``build/bin``). The .td files are read from git at the wheel's commit, so the checkout's
HEAD and working tree do not matter. ``--check`` changes nothing and exits 1 when ``aie2p_isa.py`` is stale
(``tests/test_variant_search.py`` runs it when a checkout is there).

Per mnemonic (the first word of an AsmString, non-pseudo instructions with a slot): its slots, and the cycles it
occupies each port's unit (the InstrItinData stages of its itinerary, Reserved stages skipped). An instruction with
``ItineraryRegPairs`` has an itinerary per register class of its operands, and only those say which port it takes: its
base ``Itinerary`` is the union of them (``add.nc`` writes L_WM into an r register, P_WM into a pointer; the base lists
both). So a mnemonic's ports are what all its forms occupy (``PORT_MNEMONICS``) plus what an operand's register kind
adds (``PORT_OPERANDS``). Where forms with the same operand kinds differ (the blocking cascade reads), the smaller set
counts: the tables bound the II from below.
"""

import argparse
import io
import itertools
import re
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "aie2p_isa.py"
LLVM_AIE = ROOT.parents[2] / "llvm-aie"  # (the checkout next to Artlite's)

# The units that bound a loop beyond its per-slot counts: ops of several issue slots share them, or one op holds them
# for several cycles (short name: unit). Units of control registers, address generators and the like also span slots
# but do not bound kernel loops.
PORTS = {
    "rm": "L_RM_PORT",
    "wm": "L_WM_PORT",
    "qwa": "QEY_WA_L0_PORT",
    "qwb": "QEY_WB_L0_PORT",
    "qrs": "QEY_RS_L0_PORT",
    "dwm": "DM_WM_L0_PORT",
    "drm": "DM_RM_L0_PORT",
    "ada": "DM_ADA",
    "pws": "PART_WORD_STORE",
    "lck": "LCKREQ",
}
SLOTS = ("lda", "ldb", "st", "vec", "mv", "alu", "lng")


def clang_commit(clang: str | Path) -> str | None:
    """The llvm-aie commit a clang++ was built from (its --version), None when unknown."""
    try:
        result = subprocess.run([str(clang), "--version"], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"llvm-aie(?:\.git)?\s+([0-9a-f]{7,40})\)", result.stdout)
    return match.group(1) if match else None


def _sources(llvm_aie: Path, commit: str, directory: Path) -> Path:
    """Extract the .td files of commit into directory; the path of AIE2P.td."""
    process = subprocess.run(
        ["git", "-C", str(llvm_aie), "archive", "--format=tar", commit, "--",
         ":(glob)llvm/include/llvm/**/*.td", ":(glob)llvm/lib/Target/AIE/**/*.td"],
        capture_output=True, check=False,
    )
    if process.returncode:
        raise RuntimeError(f"git archive {commit} in {llvm_aie} failed (fetch the commit there?): "
                           f"{process.stderr.decode(errors='replace').strip()}")
    with tarfile.open(fileobj=io.BytesIO(process.stdout)) as archive:
        archive.extractall(directory, filter="data")
    return directory / "llvm/lib/Target/AIE/aie2p/AIE2P.td"


def _records(text: str) -> dict[str, dict[str, str]]:
    """The fields of each def of llvm-tblgen -print-records output (one-line values only)."""
    records: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    for line in text.splitlines():
        if line.startswith("def "):
            current = records.setdefault(line[4:].split(None, 1)[0], {})
        elif line == "}":
            current = None
        elif current is not None and line.startswith("  ") and line.endswith(";") and " = " in line:
            left, value = line[2:-1].split(" = ", 1)
            current[left.rsplit(None, 1)[-1]] = value
    return records


def _list(value: str) -> list[str]:
    return re.findall(r"\w+", value)


def register_kinds(records: dict[str, dict[str, str]], info: str) -> dict[str, frozenset[str]]:
    """The register kinds of each register class: the letters its members' assembly names start with (``eR``: r;
    ``mBMs``: bmll bmlh bmhl bmhh), from llvm-tblgen -gen-register-info output."""
    names = {name: fields["AsmName"].strip('"') for name, fields in records.items() if "AsmName" in fields}
    kinds = {}
    for cls, members in re.findall(r"// (\w+) Register Class\.\.\.\s*const MCPhysReg \w+\[\] = \{([^}]*)\}", info):
        found = [re.match(r"[a-z]+", names.get(member, "")) for member in re.findall(r"\w+::(\w+)", members)]
        kinds[cls] = frozenset(match.group() for match in found if match)
    return kinds


OTHER = "#"  # the kind of an operand that is no register: an immediate, an address


def literal_kind(operand: str) -> str:
    """The kind of an operand spelled out in an AsmString (``r28``: r; ``scd[r31++]``: itself), as measure_ii.slots has
    those of the assembly."""
    text = operand.replace(" ", "")
    register = re.fullmatch(r"([a-z]+)\d*", text)
    return register.group(1) if register else OTHER if text[:1] in "[#" else text


def forms(fields: dict[str, str], *, records: dict[str, dict[str, str]],
          kinds: dict[str, frozenset[str]]) -> Iterator[tuple[tuple[str, ...], str]]:
    """The (register kinds of the assembly operands, itinerary) pairs of an instruction."""
    asm = fields["AsmString"].strip('"').replace("\\t", " ").split(None, 1)
    declared = re.findall(r"(\w+):\$(\w+)", fields.get("OutOperandList", "") + " " + fields.get("InOperandList", ""))
    classes = {name: records.get(cls, {}).get("RegClass", cls) for cls, name in declared}
    variants = [
        (records[pair]["Itinerary"], [records[operand] for operand in _list(records[pair]["RegTypeList"])])
        for pair in _list(fields.get("ItineraryRegPairs", ""))
    ]
    for itinerary, conditions in variants or [(fields["Itinerary"], [])]:
        of = classes | {declared[int(cond["OperandIdx"])][1]: cond["RegClass"] for cond in conditions}
        operands = []
        for text in re.split(r",(?![^\[]*\])", asm[1]) if len(asm) > 1 else []:
            name = re.fullmatch(r"\$\{?(\w+)\}?", text.strip())
            operands.append(kinds.get(of.get(name.group(1), "")) or {OTHER} if name else {literal_kind(text)})
        yield from ((form, itinerary) for form in itertools.product(*operands))


def _common(counters: list[Counter[str]]) -> Counter[str]:
    first, *rest = counters
    for counter in rest:
        first = first & counter
    return +first


Tables = tuple[dict[str, list[str]], dict[str, Counter[str]], dict[tuple[str, int, str], set[str]]]


def tables(records: dict[str, dict[str, str]], kinds: dict[str, frozenset[str]]) -> Tables:
    """Per mnemonic its slots (sorted); per mnemonic (``mnemonic/slot`` for one of several slots) the cycles all its
    forms occupy each port (short names of PORTS); per (port, operand index, register kind) the mnemonics that also
    occupy the port when that operand is of that kind."""
    units_of = {unit: port for port, unit in PORTS.items()}
    stages = {}
    for name, fields in records.items():
        if "Units" in fields and "Cycles" in fields and "Kind" in fields:
            reserved = fields["Kind"].strip() == "1"  # (ReservationKinds: 0 Required, 1 Reserved)
            stages[name] = (_list(fields["Units"]), int(fields["Cycles"]), reserved)
    busy: dict[str, Counter[str]] = {}  # itinerary -> port -> cycles
    for fields in records.values():
        if "TheClass" in fields and "Stages" in fields and fields["TheClass"] not in busy:
            busy[fields["TheClass"]] = Counter()
            for stage in _list(fields["Stages"]):
                units, cycles, reserved = stages.get(stage, ([], 0, True))
                for unit in units if not reserved else []:
                    if unit in units_of:
                        busy[fields["TheClass"]][units_of[unit]] += max(cycles, 1)
    slots: dict[str, set[str]] = {}
    found: dict[tuple[str, str], dict[tuple[str, ...], list[Counter[str]]]] = {}  # (mnemonic, slot) -> form -> ports
    for fields in records.values():
        asm = fields.get("AsmString", '""').strip('"').replace("\\t", " ").split()
        slot = fields.get("Slot", "").removesuffix("_slot")
        if not asm or fields.get("isPseudo") == "1" or slot in ("", "?", "nop") or "Itinerary" not in fields:
            continue
        if asm[0].startswith("nop"):
            continue  # (not counted)
        slots.setdefault(asm[0], set()).add(slot)
        for form, itinerary in forms(fields, records=records, kinds=kinds):
            found.setdefault((asm[0], slot), {}).setdefault(form, []).append(busy.get(itinerary, Counter()))
    unknown = {slot for of in slots.values() for slot in of} - set(SLOTS)
    if unknown:
        raise RuntimeError(f"unknown issue slots {sorted(unknown)}: update SLOTS")
    ports: dict[str, Counter[str]] = {}
    operands: dict[tuple[str, int, str], set[str]] = {}
    for (mnemonic, slot), by_form in found.items():
        name = mnemonic if len(slots[mnemonic]) == 1 else f"{mnemonic}/{slot}"
        left = {form: _common(counters) for form, counters in by_form.items()}
        ports[name] = _common(list(left.values()))
        left = {form: counter - ports[name] for form, counter in left.items()}
        for index in range(max(map(len, left))):
            for kind in sorted({form[index] for form in left if index < len(form)}):
                of = [form for form in left if index < len(form) and form[index] == kind]
                added = _common([left[form] for form in of])
                for port, cycles in added.items():
                    if kind == OTHER or cycles > 1:
                        raise RuntimeError(f"{name}: operand {index} ({kind}) adds {cycles} cycles of {port}: "
                                           "PORT_OPERANDS cannot say that")
                    operands.setdefault((port, index, kind), set()).add(name)
                for form in of:
                    left[form] = left[form] - added
        rest = {form: dict(counter) for form, counter in left.items() if counter}
        if rest:
            raise RuntimeError(f"{name}: the ports of {rest} do not follow from one operand each")
    return {mnemonic: sorted(of, key=SLOTS.index) for mnemonic, of in slots.items()}, ports, operands


def _wrapped(words: list[str]) -> list[str]:
    """Python string literals of the words, space-separated, indented 8 columns, at most 120 columns per line."""
    indent, lines, line = " " * 8, [], ""
    for word in words:
        if line and len(indent) + len(line) + len(word) + 4 > 120:
            lines.append(line)
            line = ""
        line += word + " "
    lines.append(line.rstrip())
    return [f'{indent}"{text}"' for text in lines]


def render(commit: str, slots: dict[str, list[str]], ports: dict[str, Counter[str]],
           operands: dict[tuple[str, int, str], set[str]]) -> str:
    out = [
        f'"""AIE2P issue slots and shared ports per assembly mnemonic, from llvm-aie {commit[:12]}.',
        "",
        "Generated by ``python -m artlite.gen_isa_tables`` (run it after a toolchain upgrade); do not edit.",
        '"""',
        "",
        "# The issue slot of each mnemonic of one slot (a lng op takes the alu and the mv slot of its bundle).",
        "SLOT_MNEMONICS = {",
    ]
    for slot in SLOTS:
        words = sorted(mnemonic for mnemonic, found in slots.items() if found == [slot])
        out += [f'    "{slot}": (', *_wrapped(words), "    ),"]
    out += [
        "}",
        "",
        "# Mnemonics of several slots: the operands tell them apart (measure_ii.slot_of).",
        "SHARED_MNEMONICS = {",
        *(f'    "{mnemonic}": "{" ".join(found)}",' for mnemonic, found in sorted(slots.items()) if len(found) > 1),
        "}",
        "",
        "# Register-file and memory ports that bound a loop beyond its slots (short name: llvm-aie FuncUnit): a loop's",
        "# II is at least the cycles its ops occupy each.",
        "PORT_UNITS = {",
        *(f'    "{port}": "{unit}",' for port, unit in PORTS.items()),
        "}",
        "# The mnemonics that occupy a port whatever their operands; mnemonic*N: for N cycles, mnemonic/slot: the forms",
        "# of a SHARED_MNEMONICS mnemonic in that slot.",
        "PORT_MNEMONICS = {",
    ]
    for port in PORTS:
        words = sorted(
            mnemonic + (f"*{busy[port]}" if busy[port] > 1 else "")
            for mnemonic, busy in ports.items()
            if busy[port]
        )
        out += [f'    "{port}": (', *_wrapped(words), "    ),"] if words else [f'    "{port}": "",']
    out += [
        "}",
        "# The mnemonics that occupy a port when an operand is a register of a kind (the letters its name starts with):",
        "# (port, operand index, kinds, mnemonics).",
        "PORT_OPERANDS = (",
    ]
    grouped: dict[tuple[str, int, frozenset[str]], list[str]] = {}  # (kinds with the same mnemonics on one line)
    for port in PORTS:
        for index in sorted({index for of, index, _ in operands if of == port}):
            by_kinds: dict[frozenset[str], list[str]] = {}
            for mnemonic in sorted({name for (of, at, _), names in operands.items() if (of, at) == (port, index)
                                    for name in names}):
                kinds = frozenset(kind for (of, at, kind), names in operands.items()
                                  if (of, at) == (port, index) and mnemonic in names)
                by_kinds.setdefault(kinds, []).append(mnemonic)
            grouped |= {(port, index, kinds): names for kinds, names in by_kinds.items()}
    for (port, index, kinds), names in grouped.items():
        out += [f'    ("{port}", {index}, "{" ".join(sorted(kinds))}", (', *_wrapped(names), "    )),"]
    out += [")", ""]
    return "\n".join(out)


def generate(*, llvm_aie: Path = LLVM_AIE, tblgen: Path | None = None, commit: str | None = None) -> str:
    """The text of aie2p_isa.py for the wheel's commit (or commit)."""
    if commit is None:
        from .operators.toolchain import clangpp

        commit = clang_commit(clangpp())
        if commit is None:
            raise RuntimeError(f"no llvm-aie commit in `{clangpp()} --version`")
    tblgen = tblgen or llvm_aie / "build" / "bin" / "llvm-tblgen"
    if not tblgen.exists():
        raise RuntimeError(f"no llvm-tblgen at {tblgen} (build llvm-aie, or pass --tblgen)")
    with tempfile.TemporaryDirectory() as directory:
        top = _sources(llvm_aie, commit, Path(directory))
        include = Path(directory) / "llvm"

        def run(backend: str) -> str:
            process = subprocess.run(
                [str(tblgen), backend, "-I", str(include / "include"), "-I", str(top.parents[1]),
                 "-I", str(top.parent), str(top)],
                capture_output=True, text=True, check=False,
            )
            if process.returncode:
                raise RuntimeError(f"llvm-tblgen {backend} failed: {process.stderr.strip()[:2000]}")
            return process.stdout

        records = _records(run("-print-records"))
        kinds = register_kinds(records, run("-gen-register-info"))
    return render(commit, *tables(records, kinds))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m artlite.gen_isa_tables", description=__doc__.split("\n\n")[0])
    parser.add_argument("--llvm-aie", type=Path, default=LLVM_AIE, help="llvm-aie checkout (default: %(default)s)")
    parser.add_argument("--tblgen", type=Path, help="llvm-tblgen (default: the checkout's build/bin)")
    parser.add_argument("--commit", help="llvm-aie commit (default: the installed wheel's)")
    parser.add_argument("--check", action="store_true", help="exit 1 when aie2p_isa.py is stale; write nothing")
    args = parser.parse_args(argv)
    text = generate(llvm_aie=args.llvm_aie, tblgen=args.tblgen, commit=args.commit)
    current = TABLES.read_text() if TABLES.exists() else ""
    if args.check:
        print(f"{TABLES.name}: {'up to date' if text == current else 'stale: run python -m artlite.gen_isa_tables'}")
        return int(text != current)
    if text != current:
        TABLES.write_text(text)
    print(f"{TABLES.name}: {'unchanged' if text == current else 'written'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
