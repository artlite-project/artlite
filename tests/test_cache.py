"""The cache directory (artlite/cache.py) and ``artlite-cache`` (models/cache.py): the owned directories, what a
cleaning removes, and what it never touches (files that are not Artlite's, links and what they point at, entries a
build holds); packing. No NPU, no toolchain run: every cache is a temporary root."""

import errno
import io
import os
import shutil
import threading
import time

import pytest

from artlite import archive, build_dir, cache, cache_gc, portable
from artlite.build_dir import CORES, DESIGN, KERNEL, Build, BuildKind, State
from models import cache as cli

HEX16 = "0123456789abcdef"
OLD = 40 * cache_gc.DAY


@pytest.fixture
def root(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> str:
    path = str(tmp_path / "cache")
    os.makedirs(path)
    monkeypatch.setattr(cache, "ROOT", path)
    return path


def _age(path: str, seconds: float) -> None:
    t = time.time() - seconds
    os.utime(path, (t, t), follow_symlinks=False)


def _file(path: str, text: str = "x", age: float = 0.0) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    _age(path, age)
    return path


def _build(name: str, age: float = 0.0, label: str = "L", state: State = State.DONE, tc: str | None = None) -> str:
    """A build of this toolchain (or of the directory ``tc``), its files packed, last used ``age`` seconds ago."""
    built = _plain_build(name, age, label, tc)
    built.pack()
    if state != State.DONE:
        cache.write_json(os.path.join(built.path, cache.ENTRY_JSON), {**built.info(), "state": state})
    _age(os.path.join(built.path, cache.ENTRY_JSON), age)
    return built.path


FILES = {"kernel.cc": "src", "kernel.o": "obj", "design.mlir": "module {}", "build.log": "log",
         "design.mlir.prj/elfs_main_core_0_2/elfs_main_core_0_2.elf": "elf",
         "design.mlir.prj/ldScripts_main_core_0_2.ld.script": "ld",
         "design.mlir.prj/cdo_main/main_aie_cdo_init.bin": "init"}


def _plain_build(name: str, age: float = 0.0, label: str = "L", tc: str | None = None) -> Build:
    """A build as ``operators.build`` makes it, its files plain since ``age`` seconds."""
    built = Build(os.path.join(tc, name) if tc else cache.toolchain_dir(name))
    kind = BuildKind(name.split("_")[0])
    with built.making(kind=kind, label=label, clang_flags=[], aiecc_flags=[]) as temps:
        for rel, text in {**FILES, **dict.fromkeys(built.outputs, "output")}.items():
            _file(os.path.join(temps.path, rel), text)
    _age(built.temps, age)
    _age(os.path.join(built.path, cache.ENTRY_JSON), age)
    return built


def _sentinels(tmp_path: object) -> str:
    """A directory outside the cache whose files must survive every cleaning."""
    out = str(tmp_path / "outside")
    _file(os.path.join(out, "precious.txt"), age=OLD)
    _file(os.path.join(out, f"rtc_{HEX16}", "main.pdi"), age=OLD)
    _age(os.path.join(out, f"rtc_{HEX16}"), OLD)
    return out


def _tree(path: str) -> set[str]:
    out = set()
    for top, dirs, files in os.walk(path):
        out |= {os.path.relpath(os.path.join(top, n), path) for n in dirs + files}
    return out


def test_owned_directories(root: str) -> None:
    """The root holds only tagged directories of Artlite's; the root itself gets no tag (tar --exclude-caches, borg and
    restic would skip a user's directory that holds the cache)."""
    tc = cache.toolchain_dir()
    assert os.path.basename(tc.rstrip(os.sep)) == cache.TC_PREFIX + cache.toolchain_id()
    assert cache.is_tag(os.path.join(tc, cache.MARKER)) and cache.is_tag(cache.common(cache.MARKER))
    assert os.path.exists(os.path.join(tc, cache.TOOLCHAIN_JSON))
    assert not os.path.exists(os.path.join(root, cache.MARKER))
    assert sorted(os.listdir(root)) == sorted([cache.COMMON, os.path.basename(tc.rstrip(os.sep))])
    _file(os.path.join(root, "other", cache.MARKER), "Signature: 8a477f597d28d172789f06886806bc55\n")
    assert not cache.is_tag(os.path.join(root, "other", cache.MARKER))  # (another program's tag)


def test_touch(root: str) -> None:
    path = _file(os.path.join(root, "f"), age=2 * cache.TOUCH_S)
    cache.touch(path)
    assert os.path.getmtime(path) > time.time() - 60
    _age(path, cache.TOUCH_S / 2)
    before = os.path.getmtime(path)
    cache.touch(path)  # (recent: not written again)
    assert os.path.getmtime(path) == before
    cache.touch(os.path.join(root, "missing"))


def test_clean_spares_what_is_not_artlite(root: str, tmp_path: object) -> None:
    """Every cleaning, ``all`` included, leaves the user's files: names no kind matches, directories without Artlite's
    tag, links (and what they point at), even where they are named like Artlite's entries."""
    outside = _sentinels(tmp_path)
    tc = cache.toolchain_dir()
    keep = [
        _file(os.path.join(root, "notes.txt"), age=OLD),
        _file(os.path.join(root, "kmath", "notes.txt"), age=OLD),  # (a kind's name, outside the owned directories)
        _file(os.path.join(root, f"fused_{HEX16}"), age=OLD),  # (a build's name, but a file)
        _file(os.path.join(root, "tc-0123456789ab", f"rtc_{HEX16}", "main.pdi"), age=OLD),  # (no tag)
        _file(os.path.join(root, "common_x", "pace.json"), age=OLD),
        _file(os.path.join(tc, "notes.txt"), age=OLD),
        _file(os.path.join(tc, "pch", "notes.txt"), age=OLD),
    ]
    links = [os.path.join(root, f"rtc_{HEX16}"), os.path.join(tc, f"fused_{HEX16}"), os.path.join(root, "server"),
             os.path.join(root, "tc-fedcba987654")]
    for link in links:
        os.symlink(outside, link)
    _file(os.path.join(outside, cache.MARKER), cache.TAG)  # (a tagged directory reached through a link: not entered)
    victim = _build("rtc_" + "1" * 16, age=OLD)
    os.symlink(outside, os.path.join(victim, "link"))  # (removing an entry unlinks its links, never follows them)
    _file(os.path.join(outside, "models.json"))
    for policy in (cache_gc.Policy(unused=0.0, other_toolchains=True, size=0), cache_gc.Policy(all=True)):
        report = cache_gc.clean(policy)
        assert all(os.path.exists(p) for p in keep), [p for p in keep if not os.path.exists(p)]
        assert all(os.path.islink(p) for p in links)
        assert _tree(outside) >= {"precious.txt", "models.json", f"rtc_{HEX16}",
                                  os.path.join(f"rtc_{HEX16}", "main.pdi")}
        assert not os.path.exists(victim) and not report.errors
    found = cache_gc.scan()
    assert {os.path.basename(p) for p, _ in found.skipped} >= {f"fused_{HEX16}", "tc-0123456789ab"}


def test_rules(root: str) -> None:
    """What each rule removes: unused entries, leftovers and interrupted builds after an hour, failed ones after a week, the
    trash at once; state only with ``all``; the size rule least recently used first, never what was used in the last
    hour."""
    old = _build("rtc_" + "1" * 16, age=OLD)
    recent = _build("rtc_" + "2" * 16, age=cache_gc.DAY)
    failed = _build("fused_" + "3" * 16, age=8 * cache_gc.DAY, state=State.FAILED)
    to_report = _build("fused_" + "7" * 16, age=6 * cache_gc.DAY, state=State.FAILED)
    killed = _build("fused_" + "8" * 16, age=2 * cache_gc.TEMP_S, state=State.BUILDING)
    building = _build("fused_" + "4" * 16, state=State.BUILDING)
    broken = _build("fused_" + "9" * 16, age=2 * cache_gc.TEMP_S)
    os.remove(os.path.join(broken, "L.elf.zst"))  # (an output lost)
    leftover = _file(cache.toolchain_dir("pch", f"{HEX16}.tmp.pch"), age=2 * cache_gc.TEMP_S)
    read = os.path.dirname(_file(cache.toolchain_dir("tmp", f"rtc_{HEX16}.ab_c1d2e", "kernel.cc")))
    _age(read, 2 * cache_gc.TEMP_S)  # (a killed reader's: ``Build.scratch``)
    work = os.path.dirname(_file(cache.toolchain_dir("ledger", "work", f"{HEX16}.ab_c1d2e", "kernel.cc")))
    _age(work, 2 * cache_gc.TEMP_S)  # (a killed ledger's measurement)
    young_leftover = _file(cache.toolchain_dir("render", f"{HEX16 * 2}.json.1.2.tmp"))
    trash = _file(cache.toolchain_dir("trash", "x.1.0", "f"))
    pace = _file(cache.common("pace.json"), "{}", age=OLD)
    fit = _file(cache.common("kmath", f"silu_{HEX16}.npy"), age=OLD)
    report = cache_gc.clean(cache_gc.Policy())
    assert not any(os.path.exists(p) for p in (old, failed, killed, broken, leftover, read, work, trash, fit))
    assert all(os.path.exists(p) for p in (recent, to_report, building, young_leftover, pace))
    assert report.removed.keys() == {"unused", "failed build", "interrupted build", "leftover", "trash"}

    shutil.rmtree(to_report)
    lru = [_build(f"rtc_{i}" + "5" * 15, age=(3 - i) * cache_gc.DAY) for i in range(3)]
    now = _build("rtc_" + "6" * 16)
    size = sum(e.size for e in cache_gc.scan().entries)
    cache_gc.clean(cache_gc.Policy(size=size - 1))  # (the least recently used goes first)
    assert not os.path.exists(lru[0]) and all(os.path.exists(p) for p in lru[1:])
    cache_gc.clean(cache_gc.Policy(size=0))
    assert os.path.exists(now) and not any(os.path.exists(p) for p in lru)  # (the last hour's stays)
    cache_gc.clean(cache_gc.Policy(all=True))
    assert not os.path.exists(pace) and not os.listdir(root)


def test_other_toolchains(root: str) -> None:
    """A directory of another toolchain empties by the rules and goes once empty; ``other_toolchains`` empties it at
    once; this toolchain's directory stays even when empty."""
    mine = _build("rtc_" + "1" * 16)
    other = os.path.join(root, "tc-fedcba987654")
    for name in (cache.MARKER, cache.TOOLCHAIN_JSON):
        _file(os.path.join(other, name), cache.TAG if name == cache.MARKER else "{}", age=2 * cache_gc.TEMP_S)
    entry = _build("rtc_" + "2" * 16, age=cache_gc.DAY, tc=other)
    cache_gc.clean(cache_gc.Policy())
    assert os.path.exists(entry)
    cache_gc.clean(cache_gc.Policy(other_toolchains=True))
    assert not os.path.exists(other) and os.path.exists(mine)
    cache_gc.clean(cache_gc.Policy(all=True))
    assert not os.listdir(root)


def test_old_format(root: str) -> None:
    """A directory of builds in another format goes a day after its last use, whatever their own last uses; one that a
    process still uses (an older Artlite in another venv) stays."""
    mine = _build("rtc_" + "1" * 16, age=2 * cache_gc.DAY)
    olds = {age: os.path.join(root, f"tc-{i}edcba987654") for i, age in enumerate((2 * cache_gc.DAY, cache_gc.TEMP_S))}
    for age, tc in olds.items():
        _file(os.path.join(tc, cache.MARKER), cache.TAG)
        _file(os.path.join(tc, "rtc_" + "2" * 16, "main.pdi"))
        _file(os.path.join(tc, "rtc_" + "2" * 16, cache.ENTRY_JSON), '{"kind": "rtc", "label": "L"}')
        _file(os.path.join(tc, cache.TOOLCHAIN_JSON), '{"llvm_aie": "1"}', age=age)
    report = cache_gc.clean(cache_gc.Policy())
    assert report.removed == {"old format": [1, report.bytes]}
    assert [os.path.exists(tc) for tc in olds.values()] == [False, True] and os.path.exists(mine)


def test_assembly(root: str) -> None:
    """What ``ARTLITE_MEASURE_II`` and ``ARTLITE_GENERATE_ASM`` wrote goes after a day; the build stays."""
    old, young = _build("rtc_" + "1" * 16), _build("rtc_" + "2" * 16)
    for path, age in ((old, 2 * cache_gc.DAY), (young, 0)):
        _file(os.path.join(Build(path).asm, "kernel.cc.s"))
        _age(Build(path).asm, age)
    assert cache_gc.clean(cache_gc.Policy(), dry_run=True).removed.keys() == {"assembly"}
    assert os.path.exists(Build(old).asm) and cache_gc.clean(cache_gc.Policy()).entries == 1
    assert not os.path.exists(Build(old).asm) and os.path.exists(Build(young).asm) and Build(old).done


def test_entry_a_build_holds_is_left(root: str) -> None:
    """A cleaning takes a build's lock without waiting: an entry whose build runs stays."""
    path = _build("rtc_" + "1" * 16, age=OLD)
    with cache.lock(os.path.basename(path)):
        report = cache_gc.clean(cache_gc.Policy())
    assert os.path.exists(path) and report.left == [(path, "in use")]
    cache_gc.clean(cache_gc.Policy())
    assert not os.path.exists(path) and not os.path.exists(cache.toolchain_dir("locks", "rtc_" + "1" * 16 + ".lock"))


def test_file_lock_survives_its_deletion(tmp_path: object) -> None:
    """A holder may delete its lock file: a waiter then locks the file the path names, not the deleted one (two
    builders of one key never run at once)."""
    path = str(tmp_path / "x.lock")
    got = threading.Event()
    seen = []

    def wait() -> None:
        with portable.file_lock(path):
            seen.append(os.path.exists(path))
            got.set()

    with portable.file_lock(path):
        t = threading.Thread(target=wait)
        t.start()
        time.sleep(0.1)
        os.remove(path)
    t.join(5)
    assert got.is_set() and seen == [True]
    with portable.file_lock(path), portable.file_lock(path, wait=False) as held:
        assert held is False


def test_dry_run_changes_nothing(root: str) -> None:
    _build("rtc_" + "1" * 16, age=OLD)
    _file(cache.toolchain_dir("trash", "x"))
    before = _tree(root)
    report = cache_gc.clean(cache_gc.Policy(), dry_run=True)
    assert _tree(root) == before and report.entries == 2


def test_interrupted_removal(root: str) -> None:
    """An entry renamed into the trash and left there (a killed cleaning) goes with the next cleaning."""
    _file(cache.toolchain_dir("trash", f"rtc_{HEX16}.1.0", "design.mlir.prj", "f"))
    cache_gc.clean(cache_gc.Policy())
    assert not os.path.exists(cache.toolchain_dir("trash"))


def test_full_disk(root: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without room for the trash's directory a build and a file are deleted where they are; a directory that readers
    open without a lock is left; once a build has gone there is room again."""
    state = cache.toolchain_dir("vision", "vit", "0" * 12, HEX16)
    _file(os.path.join(state, "f"))
    cache.write_entry(state, "vision", "vit")
    _age(os.path.join(state, cache.ENTRY_JSON), OLD + 3)
    render = _file(cache.toolchain_dir("render", "a" * 32 + ".json"), age=OLD + 2)
    first, second = _build(f"rtc_{HEX16}", OLD + 1), _build(f"fused_{HEX16}", OLD)
    makedirs, refused = os.makedirs, []

    def full(path: str, *a: object, **kw: object) -> None:
        if os.path.basename(path) == "trash" and os.path.exists(first):
            refused.append(path)
            raise OSError(errno.ENOSPC, "No space left on device", path)
        makedirs(path, *a, **kw)
    monkeypatch.setattr(os, "makedirs", full)
    report = cache_gc.clean(cache_gc.Policy())
    assert len(refused) == 3 and not any(os.path.exists(p) for p in (render, first, second))
    assert [p for p, _ in report.left] == [state] and os.path.exists(state) and not report.errors
    assert cache_gc.clean(cache_gc.Policy()).entries == 1 and not os.path.exists(state)


def test_discard(root: str, tmp_path: object) -> None:
    outside = _sentinels(tmp_path)
    link = os.path.join(root, "link")
    os.symlink(outside, link)
    cache.discard(link)
    cache.discard(outside)
    assert os.path.islink(link) and os.path.exists(os.path.join(outside, "precious.txt"))
    d = _file(os.path.join(root, "common", "ui", "x", "f"))
    cache.discard(os.path.dirname(d))
    assert not os.path.exists(os.path.dirname(d))


def test_parse() -> None:
    assert [cache_gc.parse_duration(t) for t in ("30m", "12h", "1d", "2w", "90", "off")] == \
        [1800, 43200, cache_gc.DAY, 14 * cache_gc.DAY, 90, None]
    assert [cache_gc.parse_size(t) for t in ("500M", "30G", "1.5g", "100", "off")] == \
        [500 << 20, 30 << 30, 3 << 29, 100, None]
    for bad in ("1y", "-1d", ""):
        with pytest.raises(ValueError):
            cache_gc.parse_duration(bad)


def test_command(root: str, capsys: pytest.CaptureFixture) -> None:
    old = _build("rtc_" + "1" * 16, age=OLD, label="MyOp")
    assert cli.main([]) == 0 and "would remove 1 entries" in capsys.readouterr().out
    assert cli.main(["list"]) == 0 and "MyOp" in capsys.readouterr().out
    assert cli.main(["clean", "-n"]) == 0 and os.path.exists(old)
    assert cli.main(["clean", "--unused-for", "1y"]) == 2
    capsys.readouterr()
    assert cli.main(["clean"]) == 0 and "removed 1 entries" in capsys.readouterr().out and not os.path.exists(old)
    assert cli.main(["path"]) == 0 and capsys.readouterr().out.strip() == cache.toolchain_dir()


def _manifest(base: str, key: str, *, identity: str, work: str, age: float) -> str:
    return _file(os.path.join(base, "render", f"{key * 32}.json"),
                 f'{{"build": "{work}", "identity": "{identity}", "label": "L"}}', age=age)


def test_superseded(root: str) -> None:
    """Per identity of a render the most recently used manifest wins: a build only losers name goes a day after its last
    use, with the losing manifests (across toolchains too); a build a winner names, a loser used today, a manifest whose
    build is gone (``dangling``) and an old precompiled header behave as their rules say."""
    tc = cache.toolchain_dir()
    old, new = _build("rtc_" + "1" * 16, age=2 * cache_gc.DAY), _build("rtc_" + "2" * 16)
    alone = _build("rtc_" + "3" * 16, age=2 * cache_gc.DAY)
    shared = _build("fused_" + "4" * 16, age=2 * cache_gc.DAY)
    today = _build("rtc_" + "5" * 16, age=cache_gc.TEMP_S)
    m_old = _manifest(tc, "a", identity="A", work=os.path.basename(old), age=2 * cache_gc.DAY)
    m_new = _manifest(tc, "b", identity="A", work=os.path.basename(new), age=0)
    m_alone = _manifest(tc, "c", identity="B", work=os.path.basename(alone), age=2 * cache_gc.DAY)
    _manifest(tc, "d", identity="C", work=os.path.basename(shared), age=2 * cache_gc.DAY)  # (C's winner, D's loser)
    _manifest(tc, "e", identity="D", work=os.path.basename(shared), age=3 * cache_gc.DAY)
    _manifest(tc, "f", identity="D", work=os.path.basename(today), age=cache_gc.TEMP_S)
    m_today = _manifest(tc, "0", identity="E", work=os.path.basename(today), age=cache_gc.TEMP_S)  # (a loser, used today)
    _manifest(tc, "9", identity="E", work=os.path.basename(new), age=0)
    dangling = _manifest(tc, "7", identity="F", work="rtc_" + "8" * 16, age=2 * cache_gc.TEMP_S)
    pch = _file(os.path.join(tc, "pch", f"{HEX16}.pch"), age=2 * cache_gc.DAY)
    other = os.path.join(root, "tc-fedcba987654")
    _file(os.path.join(other, cache.MARKER), cache.TAG)
    _file(os.path.join(other, cache.TOOLCHAIN_JSON), "{}")
    other_build = _build("fused_" + "6" * 16, age=2 * cache_gc.DAY, tc=other)
    _manifest(other, "6", identity="A", work="fused_" + "6" * 16, age=2 * cache_gc.DAY)
    report = cache_gc.clean(cache_gc.Policy())
    gone = (old, m_old, dangling, pch, other_build)
    assert not any(os.path.exists(p) for p in gone), [p for p in gone if os.path.exists(p)]
    assert all(os.path.exists(p) for p in (new, m_new, alone, m_alone, shared, today, m_today))
    assert report.removed.keys() == {"superseded", "dangling"}
    assert cache_gc.clean(cache_gc.Policy(superseded=None)).entries == 0


def test_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    assert cache_gc.parse_policy("auto") == cache_gc.Policy() and cache_gc.parse_policy("off") is None
    p = cache_gc.parse_policy("superseded=4h, size=30G")
    assert (p.superseded, p.size, p.unused) == (4 * 3600, 30 << 30, 30 * cache_gc.DAY)
    for bad in ("sise=1G", "unused", "unused=soon"):
        with pytest.raises(ValueError):
            cache_gc.parse_policy(bad)
    monkeypatch.setenv("ARTLITE_CACHE_GC", "off")
    assert cache_gc.policy() == cache_gc.Policy(interval=None)
    monkeypatch.setenv("ARTLITE_CACHE_GC", "unused=1w")
    assert cache_gc.policy().unused == 7 * cache_gc.DAY


def test_automatic_cleaning(root: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A process that used the cache starts the cleaning at its exit, at most once per interval; the cleaning records
    its run in ``common/gc.json``; ``off`` never starts it."""
    started = []
    monkeypatch.setattr(cache_gc.subprocess, "Popen", lambda cmd, **kw: started.append((cmd, kw["env"])))
    old = _build("rtc_" + "1" * 16, age=OLD)
    cache_gc._start_auto()
    assert started[0][0][1:] == ["-c", "from artlite import cache_gc; cache_gc.run_auto()"]
    assert started[0][1]["ARTLITE_CACHE_DIR"] == root
    report = cache_gc.auto()
    assert report.entries == 1 and not os.path.exists(old)
    assert cache_gc.last_auto()["removed"] == {"unused": [1, report.bytes]}
    assert cache_gc.auto() is None  # (not due for an hour)
    cache_gc._start_auto()
    assert len(started) == 1
    monkeypatch.setenv("ARTLITE_CACHE_GC", "interval=0")
    assert cache_gc.auto() is not None
    monkeypatch.setenv("ARTLITE_CACHE_GC", "off")
    os.remove(cache.common("gc.json"))
    cache_gc._start_auto()
    assert cache_gc.auto() is None and len(started) == 1


def _contents(top: str) -> dict[str, str]:
    out = {}
    for where, _, files in os.walk(top):
        for n in files:
            with open(os.path.join(where, n)) as f:
                out[os.path.relpath(os.path.join(where, n), top).replace(os.sep, "/")] = f.read()
    return out


def test_pack(root: str) -> None:
    """The files a compile left plain an hour ago are packed, whatever their names; ``unpack`` restores all of them, the
    outputs too. Younger ones, and those of a build whose lock is held, stay plain."""
    old = _plain_build("fused_" + "1" * 16, 2 * cache_gc.TEMP_S)
    young, held = _plain_build("rtc_" + "2" * 16), _plain_build("rtc_" + "3" * 16, 2 * cache_gc.TEMP_S)
    with held.lock():
        report = cache_gc.clean(cache_gc.Policy())
    assert report.packed[0] == 1 and sorted(os.listdir(old.path)) == ["L.elf.zst", "entry.json", build_dir.ARCHIVE]
    assert old.done and old.elf() == b"output"
    assert _contents(young.temps) == _contents(held.temps) == {**FILES, "main.pdi": "output", "insts.bin": "output"}
    assert old.unpack() and _contents(old.temps) == {**FILES, "L.elf": "output"}
    assert not old.packed and not old.unpack()
    assert cache_gc.clean(cache_gc.Policy()).packed[0] == 1  # (the held one's; an unpacked build stays plain an hour)
    assert cache_gc.clean(cache_gc.Policy(pack=None)).packed == [0, 0]


def test_files(root: str) -> None:
    """A packed build's files are read from a copy of those asked for, gone afterwards; a plain one's in place."""
    built = _plain_build("fused_" + "1" * 16)
    with built.files(KERNEL) as temps:
        assert temps.path == built.temps
    built.pack()
    names = {KERNEL: {"kernel.cc", "kernel.o"}, DESIGN: {"design.mlir"},
             CORES: {n for n in FILES if "elfs_" in n or "ldScripts_" in n}}
    for parts in ((KERNEL,), (KERNEL, DESIGN), (CORES,), (DESIGN, CORES), ()):
        with built.files(*parts) as temps:
            assert _contents(temps.path).keys() == set().union(*(names[p] for p in parts)) if parts else FILES.keys()
        assert not os.path.exists(temps.path) and not os.path.exists(built.temps)


def test_pack_after_a_crash(root: str) -> None:
    """A killed packing leaves the plain files and part of an archive, or the archive and some plain files; a killed
    unpacking the archive and part of a directory. The next one finishes either, and readers take the archive."""
    built = _plain_build("fused_" + "1" * 16)
    _file(built.packed_temps + ".tmp", "partial")
    assert built.pack() and not os.path.exists(built.packed_temps + ".tmp")
    _file(os.path.join(built.temps, "kernel.cc"), "partial")
    with built.files() as temps:
        assert _contents(temps.path) == FILES
    assert built.pack() and not os.path.exists(built.temps) and not built.pack()
    for left in (built.temps, built.temps + ".tmp"):
        _file(os.path.join(left, "kernel.cc"), "partial")
    assert built.unpack() and _contents(built.temps) == {**FILES, "L.elf": "output"}
    assert not os.path.exists(built.temps + ".tmp")


def test_pack_on_a_full_disk(root: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A packing whose archive does not fit leaves the plain files; the build stays usable."""
    built = _plain_build("fused_" + "1" * 16, 2 * cache_gc.TEMP_S)

    def full(self: io.BufferedWriter, *args: object) -> int:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(archive.io, "BufferedWriter", type("Full", (io.BufferedWriter,), {"write": full}))
    report = cache_gc.clean(cache_gc.Policy())
    assert report.packed == [0, 0] and len(report.errors) == 1 and _contents(built.temps).keys() > FILES.keys()
    assert not built.packed and built.done


def test_damaged_output(root: str) -> None:
    """An output that changed on the disk raises instead of loading."""
    built = _plain_build("fused_" + "1" * 16)
    path = os.path.join(built.path, "L.elf.zst")
    with open(path, "r+b") as f:
        f.seek(-1, os.SEEK_END)
        last = f.read(1)
        f.seek(-1, os.SEEK_END)
        f.write(bytes([last[0] ^ 1]))
    with pytest.raises(archive.zstd.ZstdError):
        built.elf()


def test_pack_command(root: str, capsys: pytest.CaptureFixture) -> None:
    built = _plain_build("fused_" + "1" * 16)
    assert cli.main(["list"]) == 0 and "(plain)" in capsys.readouterr().out
    assert cli.main(["pack", "-n"]) == 0 and "of 0 builds" in capsys.readouterr().out
    assert cli.main(["pack", "--plain-for", "0"]) == 0 and "of 1 builds" in capsys.readouterr().out
    assert cli.main(["list"]) == 0 and "(plain)" not in capsys.readouterr().out
    for where in (built.name, os.path.join(built.path, build_dir.ARCHIVE)):
        assert cli.main(["unpack", where]) == 0 and capsys.readouterr().out.strip() == built.temps
        assert _contents(built.temps).keys() > FILES.keys()
    assert cli.main(["unpack", root]) == 2
