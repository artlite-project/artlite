"""The cache directory (artlite/cache.py) and ``artlite-cache`` (models/cache.py): the owned directories, what a
cleaning removes, and what it never touches (files that are not Artlite's, links and what they point at, entries a
build holds); packing. No NPU, no toolchain run: every cache is a temporary root."""

import errno
import os
import tarfile
import threading
import time

import pytest

from artlite import build_dir, cache, cache_gc, portable
from artlite.build_dir import Build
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


def _build(name: str, age: float = 0.0, label: str = "L") -> str:
    """A build directory of this toolchain, last used ``age`` seconds ago."""
    path = cache.toolchain_dir(name)
    for output in ("main.pdi", "insts.bin") if name.startswith("rtc") else (f"{label}.elf",):
        _file(os.path.join(path, output))
    cache.write_entry(path, name.split("_")[0], label)
    _age(os.path.join(path, cache.ENTRY_JSON), age)
    return path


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
    """What each rule removes: unused entries, leftovers and failed builds after an hour, the trash at once; state only
    with ``all``; the size rule least recently used first, never what was used in the last hour."""
    old = _build("rtc_" + "1" * 16, age=OLD)
    recent = _build("rtc_" + "2" * 16, age=cache_gc.DAY)
    failed = _build("fused_" + "3" * 16, age=2 * cache_gc.TEMP_S)
    _file(os.path.join(failed, build_dir.IN_PROGRESS))
    _age(os.path.join(failed, cache.ENTRY_JSON), 2 * cache_gc.TEMP_S)
    building = _build("fused_" + "4" * 16)
    _file(os.path.join(building, build_dir.IN_PROGRESS))
    leftover = _file(cache.toolchain_dir("pch", f"{HEX16}.tmp.pch"), age=2 * cache_gc.TEMP_S)
    work = os.path.dirname(_file(cache.toolchain_dir("ledger", "work", f"{HEX16}.ab_c1d2e", "kernel.cc")))
    _age(work, 2 * cache_gc.TEMP_S)  # (a killed ledger's measurement)
    young_leftover = _file(cache.toolchain_dir("render", f"{HEX16 * 2}.json.1.2.tmp"))
    trash = _file(cache.toolchain_dir("trash", "x.1.0", "f"))
    pace = _file(cache.common("pace.json"), "{}", age=OLD)
    fit = _file(cache.common("kmath", f"silu_{HEX16}.npy"), age=OLD)
    report = cache_gc.clean(cache_gc.Policy())
    assert not any(os.path.exists(p) for p in (old, failed, leftover, work, trash, fit))
    assert all(os.path.exists(p) for p in (recent, building, young_leftover, pace))
    assert report.removed.keys() == {"unused", "failed build", "leftover", "trash"}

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
    entry = os.path.join(other, "rtc_" + "2" * 16)
    _file(os.path.join(entry, cache.ENTRY_JSON), '{"kind": "rtc", "label": "L"}', age=cache_gc.DAY)
    for output in ("main.pdi", "insts.bin"):
        _file(os.path.join(entry, output))
    cache_gc.clean(cache_gc.Policy())
    assert os.path.exists(entry)
    cache_gc.clean(cache_gc.Policy(other_toolchains=True))
    assert not os.path.exists(other) and os.path.exists(mine)
    cache_gc.clean(cache_gc.Policy(all=True))
    assert not os.listdir(root)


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
    other_build = _file(os.path.join(other, "fused_" + "6" * 16, cache.ENTRY_JSON), '{"kind": "fused", "label": "L"}',
                        age=2 * cache_gc.DAY)
    _file(os.path.join(os.path.dirname(other_build), "L.elf"))
    _manifest(other, "6", identity="A", work="fused_" + "6" * 16, age=2 * cache_gc.DAY)
    report = cache_gc.clean(cache_gc.Policy())
    gone = (old, m_old, dangling, pch, os.path.dirname(other_build))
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
    """A process that built something starts the cleaning at its exit, at most once per interval; the cleaning records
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
    assert cache_gc.auto() is None  # (not due for a day)
    cache_gc._start_auto()
    assert len(started) == 1
    monkeypatch.setenv("ARTLITE_CACHE_GC", "interval=0")
    assert cache_gc.auto() is not None
    monkeypatch.setenv("ARTLITE_CACHE_GC", "off")
    os.remove(cache.common("gc.json"))
    cache_gc._start_auto()
    assert cache_gc.auto() is None and len(started) == 1


COLD = {"design.mlir": "module {}",
        "design.mlir.prj/peano-compat_op1_X_core_0_2.ll": "ll",
        "design.mlir.prj/probeElfs_op1_X_core_0_2/probeElfs_op1_X_core_0_2.elf": "probe",
        "design.mlir.prj/canonical_0A1B/x.ll": "canonical",
        "design.mlir.prj/cdo_op1_X/aie_cdo.bin": "cdo",
        "design.mlir.prj/cdo_main/main_aie_cdo_init.bin": "init",
        "design.mlir.prj/ldScripts_op1_X_core_0_2.ld.script": "ld"}
PLAIN = {"kernel.cc": "src", "kernel.o": "obj",
         "design.mlir.prj/elfs_main_core_0_2/elfs_main_core_0_2.elf": "elf",  # (paging)
         "design.mlir.prj/ldScripts_main_core_0_2.ld.script": "ld main",  # (paging)
         "design.mlir.prj/objects_main_core_0_2/a.o": "o",  # (the census, the frames)
         "pages/ab.npz": "npz",
         "design.mlir.prj/input_with_addresses.mlir": "m",  # (profiling)
         "design.mlir.prj/notes.txt": "unknown"}  # (a name packing does not know stays)


def _prj_build(name: str, age: float) -> str:
    path = _build(name, age=age)
    for rel, text in {**COLD, **PLAIN}.items():
        _file(os.path.join(path, rel), text)
    _age(os.path.join(path, cache.ENTRY_JSON), age)
    return path


def _contents(path: str) -> dict[str, str]:
    out = {}
    for top, _, files in os.walk(path):
        for n in files:
            rel = os.path.relpath(os.path.join(top, n), path).replace(os.sep, "/")
            if rel not in (cache.ENTRY_JSON, build_dir.ARCHIVE, "main.pdi", "insts.bin", "L.elf"):
                with open(os.path.join(top, n)) as f:
                    out[rel] = f.read()
    return out


def test_pack(root: str) -> None:
    """A build unused for a day keeps only what the runtime reads plain; its intermediates are restored as they were.
    A recent build, and one whose build lock is held, stay plain."""
    path = _prj_build("fused_" + "1" * 16, 2 * cache_gc.DAY)
    recent = _prj_build("rtc_" + "2" * 16, 0)
    held = _prj_build("rtc_" + "3" * 16, 2 * cache_gc.DAY)
    with cache.lock(os.path.basename(held)):
        report = cache_gc.clean(cache_gc.Policy())
    assert report.packed[0] == 1 and _contents(path) == PLAIN and os.path.exists(os.path.join(path, build_dir.ARCHIVE))
    assert _contents(recent) == _contents(held) == {**COLD, **PLAIN}
    assert Build(path).unpack() and _contents(path) == {**COLD, **PLAIN}
    assert not os.path.exists(os.path.join(path, build_dir.ARCHIVE)) and not Build(path).unpack()
    assert cache_gc.clean(cache_gc.Policy(pack=None)).packed == [0, 0]


def test_pack_after_a_crash(root: str) -> None:
    """A killed packing leaves the plain files (and a partial archive), or the archive and some plain files: the next
    packing finishes either."""
    path = _prj_build("fused_" + "1" * 16, 0)
    errors: list[str] = []
    assert Build(path).pack(errors) > 0 and not errors
    archive = os.path.join(path, build_dir.ARCHIVE)
    with open(archive, "rb") as f:
        data = f.read()
    _file(os.path.join(path, "design.mlir"), "module {}")
    _file(os.path.join(path, f"{build_dir.ARCHIVE}.123.tmp"), "partial")
    Build(path).pack(errors)
    with open(archive, "rb") as f:
        assert f.read() == data
    assert _contents(path) == PLAIN and os.listdir(path).count(f"{build_dir.ARCHIVE}.123.tmp") == 0
    Build(path).unpack()
    assert _contents(path) == {**COLD, **PLAIN}


def test_pack_on_a_full_disk(root: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A packing whose archive does not fit leaves the plain files and no part of the archive."""
    path = _prj_build("fused_" + "1" * 16, 2 * cache_gc.DAY)
    add, left = tarfile.TarFile.add, [2]

    def full(t: tarfile.TarFile, *args: object, **kwargs: object) -> None:
        left[0] -= 1
        if left[0] < 0:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        add(t, *args, **kwargs)

    monkeypatch.setattr(tarfile.TarFile, "add", full)
    report = cache_gc.clean(cache_gc.Policy())
    assert report.packed == [0, 0] and len(report.errors) == 1 and _contents(path) == {**COLD, **PLAIN}
    assert not [n for n in os.listdir(path) if n.startswith(build_dir.ARCHIVE)]


def test_pack_command(root: str, capsys: pytest.CaptureFixture) -> None:
    path = _prj_build("fused_" + "1" * 16, 0)
    assert cli.main(["pack", "-n"]) == 0 and "of 0 builds" in capsys.readouterr().out
    assert cli.main(["pack", "--unused-for", "0"]) == 0 and "of 1 builds" in capsys.readouterr().out
    assert cli.main(["list"]) == 0 and "(packed)" in capsys.readouterr().out
    assert cli.main(["unpack", os.path.join(path, "design.mlir.prj")]) == 0
    assert _contents(path) == {**COLD, **PLAIN}
    assert cli.main(["unpack", root]) == 2
