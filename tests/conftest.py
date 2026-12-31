import contextlib
import hashlib
import itertools
import json
import os
import shutil
import sys
import threading
import time
from typing import TYPE_CHECKING

import pytest

# Idle OpenMP threads sleep instead of spinning (libgomp reads this as torch loads it: the tests' references; a value
# already set stays): spinning, torch's pool keeps ~1.2 CPUs busy while the NPU works (Llama 1B prefill: 1.16 vs 0.11
# CPUs)
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
from artlite import parallel_compile, planning, precompile, settings

# every host-built transaction is verified where it is built or loaded (``txn.verify``)
os.environ.setdefault(settings.VERIFY_TXN.name, "1")

# A module or package of tests/ named like a package of src/ would shadow it for a script run from tests/ (``python
# tests/txn_dump.py``: the script's directory comes first on sys.path) and wherever the editable install's finder is not
# first (worktrees, wheel installs).
_HERE = os.path.dirname(os.path.abspath(__file__))
if shadows := [p for p in ("artlite", "models") if os.path.exists(os.path.join(_HERE, p + ".py"))
               or os.path.isdir(os.path.join(_HERE, p))]:
    raise RuntimeError(f"tests/ has a module named like a src package: {shadows}")

if TYPE_CHECKING:
    import psutil

    from artlite.vision.device import VisionDevice


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--run-slow", action="store_true",
                     help="also run the tests marked slow (whole-model llama runs against CPU references)")
    parser.addoption("--refresh-refs", action="store_true",
                     help="recompute the cached CPU references of the slow tests (tests/refs/)")
    parser.addoption("--dump-designs", metavar="DIR", default=None,
                     help="instead of compiling and running, render every operator's kernel source and array design "
                          "into DIR (index.jsonl: test -> designs; the tests are skipped there). Diff two dumps to "
                          "check that a refactoring leaves the designs unchanged. The tests run in "
                          "ARTLITE_COMPILE_JOBS processes.")
    parser.addoption("--dump-shard", metavar="PATH", default=None,
                     help="(internal) one process of a --dump-designs run: its tests' seconds and peak memory into "
                          "PATH")


@pytest.fixture(scope="module")
def npu() -> "VisionDevice":
    """The vision overlay's device, once per module (the image networks' tests; a module with its own ``npu`` fixture
    overrides it)."""
    from artlite.vision.device import VisionDevice

    return VisionDevice()


# The smoke set (``pytest tests -m smoke``, about a minute with the designs cached): host-side tests, one full app
# design per architecture (the largest member: it meets the program-memory, stack and BD limits first), and one NPU
# case per component: each model's decode slice, the attention cores, the prefill GEMMs (GemmQ, GemmQd), norms,
# attention and MoE block, a chunk program with its decode continuation, the shared GEMV, fused ELFs and libraries,
# kmath's variants the kernels instantiate, the kernel headers' lane permutations, the vision overlay's ops and weight
# packer, an image prompt end to end. Entries: test files or test ids.
SMOKE = (
    # host
    "decode/test_kv.py", "decode/test_protocol_model.py", "decode/test_route.py", "test_overlay.py",
    "test_gguf_model.py", "operators/test_render_cache.py", "test_sampling.py", "test_layers.py",
    "prefill/test_pace.py", "minicpmv/test_host.py", "moe/test_plan.py", "moe/test_pool.py",
    "moe/test_mailbox.py::test_answer", "moe/test_mailbox.py::test_bad_routing", "moe/test_mailbox.py::test_late",
    "moe/test_mailbox.py::test_never", "moe/test_mailbox.py::test_hang", "moe/test_mailbox.py::test_order",
    "moe/test_mailbox.py::test_forget", "moe/test_mailbox.py::test_waits",
    "spark/test_host.py",
    "moss/test_host.py",
    "minicpm5/test_chat.py::test_typed_arguments",
    "vision/test_weights.py", "test_probe.py::test_page_cases", "qwen3vl/test_ref.py::test_sizes",
    "qwen3vl/test_encoder.py::test_layout[64-64]",
    "gemm/test_dma.py::test_gemm_q_dataflow", "gemm/test_dma.py::test_gemm_qd_planar_dataflow",
    "gemm/test_dma.py::test_gemm_half_dataflow", "gemm/test_dma.py::test_check_shim_tap",
    "gemm/test_dma.py::test_walk_offsets_outer_loop", "gemm/test_dma.py::test_gemm_half_plans[minicpmv-1B]",
    "llama/test_image.py::test_config[1B]", "llama/test_image.py::test_layout[1B]", "llama/test_image.py::test_pack_image",
    "llama/test_image.py::test_qwen3[0.6B-10240-151936-eos0]", "llama/test_image.py::test_pack_tails[embedding-4B-True]",
    "qwen35/test_image.py::test_layout[9B]", "qwen35/test_image.py::test_pack_image[9B]",
    "qwen35/test_image.py::test_pack_moe", "qwen35/test_image.py::test_gate_up_rows",
    "qwen35/test_image.py::test_pack_tails[kev-pairs]", "qwen35/test_image.py::test_pack_tails[d3-lite-pairs]",
    "server/test_server.py::test_stream", "server/test_server.py::test_tool_calls",
    "server/test_server.py::test_prompt_cache", "server/test_server.py::test_errors",
    "server/test_server.py::test_stop_strings", "server/test_router.py::test_catalog", "server/test_router.py::test_preset",
    # the apps' full designs (no NPU)
    "test_app_designs.py::test_app_designs[llama-8B-Q4_K_S]", "test_app_designs.py::test_app_designs[llama-1B-Q4_K_M-hilo]",
    "test_app_designs.py::test_app_designs[qwen3-0.6B-Q4_1]", "test_app_designs.py::test_app_designs[gemma-E4B-Q4_0]",
    "test_app_designs.py::test_app_designs[qwen-27B-Q4_K_M]", "test_app_designs.py::test_app_designs[qwen-1B-Q4_K_M]",
    "test_app_designs.py::test_app_designs[qwen-35B-A3B-Q4_K_M-mtp]", "test_app_designs.py::test_app_designs[lfm3-QAD-Q4_0]",
    "test_app_designs.py::test_app_designs[flint-int4]", "test_app_designs.py::test_app_designs[gpt-oss-Q4_K_M]",
    "test_app_designs.py::test_app_designs[sd15]",
    # NPU
    "test_probe.py::test_probe",
    "operators/test_kmath.py::test_kmath_sources", "operators/test_kmath.py::test_kmath_shared_dependency",
    "operators/test_kmath.py::test_kmath[exp2]", "operators/test_kmath.py::test_kmath[exp2-zero]",
    "operators/test_kmath.py::test_kmath[exp2-fp32]", "operators/test_kmath.py::test_kmath[exp2-b192-bounded]",
    "operators/test_kmath.py::test_kmath[exp2-b192-masked]", "operators/test_kmath.py::test_kmath[exp2-chord2]",
    "operators/test_kmath.py::test_kmath[recip-normal]", "operators/test_kmath.py::test_kmath[sigmoid-bf16]",
    "operators/test_kmath.py::test_kmath[exp-bf16-neg]", "operators/test_kmath.py::test_kmath[act-silu]",
    "operators/test_kmath.py::test_kmath[silu_tanh]", "operators/test_kmath.py::test_kmath_rows[rms-256-w]",
    "operators/test_kmath.py::test_kmath_rows[rope-64]", "operators/test_kmath.py::test_kmath_softmax[inplace-decode]",
    "operators/test_shuffles.py",
    "operators/test_fused.py::test_library_program", "operators/test_fused.py::test_library_without_reset",
    "operators/test_fused.py::TestFusedOperator::test_silu_add",
    "operators/test_fused.py::TestFusedLifecycle::test_sync_lines",
    "decode/test_gemv.py::test_gemv[Q4_0-9216]",
    "prefill/test_gemm.py::test_prefill_gemm[llama-1B-Q4_K_M-L3-gate_up-T256]",
    "prefill/test_gemm.py::test_prefill_gemm[gemma4-E4B-Q4_0-L0-gate_up-T256]",
    "prefill/test_norm.py::test_prefill_norm[T64-add-E3072-dp396-c2]",
    "prefill/test_norm.py::test_residual_norm[post-E2560-d1-p320]",
    "prefill/test_attn256.py::test_attn_prefill[1B-192-2-False]",
    "prefill/test_attn_groups.py::test_attn[bos-T256-p512-moe]",
    "llama/test_decode.py::test_llama_decode_steps[1B_Q4_K_M-single]",
    "llama/test_decode.py::test_llama_decode_steps[3B_Q4_K_M-hilo]",
    "llama/test_prefill.py::test_attn[hd128-qh3-kp1-T256-p0]",
    "llama/test_prefill.py::test_attn[hd64-qh4-kp2-T256-p128]",
    "gemma4/test_attn.py", "gemma4/test_npu.py::test_gemma_overlay_layers[swa+full-hilo]",
    "gemma4/test_prefill.py::test_attn_prefill[hd512-p96-T64]", "gemma4/test_prefill.py::test_ple",
    "qwen35/test_decode.py::test_overlay_slice[s3-9B]", "qwen35/test_decode.py::test_overlay_slice[split-1B]",
    "qwen35/test_decode.py::test_overlay_slice[lazy-35B-A3B]", "qwen35/test_decode.py::test_moe_layer[35B-A3B-0]",
    "qwen35/test_prefill.py::test_prefill_slice[9B]", "qwen35/test_gdn_prefill.py::test_gdn_scan[9B-64]",
    "moe/test_mailbox.py::test_steps[35B-A3B]", "moe/test_prefill.py::test_moe_block[35B-A3B-5]",
    "spark/test_overlay.py::test_spark_overlay_steps", "flint/test_decode.py::test_flint_overlay_steps",
    "minicpm5/test_decode.py::test_minicpm5_overlay_steps", "gpt_oss/test_decode.py::test_gpt_oss_overlay_layers[swa]",
    "vision/test_ops.py::test_gemm[16-2-640-640-True-bf16]", "vision/test_ops.py::test_conv[16-1-640-640-True]",
    "vision/test_ops.py::test_norm[gnsilu-64-640-2-4]", "vision/test_ops.py::test_attention[16-80-2-2-False-8-False]",
    "vision/test_ops.py::test_gemm_rope", "vision/test_ops.py::test_attention_dense[5-0.83-16-0]",
    "qwen3vl/test_encoder.py::test_layer[nb1-l10]", "minicpmv/test_npu.py::test_app_image_prompt",
    "sd15/test_unet.py::test_resnet[8-1280-1280]",
)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Tests marked slow run on demand: with --run-slow, or when the -m expression selects them by their markers
    (``-m slow``, ``-m smoke``; not ``-m "not smoke"``, which selects unmarked tests too). A smoke entry that names no
    test of a collected file (a renamed parameter) is reported (``pytest_terminal_summary``). A --dump-designs run
    skips the tests marked npu_subprocess: their subprocesses would load models and run the NPU beside the dump's
    processes, and they build nothing in the test's process to dump."""
    hit: set[str] = set()
    for item in items:
        name = item.nodeid.removeprefix("tests/")
        for s in SMOKE:
            if name == s or name.startswith((s + "::", s + "[")):
                item.add_marker(pytest.mark.smoke)
                hit.add(s)
    files = {item.nodeid.removeprefix("tests/").split("::")[0] for item in items}
    _stale_smoke[:] = [s for s in SMOKE if s not in hit and s.split("::")[0] in files]
    if config.getoption("--dump-designs"):
        sub = pytest.mark.skip(reason="--dump-designs: the NPU in a subprocess")
        for item in items:
            if "npu_subprocess" in item.keywords:
                item.add_marker(sub)
    if config.getoption("--run-slow"):
        return
    chosen = None
    if expr := config.getoption("-m"):
        from _pytest.mark.expression import Expression

        compiled = Expression.compile(expr)
        if not compiled.evaluate(lambda name, /, **kwargs: False):  # (an unmarked test is not selected)
            chosen = compiled
    skip = pytest.mark.skip(reason="slow: run with --run-slow (or -m slow)")
    for item in items:
        if "slow" in item.keywords:
            names = {m.name for m in item.iter_markers()}
            if chosen is None or not chosen.evaluate(lambda name, /, **kwargs: name in names):  # noqa: B023
                item.add_marker(skip)


_stale_smoke: list[str] = []


# Parallel compilation ---------------------------------------------------------------------------
# Planning subprocesses run the selected tests (nothing built, no NPU; ARTLITE_COMPILE_JOBS processes, each a
# contiguous chunk of the tests of about equal time: rendering is Python) and stream their designs to a background
# build queue (artlite.precompile, ARTLITE_COMPILE_JOBS at a time) while the tests run here: their compile()
# finds the cache, or waits for the build of the same design in progress.

_precompiler: list[precompile.Precompiler] = []


def _chunks(ids: list[str], n: int, seconds: dict[str, float] | None = None) -> list[list[str]]:
    """``ids`` in about ``n`` contiguous chunks (a module's tests together: its fixtures set up once per chunk) of about
    equal ``seconds`` (an earlier run's per test; a test it lacks counts as their median), the longest first."""
    if not ids:
        return []
    known = sorted(seconds.values()) if seconds else []
    default = known[len(known) // 2] if known else 1.0
    est = [seconds.get(i, default) if seconds else 1.0 for i in ids]
    target = sum(est) / min(n, len(ids))
    chunks: list[list[str]] = []
    cur: list[str] = []
    t = 0.0
    for i, e in zip(ids, est):
        if cur and t + e / 2 > target:  # (a test goes where more than half of it fits)
            chunks.append(cur)
            cur, t = [], 0.0
        cur.append(i)
        t += e
    chunks.append(cur)
    cost = {i: e for i, e in zip(ids, est)}
    return sorted(chunks, key=lambda c: -sum(cost[i] for i in c))


def _test_record(name: str) -> dict[str, float]:
    """A record of the tests in the last --dump-designs runs (``dump_<name>.json`` in the cache's common directory):
    ``seconds`` (a test's rendering, what its planning takes too) or ``memory`` (its process's peak while it ran,
    ``_held``)."""
    from artlite import cache

    with contextlib.suppress(OSError, ValueError), open(cache.common(f"dump_{name}.json")) as f:
        return json.load(f)
    return {}


def _pytest_cmd(ids: list[str], *args: str) -> list[str]:
    """A pytest run of ``ids`` (selected here: the slow ones among them run)."""
    return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--run-slow", *args, *ids]


def pytest_collection_finish(session: pytest.Session) -> None:
    config = session.config
    if config.option.collectonly or planning.planning_active():
        return
    if (out := config.getoption("--dump-designs")) and not config.getoption("--dump-shard"):
        if parallel_compile.jobs() > 1:
            _dump_in_processes(session, out)
        return
    if config.getoption("--dump-designs") or parallel_compile.jobs() == 1 or settings.IGNORE_CACHE.get():
        return
    from _pytest.skipping import evaluate_skip_marks

    ids = [item.nodeid for item in session.items if not evaluate_skip_marks(item)]
    if ids:
        chunks = _chunks(ids, parallel_compile.jobs(), _test_record("seconds"))
        _precompiler.append(precompile.Precompiler([_pytest_cmd(c) for c in chunks], cwd=str(config.rootpath)))


def pytest_sessionfinish(session: pytest.Session) -> None:
    for pre in _precompiler:
        pre.close()
    if _dump_failed:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
    if _shard.path:
        _shard.sample()
        _shard.write()


def pytest_runtest_logstart(nodeid: str, location: tuple[str, int | None, str]) -> None:
    _shard.test = nodeid
    _shard.sample()


def pytest_runtest_logfinish(nodeid: str, location: tuple[str, int | None, str]) -> None:
    _shard.sample()
    _shard.test = ""


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    with _shard.lock:
        seconds = _shard.record["seconds"]
        seconds[report.nodeid] = seconds.get(report.nodeid, 0.0) + report.duration


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    if _stale_smoke and "smoke" in (terminalreporter.config.getoption("-m") or ""):
        terminalreporter.write_line(f"SMOKE entries naming no collected test: {', '.join(_stale_smoke)}", red=True)
    for pre in _precompiler:
        terminalreporter.write_line(
            f"artlite.precompile: {pre.queue.submitted} design(s) of the selected tests compiled in the "
            f"background ({settings.COMPILE_JOBS.name}={parallel_compile.jobs()}; {pre.queue.failed} failed)")
    for out in _dump_failed:
        terminalreporter.write_line(f"--dump-designs: a process failed:\n{out}", red=True)
    if _dump_runs:
        terminalreporter.write_line(f"--dump-designs: {_dump_runs[0]} test(s) dumped by {_dump_runs[1]} processes "
                                    f"({len(_dump_failed)} failed); the slowest:")
        for sec, first, last, n in _dump_slow:
            terminalreporter.write_line(f"  {sec:.0f} s: {n} test(s), {first} .. {last}")


# --dump-designs ---------------------------------------------------------------------------------

_dump_state: dict[str, object] = {"test": "", "lock": threading.Lock()}
_dump_failed: list[str] = []  # (the processes of a --dump-designs run that failed: their output's end)
_dump_runs: list[int] = []  # (tests, processes)
_dump_slow: list[tuple[float, str, str, int]] = []  # (seconds, first test, last test, tests) of its slowest processes

# (--dump-designs) the memory the processes leave free at their estimated peaks, the memory below which every one is
# stopped, and a test's peak where no earlier run measured it (bytes)
_DUMP_LEFT, _DUMP_MIN_FREE, _DUMP_TEST_MEMORY = 8 << 30, 4 << 30, 1 << 30


def _held(proc: "psutil.Process") -> int:
    """The memory a process and its descendants (render processes, tools) hold that the system cannot drop: their
    anonymous pages (Linux: the resident set less the pages it shares with files), private bytes (Windows), or their
    resident set (elsewhere)."""
    import psutil

    total = 0
    for p in [proc, *proc.children(recursive=True)]:
        with contextlib.suppress(psutil.Error):
            m = p.memory_info()
            total += m.rss - m.shared if sys.platform == "linux" else m.private if sys.platform == "win32" else m.rss
    return total


class _Shard:
    """(A process of a --dump-designs run) its tests' seconds and peak memory (``_held``, sampled four times a second and
    at each test's start and end), written to its ``--dump-shard`` file every 2 s and at its end: a process stopped on
    low memory leaves the record of its tests so far, the running one's peak too."""

    def __init__(self) -> None:
        self.path: str | None = None
        self.proc: psutil.Process | None = None
        self.test = ""
        self.record: dict[str, dict[str, float]] = {"seconds": {}, "memory": {}}
        self.lock = threading.Lock()

    def start(self, path: str) -> None:
        import psutil

        def run() -> None:
            for k in itertools.count(1):
                time.sleep(0.25)
                self.sample()
                if k % 8 == 0:
                    self.write()

        self.path, self.proc = path, psutil.Process()
        threading.Thread(target=run, name="dump-shard", daemon=True).start()

    def sample(self) -> None:
        if self.proc is None:
            return
        held = _held(self.proc)
        with self.lock:
            if test := self.test:
                memory = self.record["memory"]
                memory[test] = max(memory.get(test, 0), held)

    def write(self) -> None:
        assert self.path is not None
        with self.lock:
            with open(self.path + ".tmp", "w") as f:
                json.dump(self.record, f)
            os.replace(self.path + ".tmp", self.path)


_shard = _Shard()


def _dump_in_processes(session: pytest.Session, out: str) -> None:
    """--dump-designs in ARTLITE_COMPILE_JOBS processes at a time (rendering is Python: one design at a time per
    process), each a contiguous chunk of the selected tests, all dumping into ``out``; the tests here are then
    skipped. The chunks take about equal time by the tests' seconds in the last runs (``_test_record``:
    ``test_app_designs`` builds a whole app per test), the longest first. A chunk starts once its peak (its tests'
    largest in the last runs, ``_Shard``) and the running chunks' fit in the memory free at the start less
    ``_DUMP_LEFT``; one always runs. Each chunk's test ids stay in
    ``out/shards/<k>.txt`` until its process passes: a chunk that failed, or a run that a crash or a reboot stopped,
    leaves the ids to rerun (pytest's ``@FILE`` arguments), on the disk with the dump."""
    import subprocess
    import tempfile

    from _pytest.skipping import evaluate_skip_marks

    from artlite import cache, portable

    seconds, memory = _test_record("seconds"), _test_record("memory")
    ids = [item.nodeid for item in session.items if not evaluate_skip_marks(item)]
    chunks = _chunks(ids, 3 * parallel_compile.jobs(), seconds)  # (more chunks than processes: estimates miss)
    peak = [max(memory.get(i, _DUMP_TEST_MEMORY) for i in chunk) for chunk in chunks]
    shards = os.path.join(out, "shards")
    shutil.rmtree(shards, ignore_errors=True)
    os.makedirs(shards)
    for k, chunk in enumerate(chunks):  # (every chunk listed before any starts: a stopped run leaves them all)
        with open(os.path.join(shards, f"{k}.txt"), "w") as f:
            f.write("\n".join(chunk) + "\n")
    free = portable.available_memory()
    budget = float("inf") if free is None else free - _DUMP_LEFT
    procs: dict[int, subprocess.Popen | None] = {}  # (the running chunks' processes; None until it starts)
    admit = threading.Condition()  # (guards procs)
    low = threading.Event()  # (memory ran short: the processes stopped, the run failed)

    def run(k: int) -> tuple[float, str, str, int]:
        chunk = chunks[k]
        with admit:
            while not low.is_set() and procs and sum(peak[j] for j in procs) + peak[k] > budget:
                admit.wait(1.0)
            if low.is_set():
                return 0.0, chunk[0], chunk[-1], 0
            procs[k] = None
        t0, ids_path = time.monotonic(), os.path.join(shards, f"{k}.txt")
        with tempfile.TemporaryFile("w+") as log:  # (a file, not a pipe: no reader thread per process)
            p = subprocess.Popen(_pytest_cmd(chunk, "--dump-designs", out, "--dump-shard", os.path.join(shards, f"{k}.json")),
                                 cwd=str(session.config.rootpath), stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, text=True)
            with admit:
                procs[k] = p
            code = p.wait()
            with admit:
                del procs[k]
                admit.notify_all()
            log.seek(0)
            text = log.read()
        if code in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
            os.remove(ids_path)
        elif not low.is_set():
            _dump_failed.append(f"{text[-6000:].strip()}\n(its tests: @{ids_path})")
        return time.monotonic() - t0, chunk[0], chunk[-1], len(chunk)

    def watch() -> None:  # (the processes render only, no NPU context: stopped where memory runs short, before the
        # machine thrashes: no swap, and the dump may be on a tmpfs)
        while not done.is_set():
            if (free := portable.available_memory()) is not None and free < _DUMP_MIN_FREE:
                low.set()
                with admit:
                    for p in procs.values():
                        if p is not None:
                            p.kill()
                _dump_failed.append(f"memory below {_DUMP_MIN_FREE >> 30} GB available: the processes were stopped; "
                                    f"rerun with fewer of them ({settings.COMPILE_JOBS.name}) or fewer tests")
                return
            time.sleep(0.5)

    done = threading.Event()
    threading.Thread(target=watch, daemon=True).start()
    if chunks:
        _dump_slow[:] = sorted(parallel_compile.parallel_map(run, range(len(chunks))), reverse=True)[:3]
    done.set()
    for name in [n for n in os.listdir(shards) if n.endswith(".json")]:
        with contextlib.suppress(OSError, ValueError), open(os.path.join(shards, name)) as f:
            record = json.load(f)
            seconds |= record["seconds"]
            memory |= record["memory"]
        os.remove(os.path.join(shards, name))
    with contextlib.suppress(OSError):
        os.rmdir(shards)  # (empty: every chunk passed)
    for name, values in (("seconds", seconds), ("memory", memory)):
        path = cache.common(f"dump_{name}.json")
        with contextlib.suppress(OSError):
            with open(path + ".tmp", "w") as f:
                json.dump(values, f)
            os.replace(path + ".tmp", path)
    _dump_runs[:] = [len(ids), len(chunks)]
    skip = pytest.mark.skip(reason="--dump-designs: dumped by its processes")
    for item in session.items:
        item.add_marker(skip)


def _dump(out: str, op: object) -> None:
    """An operator's kernel source and design, or a fused ELF's (its translation unit and fused design)."""
    from artlite.operators.fused.elf import FusedElf

    if isinstance(op, FusedElf):
        spec = op.build_spec()
        src, text = spec.source or "", spec.design
    else:
        ks = op.kernel_source()
        src, text = ks.text if ks is not None else "", op.design_text()
    name = f"{type(op).__name__}_{hashlib.sha256((src + text).encode()).hexdigest()[:16]}"
    with _dump_state["lock"]:
        for ext, content in ((".cc", src), (".json", text)):
            path = os.path.join(out, name + ext)
            if not os.path.exists(path):  # (named by content; another process may write it at once: replaced whole)
                tmp = f"{path}.{os.getpid()}.tmp"
                with open(tmp, "w") as f:
                    f.write(content)
                os.replace(tmp, path)
        with open(os.path.join(out, "index.jsonl"), "a") as f:
            f.write(json.dumps({"test": _dump_state["test"], "op": type(op).__name__, "design": name}) + "\n")


def pytest_report_header(config: pytest.Config) -> str | None:
    from models.hostenv import stale_toolchain

    return f"WARNING: {stale}" if (stale := stale_toolchain()) else None


def pytest_configure(config: pytest.Config) -> None:
    from artlite.backend import stale_native

    if stale := stale_native():  # (the tests would test the previous native code: packers, dequantization, the shim)
        raise pytest.UsageError(stale)
    if config.getoption("--refresh-refs"):
        from . import common

        common.REFRESH_REFS = True
    out = config.getoption("--dump-designs")
    if not out:
        return
    if path := config.getoption("--dump-shard"):
        _shard.start(path)
    from artlite.operators.base import ArtcOperator
    from artlite.operators.fused.elf import FusedElf

    os.makedirs(out, exist_ok=True)

    def compile_all(operators: list[ArtcOperator | FusedElf], **kwargs: object) -> None:
        for op in operators:
            for one in op.operators if isinstance(op, FusedElf) else [op]:
                _dump(out, one)
            if isinstance(op, FusedElf):
                _dump(out, op)
        pytest.skip("--dump-designs")

    def compile_op(self: ArtcOperator, *args: object, **kwargs: object) -> None:
        compile_all([self])

    def compile_fused(self: FusedElf) -> None:
        compile_all([self])

    ArtcOperator.compile = compile_op
    FusedElf.compile = compile_fused
    parallel_compile.compile_all = compile_all


def pytest_runtest_setup(item: pytest.Item) -> None:
    from .goldens import runner

    _dump_state["test"] = item.nodeid
    runner.USED.clear()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo) -> pytest.TestReport:
    report = yield
    if report.failed:  # (a rebuilt llama.cpp recomputes the goldens: the builds and dates of those this test used)
        from .goldens import runner

        if runner.USED:
            report.sections.append(("llama.cpp goldens", "\n".join(
                f"{os.path.relpath(p, os.path.dirname(os.path.dirname(p)))}: "
                f"{'(this test) ' if new else ''}{runner.provenance(p)}" for p, new in runner.USED)))
    return report
