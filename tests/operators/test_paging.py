"""Code pages (artlite.operators.paging): the linker's checks, and paging on every core of the array by both transports.

The probe design: each core runs a resident main over a ring of ``NS`` L1 slots that its row's broadcast stream fills
(shim MM2S 1 of columns 0, 2, 4, 6 -> the row's 8 cores); a slot is a command ([kind, x, page]: kind 1 calls the loaded
page's entry with x, kind 2 first loads page ``page`` unless loaded) or, self-DMA, at ring position 0 the first of a
page's ``NS`` slots, which the core's MM2S 1 streams into its own TileControl (``paging.loop_flow``) while it sleeps in
``pg_self``. Memtile: a column's 4 cores request their pages from a store in their memtile (``paging.Store``, MM2S
``PCH``), a request of each in flight on one channel. Results in a pinned buffer (``RES``): y, the command count, the
page count, ``get_coreid()``, the state's page id."""

from typing import ClassVar

import numpy as np
import pytest

from artlite import txn
from artlite.array.model import MemType
from artlite.build_dir import Build
from artlite.iron import MM2S, S2MM, Bd, Buffer, DmaChannel, Flow, Kernel, Lock, Program, Runtime, TileDma, Worker
from artlite.iron.device import Tile
from artlite.iron.taplib import TensorAccessPattern as TAP
from artlite.iron.types import array
from artlite.npu_regs import CORE, EVENT_INSTR_0, EVENT_INSTR_1, ctrl_word
from artlite.operators import cdo, paging
from artlite.operators.base import ArgDirection, ArgSpec, ArtcOperator
from artlite.operators.kernel_source import kernel_prefix
from artlite.operators.templating import JINJA_ENV
from artlite.overlay import OverlayDevice, Transaction

ROWS = 4
B_SHIM = (0, 2, 4, 6)
NS, SW = 5, 1440  # (slots in a core's ring, words per slot: sd15's B slot)
SLOTS, ST, RES = 0x8000, 0x7F00, 0x7E00  # (L1 byte offsets: the ring, the pager's state words, the results)
LE, LF, LS, LD, LW = range(5)  # (core locks: ring slots empty / full, MM2S send / done, the pager's wake)
STACK = 1024
CHAIN = 700  # (statements of the big page's entry)
PCH, PBD0, STORE, STORE_BYTES = 5, 24, 0x40000, 0x20000  # (memtile: the page channel, its first BD, the store)
PAGE_ID, REQ_ID = (9, 10, 11, 12), (13, 14, 15, 16)  # (memtile: per core row its pages' and requests' stream ids)
PAGES = ("a", "b", "big")
STEM = "pgt"
P = kernel_prefix(STEM)

_SRC = r"""
{{ pager }}

// the pages' entries (only the pager's state words reach them)
int32_t {{ p }}_pg_a(int32_t x) { return x * 3 + 1; }
int32_t {{ p }}_pg_b(int32_t x) {
{% if variant == "reach" %}
  {{ p }}_pg_self();
{% endif %}
{% if variant == "data" %}
  switch (x & 7) {
  case 0: return x * 5 + 7;
  case 1: return x - 3;
  case 2: return x * 9;
  case 3: return x ^ 0x55;
  case 4: return x + 11;
  case 5: return x * x;
  case 6: return x >> 2;
  default: return 1 - x;
  }
{% endif %}
  return x * 5 + 7;
}
int32_t {{ p }}_pg_big(int32_t x) {
{% for k in range(chain) %}
  x = x * {{ 3 + k % 5 }} + {{ k }};
  x ^= x >> {{ 1 + k % 7 }};
{% endfor %}
  return x;
}

// (resident) the loaded page's entry 0
__attribute__((noinline)) int32_t {{ p }}_call(const volatile int32_t *st, int32_t x) {
  return ((int32_t (*)(int32_t))(intptr_t)st[1])(x);
}
{% if transport == "memtile" %}

// (resident) page ``page`` into program memory unless the state names it: the request of this core's row
__attribute__((noinline)) void {{ p }}_pg_need(const volatile int32_t *st, int page) {
  if (st[0] == page)
    return;
  const int r = (get_coreid() & 31) - 2;
  const int32_t hdr = r == 0 ? (int32_t){{ hdr[0] }}u : r == 1 ? (int32_t){{ hdr[1] }}u : r == 2 ? (int32_t){{ hdr[2] }}u
                                                                                        : (int32_t){{ hdr[3] }}u;
  event0();
{% if variant == "check" %}
  {{ p }}_pg_fill();
{% endif %}
  {{ p }}_pg_request(hdr, (int32_t){{ ctl }}u, {{ bd0 }} + r * {{ npages }} + page - 1);
  event1();
}
{% endif %}

extern "C" {

void {{ p }}_main(int32_t *slots, int32_t *res, int32_t *st) {
  res[3] = get_coreid();
  int pos = 0, seq = 0, pages = 0;
  for (;;) {
    acquire_greater_equal({{ L + LF }}, 1);
    volatile int32_t *b = slots + pos * {{ SW }};
{% if transport == "self" %}
    if (b[0] == (int32_t){{ header }}u) {  // (a page: the ring's NS slots from position 0)
{% if variant == "acq" %}
      acquire_greater_equal({{ L + LW }}, 0);
{% endif %}
      acquire_greater_equal({{ L + LF }}, {{ NS - 1 }});
      event0();
      {{ p }}_pg_self();
      event1();
      acquire_greater_equal({{ L + LD }}, {{ NS }});
      release({{ L + LE }}, {{ NS }});
      res[2] = ++pages;
      continue;
    }
{% endif %}
    const int k = b[0], x = b[1], page = b[2];
    release({{ L + LE }}, 1);
    pos = pos + 1 == {{ NS }} ? 0 : pos + 1;
    if (k == 0)
      continue;
{% if transport == "memtile" %}
    if (k == 2) {
      {{ p }}_pg_need((const volatile int32_t *)st, page);
      res[2] = ++pages;
    }
{% endif %}
{% if variant == "check" %}
    if (k == 3 || k == 4) {  // (the loaded page's entry b[3]; 4: whether it has one, pg_word)
      const int32_t w = st[1 + b[3]];
      if (k == 4)
        res[5] = w == (int32_t)(intptr_t)&{{ p }}_pg_none ? 0 : w;
      else
        res[b[3] ? 0 : 6] = ((int32_t (*)(int32_t))(intptr_t)w)(x);
      res[1] = ++seq;
      continue;
    }
{% endif %}
    res[0] = {{ p }}_call((const volatile int32_t *)st, x);
    res[1] = ++seq;
    res[4] = st[0];
  }
}

}  // extern "C"
"""


def big(x: int, chain: int = CHAIN) -> int:
    """The big page's function on the host (int32 wrap-around, arithmetic shifts)."""
    x = np.int32(x)
    with np.errstate(over="ignore"):
        for k in range(chain):
            x = np.int32(x * np.int32(3 + k % 5) + np.int32(k))
            x = np.int32(x ^ (x >> np.int32(1 + k % 7)))
    return int(x)


class PagingProbe(ArtcOperator):
    """The probe design on ``cols`` columns (the module docstring); ``variant``: a kernel the linker must refuse
    ("reach": a page calls the pager, "data": a page with a jump table, "acq": the wake lock acquired outside the
    pager), or "check" (memtile, ``PageSpec.check``: command kind 3 calls the loaded page's entry ``b[3]``, kind 4
    reads its word as ``pg_word`` does)."""

    ENDPOINTS: ClassVar[dict[str, tuple[int, int]]] = {}
    BD_BASE: ClassVar[dict[str, int]] = {}

    def __init__(self, *, cols: int = 8, variant: str = "", chain: int = CHAIN, transport: str = "self"):
        assert transport in ("self", "memtile")
        self.cols, self.variant, self.chain, self.transport = cols, variant, chain, transport
        super().__init__()

    def get_kernel_src(self) -> str:
        mem = self.transport == "memtile"
        check = 0x70000 + ST if self.variant == "check" else None
        pager = paging.source(P, wake=LW, request=True, check=check) if mem else \
            paging.source(P, wake=LW, send=LS, nslots=NS)
        req = [paging.request(stream_id=i, channel=PCH) for i in REQ_ID]
        return JINJA_ENV.from_string(_SRC).render(p=P, pager=pager, variant=self.variant, chain=self.chain, SW=SW, NS=NS,
                                                  L=paging.LOCK_BASE, LE=LE, LF=LF, LD=LD, LW=LW,
                                                  header=paging.header(), transport=self.transport,
                                                  hdr=[h for h, _ in req], ctl=req[0][1], bd0=PBD0,
                                                  npages=len(PAGES))

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec(ArgDirection.IN, (1024,), np.int32), ArgSpec(ArgDirection.OUT, (1024,), np.int32)]

    def check_endpoints(self, insts: np.ndarray) -> None:
        pass

    def get_design(self):
        i32 = np.int32

        def ty(n: int) -> MemType:
            return array((n,), i32)

        k = Kernel(f"{P}_main", [ty(NS * SW), ty(16), ty(16)])
        shims = [Tile(c, 0) for c in range(self.cols)]
        cores = [[Tile(c, r + 2) for r in range(ROWS)] for c in range(self.cols)]
        b = [Flow(shims[B_SHIM[r] % self.cols], [cores[c][r] for c in range(self.cols)], src_channel=1, name=f"pgt_b{r}")
             for r in range(ROWS)] if self.cols > 1 else \
            [Flow(shims[0], cores[0][r], src_channel=1 if r % 2 else 0, name=f"pgt_b{r}") for r in range(2)]
        flows = list(b)
        dmas, workers, rt_locks = [], [], []
        for c in range(self.cols):
            for r in range(ROWS if self.cols > 1 else 2):
                t = cores[c][r]
                ring = Buffer(type=ty(NS * SW), tile=t, name=f"pgt_ring{c}_{r}", address=SLOTS)
                res = Buffer(type=ty(16), tile=t, name=f"pgt_res{c}_{r}", address=RES)
                st = Buffer(type=ty(16), tile=t, name=f"pgt_st{c}_{r}", address=ST)
                le = Lock(t, lock_id=LE, init=NS, name=f"pgt_le{c}_{r}")
                lf = Lock(t, lock_id=LF, init=0, name=f"pgt_lf{c}_{r}")
                ls = Lock(t, lock_id=LS, init=0, name=f"pgt_ls{c}_{r}")
                ld = Lock(t, lock_id=LD, init=0, name=f"pgt_ld{c}_{r}")
                rt_locks.append(Lock(t, lock_id=LW, init=0, name=f"pgt_lw{c}_{r}"))

                def part(j: int) -> TAP:
                    return TAP((NS * SW,), j * SW, [SW], [1])
                chans = [DmaChannel(S2MM, b[r].endpoint(t),
                                    [Bd(ring, tap=part(j), acquire=le, release=lf) for j in range(NS)])]
                if self.transport == "self":
                    flows.append(paging.loop_flow(t))
                    chans.append(DmaChannel(MM2S, 1, [Bd(ring, tap=part(j), acquire=ls, release=ld) for j in range(NS)]))
                else:
                    mem = Tile(c, 1)
                    flows += [paging.page_flow(mem, t, channel=PCH, stream_id=PAGE_ID[r]),
                              paging.request_flow(t, mem, stream_id=REQ_ID[r])]
                dmas.append(TileDma(t, chans))

                def fn(ri, rs, s, kk):
                    kk(ri, rs, s)
                workers.append(Worker(fn, [ring, res, st, k], tile=t, stack_size=STACK, while_true=False))
        ty_arg = array((1024,), i32)

        def seq(X, Y):
            for f in b:
                f.fill(X, tap=TAP((1024,), 0, [1, 1, 1, 64], [0, 0, 0, 1]))
        rt = Runtime(seq, [ty_arg, ty_arg])
        for f in flows:
            rt.add_flow(f)
        for d in dmas:
            rt.add_tile_dma(d)
        for lock in rt_locks:
            rt.add_lock(lock)
        return Program(rt, workers=workers).resolve_program()


def _built(op: ArtcOperator) -> Build:
    return op.program.build


def _link(op: PagingProbe) -> paging.Pager:
    cores = [(c, r + 2) for c in range(op.cols) for r in range(ROWS if op.cols > 1 else 2)]
    return paging.link(_built(op), pages={n: (f"{P}_pg_{n}",) for n in PAGES},
                       pager=f"{P}_pg_self" if op.transport == "self" else f"{P}_pg_request",
                       calls={f"{P}_call": tuple(f"{P}_pg_{n}" for n in PAGES)}, roots=(f"{P}_main",), stack=STACK,
                       cores=cores, state=ST, wake=LW, check=op.variant == "check")


def _compiled(op: PagingProbe) -> PagingProbe:
    op.compile()
    return op


@pytest.fixture(scope="module")
def probe() -> PagingProbe:
    return _compiled(PagingProbe())


def test_link(probe: PagingProbe) -> None:
    """Every page at the slot (where the crt's startup code was), inside program memory, its entry first."""
    pg = _link(probe)
    assert set(pg.pages) == {"a", "b", "big"}
    for name, page in pg.pages.items():
        assert page.entries[0] >= pg.slot and pg.slot + page.nbytes <= paging.PM_BYTES, name
    assert pg.pages["big"].nbytes > 10 * 1024, pg.pages["big"].nbytes  # (the test reaches far into program memory)
    s = pg.slots("big", words=SW, n=NS)
    assert s.size == NS * SW and s[0] == paging.header()
    with pytest.raises(paging.PagingError, match="does not fit"):
        pg.slots("big", words=SW, n=2)


def test_link_drops_optional(capsys: pytest.CaptureFixture[str]) -> None:
    """An optional entry that does not fit in program memory with its page is left out of it (its state word 0, the
    caller's own code instead), kept in ``Pager.dropped`` and reported (compile only: a big entry past the slot)."""
    op = _compiled(PagingProbe(cols=1, chain=1400))
    entries = {n: (f"{P}_pg_{n}",) for n in ("a", "b")}
    pg = paging.link(_built(op), pages={"a": (*entries["a"], f"{P}_pg_big"), "b": entries["b"]},
                     pager=f"{P}_pg_self", calls={f"{P}_call": (f"{P}_pg_a", f"{P}_pg_b", f"{P}_pg_big")},
                     roots=(f"{P}_main",), stack=STACK, cores=[(0, 2), (0, 3)], state=ST, wake=LW,
                     optional=(f"{P}_pg_big",))
    (drop,) = pg.dropped["a"]
    assert set(pg.dropped) == {"a"} and paging.symbol([drop], f"{P}_pg_big") == drop
    assert pg.pages["a"].entries[1:] == (0,) and paging.symbol([pg.pages["a"].names[0]], f"{P}_pg_a")
    assert "leaves out its optional entries" in capsys.readouterr().err
    with pytest.raises(paging.PagingError, match="will not fit"):  # (not optional: the link fails, naming the code)
        paging.link(_built(op), pages={"big": (f"{P}_pg_big",)}, pager=f"{P}_pg_self",
                    calls={f"{P}_call": (f"{P}_pg_big",)}, roots=(f"{P}_main",), stack=STACK, cores=[(0, 2), (0, 3)],
                    state=ST, wake=LW)


@pytest.mark.parametrize("variant, message", [("reach", "reaches the pager"), ("data", "needs data"),
                                              ("acq", "wake lock 4 acquired in")])
def test_link_refuses(variant: str, message: str) -> None:
    """The linker refuses a page that calls the pager, a page that needs data, a wake lock acquired outside the
    pager (compile only: a one-column design)."""
    op = _compiled(PagingProbe(cols=1, variant=variant, chain=4))
    with pytest.raises(paging.PagingError, match=message):
        _link(op)


class _Bench:
    """The probe on the NPU: row streams of slots from one host buffer, the cores' results."""

    def __init__(self, op: PagingProbe, beside: OverlayDevice | None = None):
        self.op, self.dev = op, OverlayDevice(op, beside=beside)
        self.dev.alloc("src", 8 << 20)
        self.tiles = [(c, r + 2) for c in range(op.cols) for r in range(ROWS)]

    def run(self, slots: list[np.ndarray], *, counters: bool = False) -> None:
        img = np.concatenate(slots).astype(np.uint32)
        assert img.size % (NS * SW) == 0, "a stream of whole rings (pages at ring position 0)"
        self.dev.view("src")[:img.nbytes] = img.view(np.uint8)
        self.dev.flush("src", 0, img.nbytes)
        t = txn.Txn()
        if counters:  # (counter 0: cycles from event0 to event1)
            for c, r in self.tiles:
                t.write32(txn.tile_address(c, r, CORE.ctrl[0]), ctrl_word((EVENT_INSTR_0, EVENT_INSTR_1)))
        for col in B_SHIM:
            t.token_controller(col, txn.MM2S, 1)
            t.shim_task(col, txn.MM2S, 1, 1, address=self.dev.address("src"), nbytes=img.nbytes, token=True)
        for col in B_SHIM:
            t.sync(col=col, direction=txn.MM2S, channel=1)
        self.dev.dispatch(Transaction(self.dev, t.words()))

    def reg(self, c: int, r: int, addr: int) -> int:
        try:
            return self.op.program.context.read_aie_reg(c, r, addr) & 0xFFFFFFFF
        except NotImplementedError as e:  # (a driver that reads no AIE tiles: Linux's own)
            pytest.skip(str(e))

    def res(self, k: int) -> list[int]:
        return [self.reg(c, r, RES + 4 * k) for c, r in self.tiles]

    def ended(self, n: int) -> bool:
        """Whether every core has run n commands since its configuration (waits for them: a run ends with its streams)."""
        return any(self.res(1) == [n] * len(self.tiles) for _ in range(100))

    def cycles(self) -> np.ndarray:
        return np.array([self.reg(c, r, CORE.address(0)) for c, r in self.tiles], np.int64)


def _cmd(x: int, kind: int = 1, page: int = 0, entry: int = 0) -> np.ndarray:
    s = np.zeros(SW, np.uint32)
    s[0], s[1], s[2], s[3] = kind, np.uint32(np.int32(x).view(np.uint32)), page, entry
    return s


def _cmds(*xs: int) -> list[np.ndarray]:
    """Commands padded with NOPs to a whole ring."""
    out = [_cmd(x) for x in xs]
    return out + [_cmd(0, 0)] * (-len(out) % NS)


@pytest.fixture(scope="module")
def bench(probe: PagingProbe) -> _Bench:
    return _Bench(probe)


def test_self_dma(probe: PagingProbe, bench: _Bench) -> None:
    """Every core pages its own code: two pages in turn (64 times), the big page, a page written up to the last word
    of program memory; the cycles of a page (pg_self's window)."""
    pg = _link(probe)
    ring = {n: pg.slots(n, words=SW, n=NS) for n in pg.pages}
    bench.run([ring["a"], *_cmds(10)])
    assert bench.res(0) == [31] * 32 and bench.res(4) == [pg.page_id("a")] * 32
    assert bench.res(3) == [c << 16 | r for c, r in bench.tiles]  # (get_coreid)
    stream = []
    for i in range(64):
        stream += [ring["a" if i % 2 else "b"], *_cmds(100 + i)]
    pages0 = bench.res(2)
    c0 = bench.cycles()
    bench.run(stream, counters=True)
    per = float(np.median((bench.cycles() - c0) % (1 << 32))) / 64
    assert bench.res(0) == [3 * 163 + 1] * 32 and [p - q for p, q in zip(bench.res(2), pages0)] == [64] * 32
    bench.run([ring["big"], *_cmds(5, -77)])
    assert bench.res(0) == [big(-77) & 0xFFFFFFFF] * 32 and bench.res(4) == [pg.page_id("big")] * 32
    # page "a" padded to the end of program memory: its last packets write the last program word
    a = pg.pages["a"]
    full = paging.Pager(pg.slot, pg.state, pg.wake, pg.stream_id,
                        {"a": paging.Page(np.concatenate([a.code, np.full((paging.PM_BYTES - pg.slot - a.nbytes) // 4,
                                                                          0xFFFFFFFF, np.uint32)]), a.entries)})
    bench.run([full.slots("a", words=SW, n=NS), *_cmds(-4)])
    assert bench.res(0) == [-11 & 0xFFFFFFFF] * 32
    print(f"\nslot {pg.slot:#x}; pages {', '.join(f'{n} {p.nbytes} B' for n, p in pg.pages.items())}; "
          f"a page of {NS} slots ({4 * NS * SW} B): {per:.0f} cycles")
    assert per < 3 * NS * SW * 4 / 2.4, per  # (~2.4 B / cycle: 12000 cycles for 5 slots of 5760 B)


def test_entries_resident_refused(probe: PagingProbe) -> None:
    """A resident function cannot be a page entry."""
    with pytest.raises(paging.PagingError, match="is resident"):
        paging.link(_built(probe), pages={"x": (f"{P}_call",)}, pager=f"{P}_pg_self", calls={f"{P}_main": (f"{P}_call",)},
                    roots=(f"{P}_main",), stack=STACK, cores=[(0, 2)], state=ST, wake=LW)




@pytest.fixture(scope="module")
def mprobe() -> PagingProbe:
    return _compiled(PagingProbe(transport="memtile"))


def test_memtile(mprobe: PagingProbe) -> None:
    """Every core pages its own code from a store in its memtile (the 4 cores of a column on one MM2S channel, a
    request each in flight): two pages in turn (64 times), the big page; a store that is none of the design's
    configuration (its BDs, channel, bytes); the cycles of a request to the page's code."""
    import dataclasses
    pg = _link(mprobe)
    store = paging.Store(base=STORE, size=STORE_BYTES, channel=PCH, bd0=PBD0,
                         pagers=tuple(dataclasses.replace(pg, stream_id=i) for i in PAGE_ID))
    store.check(cdo.values(_built(mprobe).pdi()), range(mprobe.cols))
    assert [store.bd(k, n) for k in range(4) for n in PAGES] == list(range(PBD0, PBD0 + 4 * len(PAGES)))
    bench = _Bench(mprobe)
    t = txn.Txn()
    store.load(t, range(mprobe.cols))
    bench.dev.dispatch(Transaction(bench.dev, t.words()))
    page = {n: pg.page_id(n) for n in PAGES}

    def cmds(*xs: tuple[int, str]) -> list[np.ndarray]:
        out = [_cmd(x, 2, page[n]) for x, n in xs]
        return out + [_cmd(0, 0)] * (-len(out) % NS)
    bench.run(cmds((10, "a")))
    assert bench.res(0) == [31] * 32 and bench.res(4) == [page["a"]] * 32
    c0 = bench.cycles()
    bench.run(cmds(*[(100 + i, "a" if i % 2 else "b") for i in range(64)]), counters=True)
    per = float(np.median((bench.cycles() - c0) % (1 << 32))) / 64
    assert bench.res(0) == [3 * 163 + 1] * 32
    bench.run(cmds((-77, "big"), (5, "big")))
    assert bench.res(0) == [big(5) & 0xFFFFFFFF] * 32 and bench.res(4) == [page["big"]] * 32
    c0 = bench.cycles()
    bench.run(cmds((1, "a"), (2, "big")), counters=True)
    per_big = float(np.median((bench.cycles() - c0) % (1 << 32)))
    print(f"\nstore {store.nbytes} B per column; a 32-B page {per:.0f} cycles from the request, the a and big pages "
          f"({pg.pages['big'].nbytes} B) {per_big:.0f}")


def test_turns(probe: PagingProbe) -> None:
    """The two transports' designs in one hardware context (``artlite.swap``), a dispatch of each in turn, and where the
    context may have come back with the first one's configuration (``stale``): the results of each, its store's pages (the
    prologue's, in the swap's packets) and its cores' state words as if it ran alone."""
    import dataclasses
    op = _compiled(PagingProbe(transport="memtile", chain=CHAIN - 1))  # (no other test's program)
    one = _Bench(probe)
    two = _Bench(op, beside=one.dev)
    assert two.dev.open() is not one.dev.open() and op.program.context is probe.program.context
    pages, pg = _link(probe), _link(op)
    store = paging.Store(base=STORE, size=STORE_BYTES, channel=PCH, bd0=PBD0,
                         pagers=tuple(dataclasses.replace(pg, stream_id=i) for i in PAGE_ID))
    t = txn.Txn()
    store.load(t, range(op.cols))
    for c, r in two.tiles:
        t.write32(txn.tile_address(c, r, ST), 0)
    two.dev.set_prologue(t.words())
    ring = {n: pages.slots(n, words=SW, n=NS) for n in pages.pages}
    for i in range(24):
        name = "ab"[i % 2]
        if i % 5 == 4:
            one.dev.stale = True
        one.run([ring[name], *_cmds(i, i + 1)])
        assert one.ended(2), i  # (the count starts over with the configuration)
        assert one.res(0) == [3 * i + 4 if name == "a" else 5 * i + 12] * 32 and one.res(2) == [1] * 32, i
        for _ in range(1 + i % 2):  # (once more without a swap)
            two.run([_cmd(i, 2, pg.page_id("big")), _cmd(i, 2, pg.page_id(name))] + [_cmd(0, 0)] * (NS - 2))
        assert two.ended(2 * (1 + i % 2)), i
        assert two.res(0) == [3 * i + 1 if name == "a" else 5 * i + 7] * 32 and two.res(4) == [pg.page_id(name)] * 32, i


def test_memtile_check() -> None:
    """``PageSpec.check``: a call of an entry the loaded page lacks goes to ``pg_none`` (returns 0), which leaves the
    page's id in the trap word (the last such call's) for ``traps``; ``pg_word`` reads its word as 0."""
    import dataclasses
    op = _compiled(PagingProbe(transport="memtile", variant="check", chain=4))
    pg = _link(op)
    store = paging.Store(base=STORE, size=STORE_BYTES, channel=PCH, bd0=PBD0,
                         pagers=tuple(dataclasses.replace(pg, stream_id=i) for i in PAGE_ID))
    bench = _Bench(op)
    t = txn.Txn()
    store.load(t, range(op.cols))
    for c, r in bench.tiles:
        t.write32(txn.tile_address(c, r, ST + 4 * paging.STATE_WORDS), 0)
    bench.dev.dispatch(Transaction(bench.dev, t.words()))
    a, b = pg.page_id("a"), pg.page_id("b")
    n = len(bench.tiles)
    bench.run([_cmd(10, 2, a), _cmd(20, 3, a, 0), _cmd(30, 4, a, 1), _cmd(40, 3, a, 1), _cmd(0, 2, b)])
    assert bench.res(1) == [5] * n and bench.res(0) == [7] * n and bench.res(5) == [0] * n  # (b(0); pg_word<1>: 0)
    assert bench.res(6) == [61] * n  # (a(20): entry 0's word)
    assert [bench.reg(c, r, ST + 4 * paging.STATE_WORDS) for c, r in bench.tiles] == [0x80000000 | a] * n
    msgs = paging.traps(bench.reg, [dataclasses.replace(pg, cores=tuple(bench.tiles))])
    assert len(msgs) == n and msgs[0] == f"core (0, 2) called an entry that page {a} (a) lacks: it has " \
        f"{pg.pages['a'].names[0]}", msgs[0]
