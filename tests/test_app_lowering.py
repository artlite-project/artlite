"""Every design of every app (``apps.APPS``: rendered from the test skeletons, no model files, no NPU) through the builder's
stages but the compiler's: the split design to locks, BDs and streams, the switches, the cores' C++, the buffers' addresses,
the array's configuration and the runtime sequences. What a stage cannot do it raises; the builds and the models' tests
check that what it did is right."""

import pytest

from artlite.array import alloc, config, cores, lower, model, route, sequence
from artlite.decode.route import CTL_ARB
from artlite.operators.fused.elf import FusedElf

from . import apps

NO_DATA = alloc.StaticData(data=(0, 1), banks=((0, 1),) * 4)  # (of kernels without static data)


def stages(text: str, *, library: bool) -> None:
    """``library``: the design is an item of a library, whose main program gives its sequence the arguments."""
    module = lower.lower(model.loads(text))
    cores.source(module)
    for d in module.devices:
        route.route(d)
        taken = {b.tile for b in d.switchboxes for *_, amsels, _ in b.masters if (CTL_ARB, 0) in amsels and not b.tile[1]}
        assert not taken, f"{d.name}: streams on the arbiter of the control packets (``decode.route``): shims {taken}"
        alloc.assign(d, {c.tile: NO_DATA for c in d.cores})
        config.configure(d, {})
        for s in d.sequences:
            sequence.sequence_ops(d, s, module.params, args=[(i, 0) for i in range(len(s.args))] if library else None)


@pytest.mark.parametrize("app", apps.APPS)
def test_app(app: str) -> None:
    seen = set()
    with apps.unbuilt(app) as built:
        for design in built.designs:
            fused = isinstance(design, FusedElf)
            for op in design.operators if fused else [design]:
                if id(op) in seen:
                    continue
                seen.add(id(op))
                stages(op.design_text(), library=fused)
