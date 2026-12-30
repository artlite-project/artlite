"""The design of a fused ELF: its operators' devices side by side in one module, and a main program (``model.Main``) whose
entries run the operators' runtime sequences in order on views of main's arguments. The array is configured whenever the
device changes, in a library at every entry.

In a library, operators whose devices are equal apart from their runtime sequences share the first one's device (each
keeps its sequence, renamed): one array design compiled, not one per operator.
"""

from collections.abc import Sequence
from typing import NamedTuple

from ...array import model as M
from ..base import ArtcOperator
from .layout import distinct

_ELEM = 2  # bytes of main's argument elements (bf16)


class Arg(NamedTuple):
    """Where an operator's runtime-sequence argument lies in main's arguments."""

    index: int  # main's argument
    offset: int  # bytes
    nbytes: int


def without_sequences(text: str) -> str:
    """A design's text without its runtime sequences."""
    module = M.loads(text)
    for device in module.devices:
        device.sequences = []
    return M.dumps(module)


def device_names(ops: Sequence[ArtcOperator]) -> dict[int, str]:
    """Each distinct operator's device in the fused design (by id): ``op<i>_<class>``, in the runlist's order of first
    use (a library's operator may run on an equal operator's device: ``Library._configured``)."""
    return {id(op): f"op{i}_{type(op).__name__}" for i, op in enumerate(ops)}


def render(entries: Sequence[tuple[ArtcOperator, Sequence[Arg]]], *, arg_bytes: Sequence[int], library: bool,
           expand: bool = True) -> str:
    """The fused design's text of ``entries`` (an operator and where its arguments lie, per run). ``arg_bytes``: the
    sizes of main's arguments; ``expand``: ``model.Main.expand``."""
    from ... import parallel_compile

    ops = distinct(op for op, _ in entries)
    names = device_names(ops)
    parallel_compile.render_designs(ops)

    fused = M.Module()
    params: dict[str, M.Param] = {}
    hosts: dict[str, M.Device] = {}  # a design apart from its sequence -> the device that holds it
    of_name: dict[str, tuple[M.Device, M.Sequence]] = {}  # operator's name -> its device and its sequence
    for op in ops:
        name = names[id(op)]
        module = M.loads(op.design_text())
        if len(module.devices) != 1 or len(module.devices[0].sequences) != 1:
            raise ValueError(f"{name}: expected one device with one runtime sequence")
        device, = module.devices
        for param in module.params:
            if params.setdefault(param.name, param) != param:
                raise ValueError(f"{param.name}: different declarations ({params[param.name]}, {param})")
        sequence, = device.sequences
        device.sequences = []
        key = M.dumps(module) if library else name
        host = hosts.get(key)
        if host is None:
            host = hosts[key] = device
            host.name = name
            fused.devices.append(host)
        else:
            sequence.name = f"sequence_{name}"
        host.sequences.append(sequence)
        of_name[name] = host, sequence
    fused.params = list(params.values())

    runs = []
    for op, args in entries:
        name = names[id(op)]
        device, sequence = of_name[name]
        for memtype, arg in zip(sequence.args, args, strict=True):
            if memtype.nbytes > arg.nbytes:
                raise ValueError(f"an argument of {memtype.nbytes} bytes in a buffer of {arg.nbytes}")
        runs.append(M.Entry(device.name, sequence.name, [(a.index, a.offset // _ELEM * _ELEM) for a in args]))
    fused.main = M.Main([max(n, _ELEM) // _ELEM * _ELEM for n in arg_bytes], runs, library, expand)
    return M.dumps(fused)
