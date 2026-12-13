"""``region_struct``: the structs it emits compile with Peano, their static_asserts holding every offset and the size
(no NPU)."""

import os
import subprocess
import tempfile

import pytest

from artlite.operators import toolchain
from artlite.operators.util import region_struct

CASES = {  # id: offsets, types
    "arrays": ({"st": 0, "y": 64, "size": 192}, {"st": "int32_t", "y": "float"}),
    "panels-padded": ({"pp": 0, "x": 256, "size": 320}, {"pp": "al::panel", "x": "bfloat16"}),
    "views": ({"pp": 0, "kb": 256, "size": 512}, {"pp": {"p": "al::panel", "bytes": "uint8_t"},
                                                  "kb": {"p": "al::panel", "raw": "bfloat16"}}),
    "aliased": ({"a": 0, "b": 0, "c": 128, "size": 256}, {"a": "float", "b": {"p": "al::panel", "h": "bfloat16"}}),
    "aliased-short": ({"a": 0, "b": 0, "size": 128}, {"a": "al::panel", "b": "al::panel"}),
    # (a struct shorter than its region, then regions at one offset: their union aligned all the same)
    "struct-short": ({"st": 0, "a": 128, "b": 128, "size": 256}, {"st": "words_t", "a": "float", "b": "bfloat16"}),
}
TYPES = "struct words_t { int32_t w[20]; };\n"  # (the struct of "struct-short")


@pytest.mark.parametrize("case", CASES)
def test_region_struct_compiles(case: str):
    offsets, types = CASES[case]
    src = "#include \"operators.h\"\n" + TYPES + region_struct("rs", offsets, **types) + "\n"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "rs.cc")
        with open(path, "w") as f:
            f.write(src)
        r = subprocess.run([*toolchain.clang_cmd_common(), f"--target={toolchain.AIE_TARGET}", "-fsyntax-only", path],
                           capture_output=True, text=True, check=False)
    assert r.returncode == 0, src + r.stderr[-2000:]
