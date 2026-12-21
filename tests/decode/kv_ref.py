"""A KV head's cache as the NPU writes it, from K and V on the host (``artlite.decode.kv``'s layout; the prefill tests'
history and the decode tests' caches)."""

import numpy as np

from artlite.decode.kv import Records
from artlite.operators.bfp16 import block_bytes, block_values


def kv_groups(k: np.ndarray, v: np.ndarray, a_bytes: int, kp: int = 2, *, dmajor: bool = False) -> np.ndarray:
    """K, V (P, hd) of a KV head (P whole groups) -> its cache (groups, kp + 1, a_bytes) uint8 (module docstring). dmajor:
    d-block major: a K record [d-block][hi | lo], or with kp = 1 a K object of pairs of records [d-block][record 2], and a
    V object of pairs of records [d-block][record 2]."""
    P, hd = k.shape
    rec = Records(hd, kp)
    nd, kper, rg = rec.nd, rec.kper(a_bytes), rec.rg(a_bytes)
    n = P // (8 * rg)
    kr = np.asarray(k, np.float32).reshape(n, rg, 8, nd, 8)  # [g][record][position][db][i]
    parts = [block_bytes(kr)]
    if kp == 2:
        parts.append(block_bytes(kr - block_values(parts[0])))
    kb = np.stack(parts, 2).transpose(0, 1, 2, 4, 3, 5)  # [g][r][hi / lo][db][position][9]
    vr = np.asarray(v, np.float32).reshape(n, rg, 8, nd, 8)
    vp = block_bytes(vr.transpose(0, 1, 3, 4, 2))  # [g][r][db][i][9]: a block over the positions
    if dmajor:
        assert rg % 2 == 0
        kb = (kb.transpose(0, 1, 3, 2, 4, 5) if kp == 2 else  # [g][r][db][hi / lo][position][9]
              kb.reshape(n, rg // 2, 2, nd, 8, 9).transpose(0, 1, 3, 2, 4, 5))  # [g][pair][db][record of 2][position][9]
        vp = vp.reshape(n, rg // 2, 2, nd, 8, 9).transpose(0, 1, 3, 2, 4, 5)  # [g][pair][db][record of 2][i][9]
    out = np.zeros((n, kp + 1, a_bytes), np.uint8)
    out[:, :kp, :kper * rec.k_bytes] = kb.reshape(n, kp, kper * rec.k_bytes)
    out[:, kp, :rg * rec.v_bytes] = vp.reshape(n, rg * rec.v_bytes)
    return out
