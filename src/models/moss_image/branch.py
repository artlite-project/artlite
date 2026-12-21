"""``Branch``: one forward of a MOSS-Image step, which the pipeline forms and the DiT runs."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Branch:
    """One forward of a step: the text rows of each sample of the batch, (L_k, text_dim) fp32 each, and the blocks
    the DiT skips."""

    contexts: tuple[np.ndarray, ...]
    skip: frozenset[int] = frozenset()
