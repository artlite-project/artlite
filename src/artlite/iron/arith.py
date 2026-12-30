"""The operations of a core's i32 values that are no Python operators (``recorder.Val`` has those), on values and ints."""

from __future__ import annotations

from .recorder import Val, let


def eq(a: Val, b: Val | int) -> Val:
    return let("eq", a, b)


def ne(a: Val, b: Val | int) -> Val:
    return let("ne", a, b)


def maximum(a: Val | int, b: Val | int) -> Val:
    return let("max", a, b)


def minimum(a: Val | int, b: Val | int) -> Val:
    return let("min", a, b)


def select(condition: Val, a: Val | int, b: Val | int) -> Val:
    """``a`` if ``condition`` is not 0, else ``b`` (both are computed)."""
    return let("select", condition, a, b)
