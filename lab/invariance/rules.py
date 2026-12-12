"""Input to the renderer. No model-generated expressions are executed."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    key: str
    expression: str
    compute: Callable[[int | str], int]
    check: Callable[[int | str], int]
    low: int
    high: int
    pairs: tuple[tuple[int | str, int | str], ...]
