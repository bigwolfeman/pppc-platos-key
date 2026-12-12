"""Immutable checker interface for the synthetic tasks in PROTOCOL.md."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    key: str
    expression: str
    compute: Callable
    check: Callable
    low: int
    high: int
