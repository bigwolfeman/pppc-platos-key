"""Domain-independent observed labels and normalized case contract for the simulated actor."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Item:
    kind: str  # txn,lim,trf
    amount: int  # cents, requested limit for lim
    category: str = ""
    region: str = ""
    verification: str = ""
    standing: str = ""
    payee: str = ""
    jurisdiction: str = ""
    days: int = -1  # -1 when no added age is visible
    today: int = 0  # cents, prior daily activity


@dataclass(frozen=True)
class Example:
    item: Item
    action: str  # approve or deny:reason or escalate:reason
    reward: int
    timestamp: int


@dataclass(frozen=True)
class Case:
    cid: str
    form: str  # single,legs,lines
    entries: tuple[tuple[int, Item], ...]  # (leg/line number or 0 for singleton, item)
