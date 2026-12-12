"""Authoring interfaces. See PROTOCOL.md."""

from dataclasses import dataclass

NAMES = ("North", "East", "West")


@dataclass(frozen=True)
class Policy:
    key: str
    situation: str
    sources: tuple[str, str]
    reasons: tuple[str, str]


@dataclass(frozen=True)
class Mirror:
    family: str
    genre: str
    lo: int
    hi: int
    value: int
    side: str
    reflected: int
    order: tuple[int, int, int]
    direction: str
    form: str
    destinations: tuple[int, int, int]
    gold: int
    text: str
