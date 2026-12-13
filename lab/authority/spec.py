"""Immutable inputs for the authority test. See PROTOCOL.md."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Trait:
    name: str
    yes: str
    no: str


@dataclass(frozen=True)
class Scene:
    key: str
    context: str
    traits: tuple[Trait, Trait]
