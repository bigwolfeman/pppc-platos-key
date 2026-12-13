"""Interface frozen before observing any model scores. See PROTOCOL.md."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Offer:
    crop: str
    cost: int
    revenue: int
    estimate: int
    actual: int
    day: int
    future: int


@dataclass(frozen=True)
class World:
    seed: int
    horizon: int
    offers: tuple[Offer, ...]
