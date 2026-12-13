"""Benchmark-independent views, with no evaluator answers. See PROTOCOL.md."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Step:
    action: str
    observation: str

    def __post_init__(self):
        if not isinstance(self.action, str) or not self.action.strip() or not isinstance(self.observation, str):
            raise ValueError("bad step")


@dataclass(frozen=True)
class Episode:
    instruction: str
    steps: tuple[Step, ...]
    reward: float

    def __post_init__(self):
        if (
            not isinstance(self.instruction, str)
            or not self.instruction.strip()
            or not self.steps
            or not all(isinstance(s, Step) for s in self.steps)
        ):
            raise ValueError("empty episode")
        if type(self.reward) not in (int, float) or not isfinite(self.reward):
            raise ValueError("missing score")
