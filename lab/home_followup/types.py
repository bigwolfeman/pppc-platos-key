"""Read-only records. Times are UTC epoch seconds. Only prompts contain model-visible text."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    key: str
    project: str
    family: str
    group: str  # ordinary | exception
    phase: str  # practice | audit
    decided: int
    available: int
    request: str
    actions: tuple[str, str, str]
    gold: int  # unique action passing the external checker; never in the prefix


@dataclass(frozen=True)
class Rule:
    project: str
    family: str
    available: int
    note: str  # curated reference, not an input to the writer
    evidence: str  # prior incident, attempted action, correction and verified outcome


@dataclass(frozen=True)
class Stream:
    project: str
    rules: tuple[Rule, ...]
    decisions: tuple[Decision, ...]
