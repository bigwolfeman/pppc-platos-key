"""Public-only decision objects and the only receipt providers.

pseudocode
    publicize(idx, text) -> PublicRec(idx, parse(text), apply(a) for each menu action, expert outputs)   # text only
    ReceiptProvider(budget, digests).submit(i, out):
        None            -> raise InvalidOutput        (uncharged; invalid parses fail for free and are never logged)
        repeat (i, out) -> raise DuplicateSubmission
        calls == budget -> raise BudgetExhausted      (no execution beyond the budget, including the last record)
        else calls += 1; ledger.append((i, out, accepted)); return accepted
    RandomReceiptProvider(budget, rng, p): same checks, takes NO digests, accepted = rng.random() < p
Only a provider (practice) or the scorer (test) ever compares an output with a digest.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lab.normalize.world import Obs, apply, digest, expert_action, parse, MENU, N_ACT

PUBLIC_FIELDS = ("idx", "obs", "outs", "expert_outs", "cache")


@dataclass
class PublicRec:
    """Everything a decision object may read: parsed text, feasible outputs, expert menu outputs."""

    idx: int
    obs: Obs
    outs: tuple
    expert_outs: tuple
    cache: dict = field(default_factory=dict, repr=False)


def publicize(idx: int, text: str) -> PublicRec:
    o = parse(text)
    outs = tuple(apply(o.kind, a, o.fields) for a in range(N_ACT[o.kind]))
    return PublicRec(idx, o, outs, tuple(outs[expert_action(j, o)] for j in range(3)))


def to_public(idx: int, rec) -> PublicRec:
    """Reads `rec.obs.text` and nothing else, so a record with poisoned hidden fields gives the same view."""
    return publicize(idx, rec.obs.text)


class Poison:
    """Hidden-field sentinel: any use raises."""

    def _boom(self, *a, **k):
        raise AssertionError("poisoned hidden field was read")

    __eq__ = __ne__ = __hash__ = __str__ = __bool__ = __iter__ = __len__ = __getitem__ = __lt__ = _boom
    __index__ = __int__ = __float__ = __getattr__ = _boom

    def __repr__(self):
        return "POISON"


def poisoned(rec):
    import dataclasses

    p = Poison()
    return dataclasses.replace(rec, truth=p, digest=p, true_action=p, hidden=p, cache={})


class InvalidOutput(ValueError):
    pass


class DuplicateSubmission(ValueError):
    pass


class BudgetExhausted(RuntimeError):
    pass


class ReceiptProvider:
    """Charges one receipt per executed output; refuses anything beyond the budget."""

    def __init__(self, budget: int, digests=None):
        self.budget = int(budget)
        self.calls = 0
        self.events: list = []
        self._seen: set = set()
        self._digests = digests

    @property
    def remaining(self) -> int:
        return self.budget - self.calls

    def _accept(self, i: int, out: str) -> bool:
        return digest(out) == self._digests[i]

    def submit(self, i: int, out) -> bool:
        if out is None:
            raise InvalidOutput("None is a free failure and is never submitted")
        if (i, out) in self._seen:
            raise DuplicateSubmission((i, out))
        if self.calls >= self.budget:
            raise BudgetExhausted(f"budget {self.budget}")
        self._seen.add((i, out))
        ok = bool(self._accept(i, out))
        self.calls += 1
        self.events.append((i, out, ok))
        return ok


class RandomReceiptProvider(ReceiptProvider):
    """Random receipts: independent of the output and of every hidden field. Holds no digests."""

    def __init__(self, budget: int, rng, p: float):
        super().__init__(budget, None)
        self._rng, self._p = rng, p

    def _accept(self, i: int, out: str) -> bool:
        return bool(self._rng.random() < self._p)
