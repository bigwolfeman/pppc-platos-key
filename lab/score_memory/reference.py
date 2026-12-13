"""Document-only and nearest-observation comparators for the simulated actor. See PROTOCOL.md.

``documented`` applies only the numbers and reason codes it can read in the public policy text; it never
invents a restriction the documents do not state (hidden roster, corridors, verification and same-day
rules stay unmodelled). ``nearest`` corrects it locally from serving-only scored observations.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache

from .spec import Example, Item

_MONEY = r"\$(\d[\d,]*(?:\.\d+)?)"
_VERB = r"(den(?:y|ied)|escalat\w*)"
_NEIGHBORS = 5


# ------------------------------------------------------------------ document parsing
def _cents(text: str) -> int:
    return int((Decimal(text.replace(",", "")) * 100).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _verb(word: str) -> str:
    return "deny" if word.lower().startswith("den") else "escalate"


@dataclass(frozen=True)
class _Rule:
    action: str  # deny:reason or escalate:reason
    code: str


@dataclass(frozen=True)
class _Policy:
    category_limits: tuple[tuple[str, int], ...] = ()
    over_limit: str | None = None
    chargeback: str | None = None
    cap: int | None = None
    over_cap: str | None = None
    new_payee_days: int | None = None
    new_payee: str | None = None
    threshold: int | None = None
    over_threshold: str | None = None
    transfer_first: str = ""  # code that wins when both transfer checks apply


def _action(match: re.Match | None, verb: int = 1, code: int = 2) -> str | None:
    return None if match is None else f"{_verb(match.group(verb))}:{match.group(code)}"


@lru_cache(maxsize=64)
def _parse(policy: str) -> _Policy:
    text = " ".join(policy.split())
    limits: tuple[tuple[str, int], ...] = ()
    seg = re.search(r"instant-approve limits?:\s*(.*?)(?:\.(?:\s|$))", text)
    if seg:
        limits = tuple(
            (_norm(name), _cents(amount))
            for name, amount in re.findall(rf"([A-Za-z][A-Za-z _-]*?)\s*{_MONEY}", seg.group(1))
        )
    cap = re.search(r"approvable cap of " + _MONEY, text)
    threshold = re.search(r"reporting threshold of " + _MONEY, text)
    days = re.search(
        r"within the last (\d+) days?\b[^.]*?\b(?:must be|are|is) " + _VERB + r"[^.]*?with reason (\w+)", text
    )
    both = re.search(r"if both transfer checks apply,? use (\w+)", text, re.IGNORECASE)
    return _Policy(
        category_limits=limits,
        over_limit=_action(re.search(r"above its limit is " + _VERB + r"[^.]*?with reason (\w+)", text)),
        chargeback=_action(re.search(r"recent chargeback is " + _VERB + r"[^.]*?with reason (\w+)", text)),
        cap=_cents(cap.group(1)) if cap else None,
        over_cap=_action(re.search(r"above the cap,? " + _VERB + r"[^.]*?with reason (\w+)", text)),
        new_payee_days=int(days.group(1)) if days else None,
        new_payee=f"{_verb(days.group(2))}:{days.group(3)}" if days else None,
        threshold=_cents(threshold.group(1)) if threshold else None,
        over_threshold=_action(
            re.search(r"above the threshold (?:is|are) " + _VERB + r"[^.]*?with reason (\w+)", text)
        ),
        transfer_first=both.group(1) if both else "",
    )


@lru_cache(maxsize=64)
def codes(workflow: str) -> tuple[str, ...]:
    """Reason codes listed in the workflow text, in listed order, without duplicates.

    Reads the ``Reason codes: a | b | c`` line; if it is missing, falls back to the ``code:`` definitions.
    """
    text = " ".join(workflow.split())
    line = re.search(r"reason codes?:\s*([^.]*)", text, re.IGNORECASE)
    found: list[str] = []
    if line:
        found = [p.strip() for p in line.group(1).split("|") if re.fullmatch(r"[a-z][a-z0-9_]*", p.strip())]
    if not found:
        found = re.findall(r"(?:^|[\s.])([a-z]+(?:_[a-z]+)+):", text)
    return tuple(dict.fromkeys(found))


# ------------------------------------------------------------------ documented policy
def documented(item: Item, policy: str, workflow: str) -> str:
    """Action the public documents prescribe: ``approve``, ``deny:<reason>`` or ``escalate:<reason>``.

    Only rules whose number and reason code are readable in ``policy`` are applied. ``workflow`` is accepted
    for the actor's callback signature; reasons come from the policy sentence that states the rule.
    """
    p = _parse(policy)
    if item.kind == "txn":
        limit = dict(p.category_limits).get(_norm(item.category))
        if limit is not None and p.over_limit and item.amount > limit:
            return p.over_limit
    elif item.kind == "lim":
        if p.chargeback and "chargeback" in item.standing.lower():
            return p.chargeback
        if p.cap is not None and p.over_cap and item.amount > p.cap:
            return p.over_cap
    elif item.kind == "trf":
        hits = []
        if p.new_payee and p.new_payee_days is not None and 0 <= item.days <= p.new_payee_days:
            hits.append(p.new_payee)
        if p.over_threshold and p.threshold is not None and item.amount > p.threshold:
            hits.append(p.over_threshold)
        for hit in hits:
            if hit.split(":", 1)[1] == p.transfer_first:
                return hit
        if hits:
            return hits[0]
    return "approve"


# ------------------------------------------------------------------ nearest observations
_CATEGORICAL = (("category", 2.0), ("payee", 2.0), ("region", 1.0), ("verification", 1.0),
                ("standing", 1.0), ("jurisdiction", 1.0))  # fmt: skip


def _log_gap(a: int, b: int) -> float:
    return abs(math.log((max(a, 0) + 100) / (max(b, 0) + 100)))


def distance(a: Item, b: Item) -> float:
    """Fixed dissimilarity of two same-kind items on public fields (0 is identical)."""
    total = 2.0 * _log_gap(a.amount, b.amount) + 0.5 * _log_gap(a.today, b.today)
    for name, weight in _CATEGORICAL:
        total += weight * (getattr(a, name) != getattr(b, name))
    if a.days < 0 or b.days < 0:
        total += 1.0 * (a.days != b.days)
    else:
        total += min(abs(a.days - b.days) / 30.0, 2.0)
    return total


def nearest(history: list[Example], item: Item, default: str, reasons: tuple[str, ...]) -> str:
    """Local action minimizing contradictions among the five nearest same-kind scored observations.

    A contradiction is (reward>0 and action differs) or (reward<=0 and action equals): a miss rules out
    only the attempted action. Candidates are ``default``, ``approve``, ``deny:r`` / ``escalate:r`` for each
    reason, and every neighbor's action. Ties: fewer contradictions, then ``default``, then the action
    most often scored positively among all same-kind history, then lexicographic order. No same-kind
    history returns ``default``.
    """
    same = [e for e in history if e.item.kind == item.kind]
    if not same:
        return default
    ranked = sorted(same, key=lambda e: (distance(item, e.item), -e.timestamp, e.action, -e.reward))
    near = ranked[:_NEIGHBORS]
    wins: dict[str, int] = {}
    for e in same:
        if e.reward > 0:
            wins[e.action] = wins.get(e.action, 0) + 1
    cands = {
        default,
        "approve",
        *(f"{v}:{r}" for r in reasons for v in ("deny", "escalate")),
        *(e.action for e in near),
    }

    def loss(h: str) -> int:
        return sum((e.action != h) if e.reward > 0 else (e.action == h) for e in near)

    return min(cands, key=lambda h: (loss(h), h != default, -wins.get(h, 0), h))
