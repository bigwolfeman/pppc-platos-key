"""Compile verified scenarios without using the model. See PROTOCOL.md for design."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from statistics import median

from .rules import Rule

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "lab/experiments/results/2026-12-11-self-cued-rule-application/rows.jsonl"
NAMES = ("Red", "Blue", "Green")
ALIAS = ("North", "East", "West")
VIEWS = ("plain", "rename", "clause", "view")
PRACTICE = Rule("practice_add_seven", "x + 7", lambda x: x + 7, lambda x: sum([x, 7]), 10, 12, ((0, 3), (5, 7), (1, 6)))


PRACTICE_STRING = Rule(
    "practice_length_bonus",
    "len(x) + 5",
    lambda x: len(x) + 5,
    lambda x: sum(1 for _ in x) + 5,
    8,
    10,
    (("a", "abc"), ("abcd", "abcdef"), ("ab", "abcdefg")),
)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def calibration(logits):
    """Input is a matrix of OLD raw A/B/C scores, not a list of labeled examples."""
    require(
        bool(logits) and all(len(v) == 3 and all(math.isfinite(x) for x in v) for v in logits), "bad historical scores"
    )
    totals = [math.fsum(v) / len(logits) for v in zip(*logits, strict=True)]
    bias = [x - math.fsum(totals) / 3 for x in totals]
    margins = [max(v) - sorted(v)[-2] for v in logits]
    return {"bias": bias, "thin_margin": median(margins), "old_count": len(logits)}


def prior(path=OLD):
    values = [json.loads(line)["logits"]["base"] for line in path.read_text().splitlines()]
    require(len(values) == 1152, "historical source length mismatch")
    return {**calibration(values), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def rng(*parts):
    return random.Random(repr((0, *parts)))


def orders(key, pair):
    r = rng("orders", key, pair)
    initial = r.sample(range(3), 3)
    pivot = r.randrange(3)

    def swap(i, j):
        a = initial.copy()
        a[i], a[j] = a[j], a[i]
        return a

    x, y = [i for i in range(3) if i != pivot]
    return [initial, initial[1:] + initial[:1], initial[2:] + initial[:2], swap(pivot, x), swap(pivot, y), swap(x, y)]


@dataclass(frozen=True)
class Item:
    domain: str
    rule: Rule
    pair: int
    member: int
    value: int | str
    destination: tuple[int, ...]
    score: int

    @property
    def family(self):
        return self.rule.key

    @property
    def gold(self):
        return self.destination[int(self.score >= self.rule.low) + int(self.score > self.rule.high)]

    @property
    def orders(self):
        return orders(self.family, self.pair)

    def body(self, view):
        names = ALIAS if view == "rename" else NAMES
        f = self.rule
        lo, mid, hi = [names[i] for i in self.destination]
        clauses = [
            f"If y < {f.low}, route to {lo}.",
            f"If {f.low} <= y <= {f.high}, route to {mid}.",
            f"If y > {f.high}, route to {hi}.",
        ]
        if view == "clause":
            clauses.reverse()
        intro = (
            "I am sending a job to the router. Which destination should receive it?"
            if view != "view"
            else "You are the router receiving a job. Which destination should you send it to?"
        )
        return (
            f"{intro}\nCompute y using Python 3.12 (math imported).\nx = {self.value!r}\ny = {f.expression}\n"
            + "\n".join(clauses)
        )

    def prompt(self, view, index):
        if view == "name":
            return self.body("plain") + "\nReply with only the destination name.\nDestination:"
        require(view in VIEWS and 0 <= index < (6 if view == "plain" else 3), "unexpected view/order")
        names = ALIAS if view == "rename" else NAMES
        options = "\n".join(f"{c}. {names[j]}" for c, j in zip("ABC", self.orders[index], strict=True))
        return self.body(view) + "\nReply with only the correct letter.\n" + options + "\nAnswer:"


def items(smoke):
    if smoke:
        groups = {"integer": (PRACTICE,), "string": (PRACTICE_STRING,)}
    else:
        from . import integer, string

        groups = {"integer": integer.RULES, "string": string.RULES}
        require(all(len(rr) == 32 for rr in groups.values()), "missing rules")
    cases = []
    keys, expressions = (
        (set(), set())
        if smoke
        else ({PRACTICE.key, PRACTICE_STRING.key}, {PRACTICE.expression, PRACTICE_STRING.expression})
    )
    for domain, rules in groups.items():
        for r in rules:
            require(r.key not in keys and r.expression not in expressions, "duplicate family or expression")
            keys.add(r.key)
            expressions.add(r.expression)
            require(type(r.low) is type(r.high) is int and r.low <= r.high, "invalid routing thresholds")
            require(len(r.pairs) == 3 and len({x for p in r.pairs for x in p}) == 6, "need three disjoint pairs")
            dest = tuple(rng("destination", r.key).sample(range(3), 3))
            observed = set()
            for i, pair in enumerate(r.pairs):
                require(len(pair) == 2, "malformed pair")
                perm = orders(r.key, i)
                require(set(map(tuple, perm)) == set(permutations(range(3))), "bad orders")
                targets = []
                for j, x in enumerate(pair):
                    require(type(x) is (int if domain == "integer" else str), "unexpected input domain")
                    score = r.compute(x)
                    require(type(score) is int and score == r.check(x), f"checker mismatch: {r.key}")
                    item = Item(domain, r, i, j, x, dest, score)
                    cases.append(item)
                    targets.append(item.gold)
                require(targets[0] != targets[1], f"no counterfactual: {r.key}")
                observed.add(tuple(sorted(targets)))
            require(observed == {(0, 1), (0, 2), (1, 2)}, f"missing branch pair: {r.key}")
    return cases
