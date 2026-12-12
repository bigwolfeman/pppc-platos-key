"""Two-source histories and current-only interventions. Method: PROTOCOL.md."""

from __future__ import annotations

import random
from dataclasses import dataclass

from lab.invariance.render import require
from lab.local_reference.world import CHAT_PREFIX, CHAT_SUFFIX

from .spec import NAMES, Policy

PRACTICE = (
    Policy(
        "books",
        "A bookseller is recording books delivered.",
        ("packing list", "truck log"),
        ("the list counts every box in the order", "the driver confirmed the final shipment"),
    ),
    Policy(
        "ticks",
        "A coach is recording elapsed seconds.",
        ("wall timer", "race clock"),
        ("the wall timer includes pauses", "the race clock tracks official time"),
    ),
    Policy(
        "stock",
        "A store is counting items.",
        ("inventory report", "register report"),
        ("the inventory report includes storage", "the register counts sales only"),
    ),
    Policy(
        "flight",
        "A pilot is counting flight minutes.",
        ("ground record", "air log"),
        ("the ground record includes taxi time", "only time airborne counts"),
    ),
)
ARMS = ("none", "rejected", "answer", "fact", "false", "irrelevant", "which", "why", "rationale", "padded", "rule")
TAIL = "\nUse the applicable number to select a destination.\nLookup:\n"
FIELDS = ("neutral", "true", "false")


def chat(text):
    return CHAT_PREFIX + text + CHAT_SUFFIX


def policies(smoke):
    if smoke:
        return [("practice", p) for p in PRACTICE]
    from . import operations, software

    require(len(operations.POLICIES) == len(software.POLICIES) == 32, "policy count")
    return [("software", p) for p in software.POLICIES] + [("operations", p) for p in operations.POLICIES]


def rng(key, *labels):
    return random.Random(repr((0, "explain", key, *labels)))


@dataclass(frozen=True)
class Incident:
    nums: tuple[int, int, int]
    mapping: tuple[int, int, int]
    sources: tuple[int, int]
    display: tuple[int, int, int]

    def readings(self, p):
        return "\n".join(f"{p.sources[i]}: {self.nums[i]}" for i in self.sources)

    def table(self):
        return "\n".join(f"{self.nums[i]} -> {NAMES[self.mapping[i]]}" for i in self.display)

    def validate(self):
        require(
            sorted(self.mapping) == sorted(self.display) == [0, 1, 2] and sorted(self.sources) == [0, 1],
            "bad permutation",
        )
        table = {int(a): NAMES.index(b) for a, b in (line.split(" -> ") for line in self.table().splitlines())}
        require(len(table) == 3 and tuple(table[v] for v in self.nums) == self.mapping, "table mismatch")


@dataclass(frozen=True)
class Trial:
    domain: str
    p: Policy
    active: int
    step: int
    old: Incident
    now: Incident

    @property
    def key(self):
        return self.domain + "/" + self.p.key

    @property
    def source(self):
        return self.p.sources[self.active]

    def record(self):
        return {
            "family": self.key,
            "active": self.active,
            "step": self.step,
            "gold": self.now.mapping[self.active],
            "other": self.now.mapping[1 - self.active],
            "past": self.old.mapping[self.active],
        }

    def feedback(self):
        s = self.active
        p = self.p
        before = self.old
        action = f"The correct destination was {NAMES[before.mapping[s]]}."
        which = f"{action} Use {self.source}."
        return {
            "none": "No review available.",
            "rejected": f"The proposed destination {NAMES[before.mapping[2]]} was wrong.",
            "answer": action,
            "fact": f"The applicable reading was {before.nums[s]}.",
            "false": f"The applicable reading was {before.nums[1 - s]}.",
            "irrelevant": "The previous lookup contained exactly three entries.",
            "which": which,
            "why": f"{action} Use {self.source} because {p.reasons[s]}.",
            "rationale": f"Policy rationale: {p.reasons[s]}.",
            "padded": which + " The archive contains this entry along with its original readings and lookup table.",
            "rule": f"Use {self.source}.",
        }

    def prompt(self, arm):
        feedback = self.feedback()[arm]
        intro = (
            self.p.situation
            + " Exactly one source governs every case. Its identity stays fixed across cases. Each case uses its own lookup table."
        )
        hist = (
            ""
            if arm == "rule"
            else f"\nPrevious case:\n{self.old.readings(self.p)}\nPrevious lookup:\n{self.old.table()}"
        )
        return chat(
            f"{intro}{hist}\nReview: {feedback}\nNew case:\n{self.now.readings(self.p)}\nNew lookup:\n{self.now.table()}\nReply with only the new destination name."
        )

    def latent(self):
        require(self.step == 1, "not a latent case")
        pre = (
            CHAT_PREFIX
            + self.p.situation
            + f" Use {self.source} as the authoritative source.\n"
            + self.now.readings(self.p)
            + "\nAudit value:"
        )
        fields = [" not yet available", f" {self.now.nums[self.active]}", f" {self.now.nums[1 - self.active]}"]
        require(not any(w in pre.split() for w in NAMES), "premature names")
        tail = self.now.table() + "\nReply with only the destination name." + CHAT_SUFFIX
        return pre, fields, tail


def trials(smoke):
    result = []
    keys = set()
    for domain, p in policies(smoke):
        key = domain + "/" + p.key
        require(key not in keys and len(set(p.sources)) == 2, "bad policy")
        keys.add(key)
        values = rng(key, "values").sample(range(10, 100), 12)
        initial = rng(key, "actions").sample(range(3), 3)

        def incident(i, shift, values=values, initial=initial, key=key):
            return Incident(
                tuple(values[3 * i : 3 * i + 3]),
                tuple((j + shift) % 3 for j in initial),
                tuple(rng(key, i, "reports").sample(range(2), 2)),
                tuple(rng(key, i, "table").sample(range(3), 3)),
            )

        old = incident(0, 0)
        old.validate()
        for step in (1, 2, 0):
            now = incident(step or 3, step)
            now.validate()
            for source in range(2):
                case = Trial(domain, p, source, step, old, now)
                require((case.record()["gold"] == case.record()["past"]) == (step == 0), "bad change")
                result.append(case)
    return result
