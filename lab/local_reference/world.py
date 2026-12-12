"""Independent with-replacement streams, action names and matched probes. See PROTOCOL.md."""

from __future__ import annotations

import random
from dataclasses import dataclass

from lab.decision_replay.scorer import digest
from lab.invariance.render import NAMES, Item, require

from .rules import Rule

POOLS = {
    "sequence": tuple(range(10)),
    "grid": tuple(range(5)),
    "ledger": (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5),
    "symbols": tuple("abcd"),
}
WIDTHS = {"sequence": 6, "grid": 9, "ledger": 7, "symbols": 8}
PRACTICE = (
    Rule("practice_first", "x[0]", lambda x: x[0], lambda x: next(iter(x)), 3, 6),
    Rule("practice_ends", "x[0] + x[-1]", lambda x: x[0] + x[-1], lambda x: sum(x[::5]), 6, 12),
    Rule("practice_offset", "x[1] + 15", lambda x: x[1] + 15, lambda x: sum(x[1:2], 15), 18, 21),
    Rule("practice_thrice", "3 * x[2]", lambda x: 3 * x[2], lambda x: sum([x[2]] * 3), 9, 18),
    Rule("practice_complement", "9 - x[-1]", lambda x: 9 - x[-1], lambda x: len(range(x[-1], 9)), 3, 6),
    Rule("practice_halve", "x[3] // 2", lambda x: x[3] // 2, lambda x: len(range(1, x[3], 2)), 1, 2),
)
MODES = {
    "history": ("name", "chat"),
    "primary": ("name", "chat", "letter", "checked", "chat_checked", "drift"),
    "null": ("name",),
    "matched": ("name", "chat"),
    "skew": ("name", "chat"),
}


def rng(key, scope):
    return random.Random(repr((0, "local_reference", key, scope)))


def family_set(smoke):
    if smoke:
        groups = {"sequence": PRACTICE}
    else:
        from . import grid, ledger, sequence, symbols

        groups = {d.__name__.split(".")[-1]: d.RULES for d in (sequence, grid, ledger, symbols)}
        require(set(groups) == set(POOLS) and all(len(a) == 32 for a in groups.values()), "inventory")
    result = {f"{d}/{r.key}": (d, r) for d, rr in groups.items() for r in rr}
    require(
        len(result) == len({r.expression for d, r in result.values()}) == (len(PRACTICE) if smoke else 128),
        "duplicate task",
    )
    return dict(sorted(result.items()))


def shaped(d, flat):
    return [flat[j : j + 3] for j in range(0, 9, 3)] if d == "grid" else flat


def draw(d, stream, skew=False):
    a = POOLS[d]
    return [a[0] if skew and stream.random() < 0.5 else stream.choice(a) for _ in range(WIDTHS[d])]


def checked(rule, x):
    v = rule.compute(x)
    w = rule.check(x)
    require(type(v) is type(w) is int and v == w and rule.low <= rule.high, f"checker mismatch: {rule.key} {x!r}")
    b = int(v >= rule.low) + int(v > rule.high)
    require(b == (0 if w < rule.low else 2 if w > rule.high else 1), "route mismatch")
    return v, b


def probes(d, r, stream):
    for _ in range(512):
        flat = draw(d, stream)
        x = shaped(d, flat)
        _, b = checked(r, x)
        candidates = [(i, c) for i, z in enumerate(flat) for c in POOLS[d] if c != z]
        stream.shuffle(candidates)
        neighbors = {}
        for i, c in candidates:
            y = shaped(d, flat[:i] + [c] + flat[i + 1 :])
            _, other = checked(r, y)
            neighbors.setdefault(b != other, y)
            if len(neighbors) == 2:
                return [x, neighbors[False], neighbors[True]]
    raise ValueError(f"cannot construct matched probes: {r.key}")


def route(key):
    return rng(key, "route").sample(range(3), 3)


def fingerprint(families):
    return digest({k: [d, r.expression, r.low, r.high, route(k)] for k, (d, r) in families.items()})


@dataclass(frozen=True)
class Request:
    key: str
    group: str
    index: int
    x: list | None
    rule: Rule

    @property
    def order(self):
        return rng(self.key, ("letters", self.index)).sample(range(3), 3)

    def record(self):
        base = {"family": self.key, "group": self.group, "index": self.index, "x": self.x}
        if self.group not in ("history", "null"):
            v, b = checked(self.rule, self.x)
            base.update(y=v, gold=route(self.key)[b])
            if self.group == "primary":
                base["order"] = self.order
        return base

    def prompt(self, mode):
        require(mode in MODES[self.group], "invalid reading")
        dest = tuple((t + int(mode == "drift")) % 3 for t in route(self.key))
        # Reuse the original name-only interface. The latent result field never enters the body.
        body = Item(self.key.split("/")[0], self.rule, 0, 0, self.x, dest, 0).body("plain")
        if self.group == "null":
            body = body.replace("x = None\n", "x = <withheld>\n")
        if mode.endswith("checked"):
            v, _ = checked(self.rule, self.x)
            body = body.replace("\nIf y <", f"\nVerified result: y = {v}.\nIf y <")
        if mode == "letter":
            options = "\n".join(f"{l}. {NAMES[i]}" for l, i in zip("ABC", self.order, strict=True))
            return body + "\nReply with only the correct letter.\n" + options + "\nAnswer:"
        text = body + "\nReply with only the destination name."
        if mode.startswith("chat"):
            return CHAT_PREFIX + text + CHAT_SUFFIX
        return text + "\nDestination:"


CHAT_PREFIX = "<|im_start|>user\n"
CHAT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def requests(families, history, dev=False):
    for k, (d, r) in families.items():
        groups = ("history",) if history else ("primary", "null", "matched", "skew")
        for group in groups:
            s = rng(k, ("dev" if dev else "trial", group))
            if group == "null":
                xs = [None]
            elif group == "matched":
                xs = probes(d, r, s)
            else:
                xs = [shaped(d, draw(d, s, group == "skew")) for _ in range(8 if group == "primary" else 4)]
            for i, x in enumerate(xs):
                if x is not None:
                    checked(r, x)
                yield Request(k, group, i, x, r)


def batches(cases):
    slots = {"name": [], "chat": [], "letter": []}
    for j, q in enumerate(cases):
        for mode in MODES[q.group]:
            reader = "chat" if mode.startswith("chat") else "letter" if mode == "letter" else "name"
            slots[reader].append((j, mode, q.prompt(mode)))
    return {k: v for k, v in slots.items() if v}


def tool_solution(families, row):
    """Run the independent implementation and read names from the rendered clauses, not gold."""
    from re import MULTILINE, findall

    k = row["family"]
    r = families[k][1]
    x = row["x"]
    v = r.check(x)
    text = Request(k, "primary", 0, x, r).prompt("name")
    names = findall(r"^If [^\n]+, route to (\w+)\.$", text, flags=MULTILINE)
    require(sorted(names) == sorted(NAMES), "bad clause names")
    return NAMES.index(names[0] if v < r.low else names[-1] if v > r.high else names[1])
