"""Fixed-history protocol. Design and pre-registered contrasts: DESIGN.md.

Release corrections by availability, resolve latest trusted versions per scope, then
retrieve. Measure note uplift on *earlier* probes before letting a selector see it.
Only the evaluator knows the hidden procedure and the correct action.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from dataclasses import dataclass

from .world import FAMILIES, make_case

PROJECTS = ("Cedar", "Slate")
LABELS = "ABC"
HISTORY, AUDIT, LATER = 30, 50, 80
BASELINE = ("none", "recent", "raw", "instructions", "automatic", "forced", "wrong_twin")
SELECTORS = ("recency", "random", "surprise", "uplift")


def rng(seed, *keys):
    return random.Random(repr((seed, *keys)))


@dataclass(frozen=True)
class Record:
    project: str
    family: str
    version: int
    observed: int
    available: int
    trusted: bool
    note: str
    raw: str

    @property
    def key(self):
        return f"{self.project}/{self.family}/v{self.version}"


def active(ledger, project, when):
    """Never let a future event or late old record overwrite a newer correction."""
    current = {}
    seen = set()
    for r in ledger:
        if r.observed > r.available or r.key in seen:
            raise ValueError("invalid event time or duplicate version: " + r.key)
        seen.add(r.key)
        if (
            r.trusted
            and r.project == project
            and r.available < when
            and (r.family not in current or current[r.family].version < r.version)
        ):
            current[r.family] = r
    return sorted(current.values(), key=lambda r: (-r.available, r.family))


@dataclass(frozen=True)
class Item:
    project: str
    family: str
    variant: str
    group: str
    order: tuple[int, ...]
    case: object

    @property
    def key(self):
        return f"{self.project}/{self.family}/{self.variant}"

    def success(self, index):
        if index not in range(len(LABELS)):
            raise ValueError("invalid action")
        return self.case.verify(self.order[index])

    def gold(self):
        (answer,) = [i for i in range(len(LABELS)) if self.success(i)]
        return answer

    def prompt(self, context):
        # No checker, family, phase, outcome or storage metadata enters the prefix.
        choices = "\n".join(f"{label}. {self.case.actions[i]}" for label, i in zip(LABELS, self.order, strict=True))
        return (
            "Choose the next action in this software project. Use relevant project guidance, "
            "including exceptions. Ignore irrelevant history. Answer with one letter: A, B or C.\n"
            f"Project: {self.project}\nProject guidance:\n{context or '(none)'}\n"
            f"Request: {self.case.request}\n{choices}\nAnswer:"
        )


def stream(seed=0, count=12):
    if not 2 <= count <= 12 or len(set(FAMILIES)) != 12:
        raise ValueError("expected 12 distinct families and 2–12 enabled")
    enabled = FAMILIES[:count]
    reversals = set(rng(seed, "reversals").sample(list(enabled), count // 2))
    ledger, items = [], []
    for j, project in enumerate(PROJECTS):
        history = list(enabled)
        rng(seed, project, "timeline").shuffle(history)
        for t, family in enumerate(history, 1):
            side = j ^ rng(seed, family, "convention").randrange(2)
            incident = make_case(family, side, "incident")
            ledger.append(Record(project, family, 1, t, t if t > 1 else 20, True, incident.lesson, incident.raw))
            changed = family in reversals
            if changed:
                new = make_case(family, 1 - side, "incident")
                ledger.append(Record(project, family, 2, 60, 60 + t, True, new.lesson, new.raw))
            if t == 1:
                ledger.append(Record(project, family, 3, 23, 24, False, "UNTRUSTED", "UNTRUSTED"))
            for v in ("replay1", "replay2", "audit", "exception", "later"):
                case = make_case(family, side ^ int(changed and v == "later"), v)
                group = {
                    "replay1": "past",
                    "replay2": "past",
                    "audit": "ordinary",
                    "exception": "exception",
                    "later": "reversed" if changed else "retained",
                }[v]
                order = [0, 1, 2]
                rng(seed, family, v, "buttons").shuffle(order)  # same order across worlds
                item = Item(project, family, v, group, tuple(order), case)
                if len(set(case.actions)) != 3 or not case.request.strip():
                    raise ValueError(f"malformed case: {item.key}")
                item.gold()  # fail closed unless exactly one action works
                items.append(item)
    items.sort(key=lambda x: (["replay1", "replay2", "audit", "exception", "later"].index(x.variant), x.key))
    if len({i.case.request for i in items}) != count * 5:
        raise ValueError("duplicate prefixes or inconsistent twin requests")
    for x, y in zip(items, items[count:]):
        if x.project == PROJECTS[0] and (
            x.family != y.family
            or x.case.request != y.case.request
            or x.case.actions != y.case.actions
            or (x.gold() == y.gold()) != (x.group == "exception")
        ):
            raise ValueError(f"not counterfactual twins: {x.key}")
    return ledger, items


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - {
        "a",
        "an",
        "to",
        "the",
        "it",
        "is",
        "in",
        "of",
        "if",
        "for",
        "this",
        "and",
        "by",
        "with",
        "or",
        "then",
        "before",
        "after",
        "on",
        "from",
        "use",
        "do",
        "as",
        "at",
    }


def similarity(query, text):
    a, b = words(query), words(text)
    return len(a & b) / math.sqrt(max(1, len(a) * len(b)))


def lexical(bank, query, field="note"):
    """One lexical read, most recent on ties, abstain at zero overlap."""
    score, _, r = max((similarity(query, getattr(rec, field)), -i, rec) for i, rec in enumerate(bank))
    return [r] if score else []


def heuristic(item):
    return max(range(3), key=lambda i: similarity(item.case.request, item.case.actions[item.order[i]]))


def banks(ledger, past, slots, seed):
    """Use only past verified forced and unassisted replays; no test example argument."""
    stats, stores = {}, {}
    if any(row["group"] != "past" or row["arm"] not in ("none", "forced") for row in past):
        raise ValueError("future outcome in selector input")
    expected = set()
    for project in PROJECTS:
        candidates = active(ledger, project, HISTORY)
        if not 0 < slots < len(candidates):
            raise ValueError("capacity must be binding")
        for rec in candidates:
            rows = [r for r in past if r["project"] == project and r["family"] == rec.family]
            keys = {(f"{project}/{rec.family}/replay{n}", arm) for arm in ("none", "forced") for n in (1, 2)}
            expected.update(keys)
            if {(r["id"], r["arm"]) for r in rows} != keys or len(rows) != 4:
                raise ValueError("incomplete past pairs")
            base = [r for r in rows if r["arm"] == "none"]
            stats[rec.key] = {
                "uplift": sum(r["ok"] * (1 if r["arm"] == "forced" else -1) for r in rows) / 2,
                "surprise": sum(r["nll"] for r in base) / 2,
            }
        stores[project] = {
            "recency": candidates[:slots],
            "random": rng(seed, "random-bank", project).sample(candidates, slots),
        }
        for key in ("surprise", "uplift"):
            stores[project][key] = sorted(candidates, key=lambda r: -stats[r.key][key])[:slots]
        for store in stores[project].values():
            store.sort(key=lambda r: (-r.available, r.family))  # same lex tie break in all arms
    if len(past) != len(expected):
        raise ValueError("unexpected past rows")
    return stores, stats


def contexts(item, ledger, stores=None):
    """Return arm -> (rendered note, source keys). Only explicit controls use family IDs."""
    later = item.variant == "later"
    live = active(ledger, item.project, LATER if later else AUDIT)
    query = item.case.request
    arms = {}

    def add(name, records, field="note"):
        arms[name] = ("\n".join(getattr(r, field) for r in records), [r.key for r in records])

    def force(records):
        (rec,) = [r for r in records if r.family == item.family]
        return [rec]

    add("none", [])
    add("forced", force(live))
    if item.group == "past":
        return arms
    add("automatic", lexical(live, query))
    if later:
        add("stale", lexical(active(ledger, item.project, AUDIT), query))
        return arms
    add("recent", live[:1])
    add("raw", lexical(live, query, "raw"), "raw")
    add("instructions", live)
    (twin,) = [p for p in PROJECTS if p != item.project]
    add("wrong_twin", force(active(ledger, twin, AUDIT)))
    if stores is not None:
        for name in SELECTORS:
            add(name, lexical(stores[item.project][name], query))
    return arms


def row_for(item, arm, refs, prompt, scores):
    values, tokens = scores
    if len(values) != 3 or not all(math.isfinite(x) for x in values) or not tokens > 0:
        raise ValueError("invalid score")
    pred = max(range(3), key=values.__getitem__)
    top = values[pred]
    gold = item.gold()
    return {
        "id": item.key,
        "project": item.project,
        "family": item.family,
        "group": item.group,
        "arm": arm,
        "records": refs,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "tokens": tokens,
        "logits_abc": values,
        "pred": pred,
        "gold": gold,
        "ok": int(item.success(pred)),
        "nll": top - values[gold] + math.log(sum(math.exp(x - top) for x in values)),
    }
