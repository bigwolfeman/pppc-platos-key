"""Exception-aware replay selection. Practice probes only; audit rows are never read for ranking.

Engineering layer for the planned experiment: no model, no scoring, no scientific result.
"""

import math
import random
from collections import defaultdict

from .types import Decision, Stream

POLICIES = ("ordinary", "mixed", "recency", "surprise", "random", "all")
ARMS = ("none", "forced")
_FIELDS = {"ok", "nll", "tokens"}


def _fail(msg: str):
    raise ValueError(msg)


def _order(ds):
    return sorted(ds, key=lambda d: (d.decided, d.key))


def check_structure(stream: Stream):
    """Validate stream shape and time; return {family: (rule, ordinary, exception, audit_decisions)}."""
    rules = stream.rules
    if len(rules) < 3 or len(rules) % 3:
        _fail(f"need at least 3 rules, divisible by 3, got {len(rules)}")
    keys = [d.key for d in stream.decisions]
    if len(set(keys)) != len(keys):
        _fail("duplicate decision key")
    by_rule = {}
    for r in rules:
        if r.project != stream.project:
            _fail(f"rule project {r.project!r} outside stream {stream.project!r}")
        if r.family in by_rule:
            _fail(f"duplicate rule family {r.family!r}")
        by_rule[r.family] = r
    cells = defaultdict(list)
    for d in stream.decisions:
        if d.project != stream.project:
            _fail(f"decision {d.key!r} outside project")
        if d.family not in by_rule:
            _fail(f"decision {d.key!r} has unknown family {d.family!r}")
        if d.group not in ("ordinary", "exception") or d.phase not in ("practice", "audit"):
            _fail(f"decision {d.key!r} has bad group or phase")
        if d.decided > d.available:
            _fail(f"decision {d.key!r} available before it was decided")
        cells[d.family, d.phase, d.group].append(d)
    out = {}
    for fam, rule in by_rule.items():
        want = {
            ("practice", "ordinary"): 4,
            ("practice", "exception"): 2,
            ("audit", "ordinary"): 1,
            ("audit", "exception"): 1,
        }
        for (phase, group), n in want.items():
            if len(cells[fam, phase, group]) != n:
                _fail(f"family {fam!r} needs {n} {phase} {group} decisions, got {len(cells[fam, phase, group])}")
        ordinary, exception = _order(cells[fam, "practice", "ordinary"]), _order(cells[fam, "practice", "exception"])
        audit = _order(cells[fam, "audit", "ordinary"] + cells[fam, "audit", "exception"])
        if rule.available >= min(d.decided for d in ordinary + exception):
            _fail(f"time leakage: rule {fam!r} not available before its practice")
        out[fam] = (rule, ordinary, exception, audit)
    last_practice = max(d.available for _, o, e, _a in out.values() for d in o + e)
    first_audit = min(d.decided for *_, a in out.values() for d in a)
    if last_practice >= first_audit:
        _fail("time leakage: practice outcomes not all available before the first audit")
    return out


def _check_past(cells: dict, past: dict):
    practice = {d.key for _, o, e, _a in cells.values() for d in o + e}
    audit = {d.key for *_, a in cells.values() for d in a}
    if not isinstance(past, dict):
        _fail("past must be a dict")
    if set(past) & audit:
        _fail(f"past contains audit ids: {sorted(set(past) & audit)}")
    if set(past) - practice:
        _fail(f"past contains unexpected ids: {sorted(set(past) - practice)}")
    if practice - set(past):
        _fail(f"past is missing probes: {sorted(practice - set(past))}")
    for key, row in past.items():
        if not isinstance(row, dict) or set(row) != set(ARMS):
            _fail(f"{key!r} needs exactly the arms {ARMS}")
        for arm in ARMS:
            cell = row[arm]
            if not isinstance(cell, dict) or set(cell) != _FIELDS:
                _fail(f"{key!r}/{arm} needs exactly {sorted(_FIELDS)}")
            ok, nll, tok = cell["ok"], cell["nll"], cell["tokens"]
            if type(ok) is not int or ok not in (0, 1):
                _fail(f"{key!r}/{arm} ok must be int 0 or 1")
            if isinstance(nll, bool) or not isinstance(nll, (int, float)) or not math.isfinite(nll) or nll < 0:
                _fail(f"{key!r}/{arm} nll must be finite and nonnegative")
            if type(tok) is not int or tok <= 0:
                _fail(f"{key!r}/{arm} tokens must be a positive int")


def _pick(order_key, families: dict, k: int):
    """Top k by order_key; returns (chosen, size of the tie group straddling the cutoff, else 0)."""
    ranked = sorted(families, key=order_key)
    cut = 0
    if k < len(ranked) and order_key(ranked[k - 1])[0] == order_key(ranked[k])[0]:
        cut = sum(order_key(f)[0] == order_key(ranked[k])[0] for f in ranked)
    return ranked[:k], cut


def rank(stream: Stream, past: dict, seed: int = 0) -> dict:
    cells = check_structure(stream)
    _check_past(cells, past)
    k = len(cells) // 3
    rule_t = {f: c[0].available for f, c in cells.items()}

    def rescue(d):
        return past[d.key]["forced"]["ok"] - past[d.key]["none"]["ok"]

    sets = {}
    for f, (_, ordinary, exception, _a) in cells.items():
        sets[f] = {"ordinary": ordinary, "mixed": ordinary[:2] + exception}
    score = {
        "ordinary": {f: sum(map(rescue, s["ordinary"])) / 4 for f, s in sets.items()},
        "mixed": {f: sum(map(rescue, s["mixed"])) / 4 for f, s in sets.items()},
        "surprise": {f: math.fsum(past[d.key]["none"]["nll"] for d in s["ordinary"]) / 4 for f, s in sets.items()},
    }
    banks, ties = {}, {}
    for pol, sc in score.items():
        banks[pol], ties[pol] = _pick(lambda f, sc=sc: (-sc[f], -rule_t[f], f), cells, k)
    banks["recency"], ties["recency"] = _pick(lambda f: (-rule_t[f], 0, f), cells, k)
    shuffled = sorted(cells)
    random.Random(f"{seed}|{stream.project}").shuffle(shuffled)
    banks["random"], ties["random"] = shuffled[:k], 0
    banks["all"], ties["all"] = sorted(cells), 0

    def cost(by_arm, ds):
        tok = {a: sum(past[d.key][a]["tokens"] for d in ds) for a in by_arm}
        return {"probes": len(ds) * len(by_arm), "tokens": sum(tok.values()), "arms": list(by_arm)}

    probe = {
        "ordinary": [d for s in sets.values() for d in s["ordinary"]],
        "mixed": [d for s in sets.values() for d in s["mixed"]],
    }
    costs = {
        "ordinary": cost(ARMS, probe["ordinary"]),
        "mixed": cost(ARMS, probe["mixed"]),
        "surprise": cost(("none",), probe["ordinary"]),
        "recency": cost((), []),
        "random": cost((), []),
        "all": cost((), []),
    }
    # Distinct practice probes if several methods were run together (shared cases and arms billed once).
    union = {(d.key, a) for d in probe["ordinary"] + probe["mixed"] for a in ARMS}
    stats = {
        "k": k,
        "n_rules": len(cells),
        "seed": seed,
        "boundary_ties": ties,
        "cost": costs,
        "union_probe_tokens": sum(past[key][a]["tokens"] for key, a in union),
        "overlap_ordinary_mixed": len(set(banks["ordinary"]) & set(banks["mixed"])),
        "scores": {p: dict(sorted(s.items())) for p, s in score.items()},
    }
    return {"project": stream.project, "banks": banks, "stats": stats}


def reads(stream: Stream, ranked: dict, item: Decision) -> dict:
    """Text of the retained applicable canonical rule per policy ('' if none). Perfect retrieval."""
    cells = check_structure(stream)
    if ranked.get("project") != stream.project or set(ranked.get("banks", ())) != set(POLICIES):
        _fail("ranked does not belong to this stream")
    if item not in stream.decisions or item.phase != "audit":
        _fail("item must be an audit decision of this stream")
    if item.family not in cells:
        _fail(f"unknown family {item.family!r}")
    rule = cells[item.family][0]
    if rule.available >= item.decided:
        _fail("time leakage: rule not available when the item was decided")
    out = {}
    for pol in POLICIES:
        bank = ranked["banks"][pol]
        if len(set(bank)) != len(bank) or not set(bank) <= set(cells):
            _fail(f"bank {pol!r} has duplicate or unknown families")
        if len(bank) != (len(cells) if pol == "all" else len(cells) // 3):
            _fail(f"bank {pol!r} has wrong capacity {len(bank)}")
        out[pol] = rule.note if item.family in bank else ""
    return out
