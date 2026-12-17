"""Paired analysis of matched held-out test tasks for the guard study. Pure functions over compact rows.

A row is {arm, seed, id, window, category, reward, supported, changed, op, documented, chosen} (``op`` and
``documented`` only meaningful when supported). ``id`` is a hash of the task id: the same task is the same id in every
arm. A unit is one test task; each learner arm contributes the mean over its seeds, ``docs`` has one run. Two intervals:
a task bootstrap within category and a window-cluster bootstrap (resample windows, pool their tasks). Fixed rng.
"""

from __future__ import annotations

import random
from collections import defaultdict

CATS = ("hidden", "fully_specified")
LEARNERS = ("local_optimistic", "local_conservative", "typed_conservative")
ARMS = ("docs", *LEARNERS)
DRAWS = 4000
RNG = 12345


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def per_task(rows, arm, field="reward", sel=None):
    """{id: (category, window, supported, mean of field over seeds)}"""
    acc, meta = defaultdict(list), {}
    for r in rows:
        if r["arm"] == arm and (sel is None or sel(r)):
            acc[r["id"]].append(r[field])
            meta[r["id"]] = (r["category"], r["window"], r["supported"])
    return {k: (*meta[k], _mean(v)) for k, v in acc.items()}


def wrong_flags(rows, docs_reward):
    """Add per row: help / wrong / neutral change against the docs reward of the same task."""
    for r in rows:
        d = docs_reward.get(r["id"])
        r["help"] = int(bool(r["changed"]) and d is not None and r["reward"] > d)
        r["wrong"] = int(bool(r["changed"]) and d is not None and r["reward"] < d)
    return rows


def _boot_units(units, draws=DRAWS, seed=RNG):
    """units: list of (window, value). Returns [task-bootstrap, window-cluster] 95% intervals of the mean."""
    if not units:
        return None, None
    rng = random.Random(seed)
    vals = [v for _, v in units]
    n = len(vals)
    tb = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    by = defaultdict(list)
    for w, v in units:
        by[w].append(v)
    ws = sorted(by)
    sums = {w: sum(by[w]) for w in ws}
    cnt = {w: len(by[w]) for w in ws}
    cb = []
    for _ in range(draws):
        pick = [ws[rng.randrange(len(ws))] for _ in ws]
        c = sum(cnt[w] for w in pick)
        cb.append(sum(sums[w] for w in pick) / c)
    cb.sort()
    k = int(0.025 * draws)
    return [tb[k], tb[draws - k - 1]], [cb[k], cb[draws - k - 1]]


def contrast(ta, tb, cat=None, only_supported=False):
    """Paired mean of ta - tb over tasks (in percentage points when values are rewards)."""
    keys = [k for k in ta if k in tb and (cat is None or ta[k][0] == cat) and (not only_supported or ta[k][2])]
    units = [(ta[k][1], ta[k][3] - tb[k][3]) for k in keys]
    if not units:
        return {"n_tasks": 0}
    ci_t, ci_w = _boot_units(units)
    wins = defaultdict(list)
    for w, v in units:
        wins[w].append(v)
    per_window = {str(w): [100 * _mean(v), len(v)] for w, v in sorted(wins.items())}
    return {
        "n_tasks": len(units),
        "mean_diff": 100 * _mean(v for _, v in units),
        "ci95_tasks": [100 * x for x in ci_t],
        "ci95_windows": [100 * x for x in ci_w],
        "windows_positive": [sum(_mean(v) > 0 for v in wins.values()), len(wins)],
        "windows_negative": [sum(_mean(v) < 0 for v in wins.values()), len(wins)],
        "per_window": per_window,
    }


def seed_contrast(rows, a, b, cat=None):
    """Seed s of arm a minus seed s of arm b, on the same tasks (only the jitter is shared)."""
    out = {}
    for s in sorted({r["seed"] for r in rows if r["arm"] == a}):
        ra = {r["id"]: r["reward"] for r in rows if r["arm"] == a and r["seed"] == s and (cat is None or r["category"] == cat)}
        rb = {r["id"]: r["reward"] for r in rows if r["arm"] == b and r["seed"] == s and (cat is None or r["category"] == cat)}
        out[s] = 100 * _mean(ra[k] - rb[k] for k in ra if k in rb)
    return {"per_seed": out, "positive": [sum(v > 0 for v in out.values()), len(out)]}


def rates(rows, arm):
    """Official-style scores and the change ledger for one arm. Counts are k and n over episodes."""
    out = {}
    for c in (None, *CATS):
        rs = [r for r in rows if r["arm"] == arm and (c is None or r["category"] == c)]
        sup = [r for r in rs if r["supported"]]
        ch = [r for r in sup if r["changed"]]
        out[c or "all"] = {
            "episodes": len(rs),
            "reward_sum": sum(r["reward"] for r in rs),
            "score": 100 * _mean(r["reward"] for r in rs),
            "supported": len(sup),
            "supported_share": len(sup) / len(rs) if rs else None,
            "reward_on_supported_sum": sum(r["reward"] for r in sup),
            "changed": len(ch),
            "help": sum(r.get("help", 0) for r in ch),
            "wrong": sum(r.get("wrong", 0) for r in ch),
            "neutral": len(ch) - sum(r.get("help", 0) + r.get("wrong", 0) for r in ch),
            "changed_reward_sum": sum(r["reward"] for r in ch),
        }
    ops = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        if r["arm"] == arm and r["supported"]:
            o = ops[r["op"]]
            o[0] += 1
            o[1] += r["changed"]
            o[2] += r.get("help", 0)
            o[3] += r.get("wrong", 0)
    out["per_operation[supported,changed,help,wrong]"] = dict(sorted(ops.items()))
    return out


def summarize(rows) -> dict:
    docs_reward = {r["id"]: r["reward"] for r in rows if r["arm"] == "docs"}
    wrong_flags(rows, docs_reward)
    tasks = {a: per_task(rows, a) for a in ARMS}
    wrong_rate = {a: per_task(rows, a, "wrong", sel=lambda r: r["supported"]) for a in LEARNERS}
    res = {"n_test_tasks": len(docs_reward), "arms": {a: rates(rows, a) for a in ARMS}, "contrasts": {}, "wrong_rate_fully_specified": {}}
    pairs = [
        ("local_conservative", "local_optimistic"),
        ("local_conservative", "docs"),
        ("local_optimistic", "docs"),
        ("typed_conservative", "docs"),
        ("local_conservative", "typed_conservative"),
    ]
    for a, b in pairs:
        res["contrasts"][f"{a}-{b}"] = {
            "all": contrast(tasks[a], tasks[b]),
            "supported_only": contrast(tasks[a], tasks[b], only_supported=True),
            "hidden": contrast(tasks[a], tasks[b], "hidden"),
            "fully_specified": contrast(tasks[a], tasks[b], "fully_specified"),
            "seeds_all": seed_contrast(rows, a, b) if b != "docs" else None,
        }
    for a, b in pairs[:1]:  # wrong-change rate among supported Fully Specified tasks (secondary a)
        res["wrong_rate_fully_specified"][f"{a}-{b}"] = contrast(wrong_rate[a], wrong_rate[b], "fully_specified")
    # descriptive share of the optimistic Hidden gain retained by the conservative arm
    gc = res["contrasts"]["local_conservative-docs"]["hidden"].get("mean_diff")
    go = res["contrasts"]["local_optimistic-docs"]["hidden"].get("mean_diff")
    res["hidden_gain_retained"] = (gc / go) if gc is not None and go and go > 0 else None
    res["room"] = room(rows)
    res["verdicts"] = verdicts(res)
    return res


def room(rows) -> dict:
    sup = {r["id"]: r["category"] for r in rows if r["arm"] == "docs" and r["supported"]}
    changed = {a: sum(r["changed"] for r in rows if r["arm"] == a and r["supported"]) for a in LEARNERS}
    ids = defaultdict(dict)
    for r in rows:
        if r["arm"] in ("local_conservative", "local_optimistic"):
            ids[(r["id"], r["seed"])][r["arm"]] = r["chosen"]
    same = all(v.get("local_conservative") == v.get("local_optimistic") for v in ids.values())
    out = {
        "supported_hidden_tasks": sum(c == "hidden" for c in sup.values()),
        "supported_fully_specified_tasks": sum(c == "fully_specified" for c in sup.values()),
        "changed_supported_episodes": changed,
        "conservative_and_optimistic_identical_everywhere": same,
    }
    out["no_room"] = bool(not any(changed.values()) or same or out["supported_hidden_tasks"] == 0 or out["supported_fully_specified_tasks"] == 0)
    return out


def _word(x, side):
    """supported / not supported / can't tell for one contrast. side=+1: predicted positive, -1: predicted negative."""
    if not x or not x.get("n_tasks"):
        return "missing"
    t, w = x["ci95_tasks"], x["ci95_windows"]
    if side > 0:
        if t[0] > 0 and w[0] > 0:
            return "supported"
        return "not supported" if t[1] < 0 else "can't tell"
    if t[1] < 0 and w[1] < 0:
        return "supported"
    return "not supported" if t[0] > 0 else "can't tell"


def verdicts(res) -> dict:
    c = res["contrasts"]
    v = {
        "main_all_tasks_conservative_above_optimistic": _word(c["local_conservative-local_optimistic"]["all"], +1),
        "wrong_change_rate_fully_specified_lower": _word(res["wrong_rate_fully_specified"].get("local_conservative-local_optimistic"), -1),
        "conservative_hidden_gain_over_docs": _word(c["local_conservative-docs"]["hidden"], +1),
    }
    if res["room"]["no_room"]:
        v = {k: "can't tell (no room)" for k in v}
    return v
