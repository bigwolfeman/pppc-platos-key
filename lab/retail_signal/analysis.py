"""Paired analysis of matched held-out test tasks. Pure functions over compact rows; no upstream imports.

A row is {arm, seed, id, window, category, reward, supported, deviates}. ``id`` is a hash of the task id: the same task
is the same id in every arm. A unit is one test task; each arm contributes the mean reward of that task over its seeds
(the fixed documented arm has one run). Intervals resample units (tasks) with replacement, separately within each
category, with a fixed rng. Counts of seeds are reported as k of n.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict

from .bridge import auc, logloss

CONTRASTS = (
    ("local", "docs"),
    ("local", "typed"),
    ("local", "shuffled"),
    ("typed", "docs"),
    ("shuffled", "docs"),
)
CATS = ("hidden", "fully_specified")


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def per_task(rows, arm):
    """{id: (category, window, mean reward over seeds)}"""
    acc = defaultdict(list)
    meta = {}
    for r in rows:
        if r["arm"] == arm:
            acc[r["id"]].append(r["reward"])
            meta[r["id"]] = (r["category"], r["window"])
    return {k: (*meta[k], _mean(v)) for k, v in acc.items()}


def per_seed(rows, arm, cat=None):
    acc = defaultdict(list)
    for r in rows:
        if r["arm"] == arm and (cat is None or r["category"] == cat):
            acc[r["seed"]].append(r["reward"])
    return {s: _mean(v) for s, v in sorted(acc.items())}


def boot(diffs, draws=4000, seed=12345):
    if not diffs:
        return None
    rng = random.Random(seed)
    n = len(diffs)
    ms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return [ms[int(0.025 * draws)], ms[int(0.975 * draws) - 1]]


def contrast(rows, a, b, cat):
    ta, tb = per_task(rows, a), per_task(rows, b)
    ids = sorted(k for k in ta if k in tb and (cat is None or ta[k][0] == cat))
    diffs = [ta[k][2] - tb[k][2] for k in ids]
    sa = per_seed(rows, a, cat)
    mb = _mean(r["reward"] for r in rows if r["arm"] == b and (cat is None or r["category"] == cat))
    seed_d = {s: v - mb for s, v in sa.items()} if len(per_seed(rows, b, cat)) == 1 else None
    out = {
        "n_tasks": len(ids),
        "mean_diff": _mean(diffs),
        "ci95_tasks": boot(diffs),
        "per_seed_vs_b_mean": seed_d,
        "seeds_positive": None if seed_d is None else [sum(v > 0 for v in seed_d.values()), len(seed_d)],
    }
    return out


def paired_seed_contrast(rows, a, b, cat):
    """Seed by seed when both arms have seeds with the same ids (learner vs learner)."""
    sa, sb = per_seed(rows, a, cat), per_seed(rows, b, cat)
    common = sorted(set(sa) & set(sb))
    d = {s: sa[s] - sb[s] for s in common}
    return {"per_seed": d, "seeds_positive": [sum(v > 0 for v in d.values()), len(d)]}


def coverage(rows, arm, docs_by_id):
    rs = [r for r in rows if r["arm"] == arm]
    if not rs:
        return None
    dev = [r for r in rs if r["deviates"]]
    out = {
        "episodes": len(rs),
        "supported": _mean(r["supported"] for r in rs),
        "deviates_from_docs": len(dev) / len(rs),
        "deviating_episodes": len(dev),
    }
    if dev:
        out["reward_on_deviating"] = _mean(r["reward"] for r in dev)
        m = [docs_by_id[r["id"]] for r in dev if r["id"] in docs_by_id]
        out["docs_reward_same_tasks"] = _mean(m)
        out["fixed_to_correct"] = sum(r["reward"] > docs_by_id[r["id"]] for r in dev if r["id"] in docs_by_id)
        out["broke_correct"] = sum(r["reward"] < docs_by_id[r["id"]] for r in dev if r["id"] in docs_by_id)
    return out


def signal(preq):
    """Prequential serving signal per arm: pooled (p, y) before each block update."""
    out = {}
    for arm, seeds in preq.items():
        per = []
        for s, items in seeds.items():
            pairs = [(p, y) for _op, _a, p, y in items]
            if not pairs:
                continue
            base = _mean(y for _, y in pairs)
            ll0 = logloss([(base, y) for _, y in pairs])
            per.append({"seed": s, "n": len(pairs), "auc": auc(pairs), "logloss": logloss(pairs), "logloss_base_rate": ll0, "base_rate": base})
        out[arm] = per
    return out


def summarize(rows, preq=None) -> dict:
    arms = sorted({r["arm"] for r in rows})
    docs = {k: v[2] for k, v in per_task(rows, "docs").items()}
    res = {"arms": {}, "contrasts": {}, "coverage": {}, "windows": {}}
    for arm in arms:
        res["arms"][arm] = {
            c: {"per_seed": per_seed(rows, arm, c), "mean": _mean(per_seed(rows, arm, c).values()), "n_tasks": len({r["id"] for r in rows if r["arm"] == arm and r["category"] == c})}
            for c in CATS
        }
        res["coverage"][arm] = coverage(rows, arm, docs)
    for a, b in CONTRASTS:
        if a in arms and b in arms:
            res["contrasts"][f"{a}-{b}"] = {c or "all": contrast(rows, a, b, c) for c in (*CATS, None)}
            if b != "docs":
                res["contrasts"][f"{a}-{b}"]["seed_paired_hidden"] = paired_seed_contrast(rows, a, b, "hidden")
    for a, b in (("local", "docs"), ("local", "typed")):
        if a in arms and b in arms:
            w = defaultdict(list)
            ta, tb = per_task(rows, a), per_task(rows, b)
            for k in ta:
                if k in tb and ta[k][0] == "hidden":
                    w[ta[k][1]].append(ta[k][2] - tb[k][2])
            res["windows"][f"{a}-{b}_hidden"] = {str(k): [_mean(v), len(v)] for k, v in sorted(w.items())}
    if preq:
        res["signal"] = signal(preq)
    return res


def verdict(res) -> dict:
    """The pre-registered main-prediction rule. Not a count of predictions."""
    h = res["contrasts"].get("local-docs", {}).get("hidden")
    t = res["contrasts"].get("local-typed", {}).get("hidden")
    s = res["contrasts"].get("local-shuffled", {}).get("hidden")
    if not h or not t or not s:
        return {"main": "missing"}
    ok = [x["ci95_tasks"][0] > 0 for x in (h, t, s)]
    bad = [x["ci95_tasks"][1] < 0 for x in (h, t, s)]
    if all(ok):
        word = "supported"
    elif any(bad):
        word = "not supported"
    else:
        word = "cannot tell"
    return {"main": word, "local_minus_docs_hidden": h["mean_diff"], "local_minus_typed_hidden": t["mean_diff"], "local_minus_shuffled_hidden": s["mean_diff"], "ci_lower_positive": ok}


def mean_finite(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else None
