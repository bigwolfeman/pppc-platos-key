"""Portable evaluator for the Farm proposal-construction comparison.

Pure Python and NumPy. It reads rows only; it never runs a model, a GPU, the simulator or the network.
Experiment: ../experiments/planned/2026-12-15-farm-proposal-construction.md (a planned experiment; this
module is the paired-statistics step only and implies no launch).

Pseudocode (same control flow as the code):

    compare(rows):
        gates:  rows is a list of dicts with exactly the fields id, difficulty, arms
                id is a non-empty str, unique over all rows; difficulty is the int 3 or 5
                arms has exactly fixed, learned, inverted, static, shuffled, early
                each arm has exactly score, success, profit, status, plan, seconds, unique, proposals
                score finite real; success bool; profit int; status == "completed"; plan = 64 lowercase hex
                seconds finite and >= 0; unique int in 1..4; proposals int == 4
                coverage: 64 rows of difficulty 3, 128 rows of difficulty 5
                invariant: inside one task, two arms with the same plan string hash have the same
                           score, success and profit (seconds may differ: it is a clock)
                a failed gate raises GateError listing every failure; nothing is scored partially
        for each difficulty d in (3, 5):
            sort tasks by id
            rng = default_rng(0)                     # restarted for each difficulty
            idx = rng.integers(0, n, (10_000, n))    # whole-task draws, shared by every contrast and metric
            per arm: totals and means of score, success, profit, seconds, unique (plus the unique histogram)
            for (a, b) in CONTRASTS:                 # a minus b, task by task
                score:   mean difference, percentile 95% interval over idx, counts better / worse / tie
                plans_changed: tasks where the plan hashes differ
                profit:  mean and total difference, interval, counts higher / lower / equal
                success: gained (a succeeds, b does not), lost, net, paired mean difference and interval
                seconds, unique: mean difference (no interval)
        primary = the d5 learned_minus_fixed contrast on score (copied to ``primary``)

Contrasts, each a minus b, reported for d3 and d5 separately: learned minus fixed, inverted, static,
shuffled, early, and static minus fixed. "Success" is the official reference-success flag of a row.
A tie means exact equality; an identical plan always gives an identical outcome (a gate), so no tolerance
is needed.

Draw order (so a reader can reproduce): for each of d3 and d5 a fresh ``default_rng(0)``, then one call
``integers(0, n, (10_000, n))`` over the tasks sorted by id. Interval = percentiles 2.5 and 97.5 of the
draw means of the per-task difference.

Summary: see ``compare`` and tests/unit/test_fsearch_stats.py. Every value is a JSON type.
"""

from __future__ import annotations

import math
import numbers
import re

import numpy as np

SCHEMA = "farm_search_stats/1"
ARMS = ("fixed", "learned", "inverted", "static", "shuffled", "early")
DIFFICULTIES = (3, 5)
COVERAGE = {3: 64, 5: 128}
ROW_FIELDS = frozenset(("id", "difficulty", "arms"))
ARM_FIELDS = frozenset(("score", "success", "profit", "status", "plan", "seconds", "unique", "proposals"))
STATUS = "completed"
PROPOSALS = 4
UNIQUE_RANGE = (1, 4)
N_BOOT = 10_000
BOOT_SEED = 0
CI_PERCENT = (2.5, 97.5)
# (a, b) means a minus b. The primary is learned minus fixed on d5 score.
CONTRASTS = {
    "learned_minus_fixed": ("learned", "fixed"),
    "learned_minus_inverted": ("learned", "inverted"),
    "learned_minus_static": ("learned", "static"),
    "learned_minus_shuffled": ("learned", "shuffled"),
    "learned_minus_early": ("learned", "early"),
    "static_minus_fixed": ("static", "fixed"),
}
PRIMARY = {"difficulty": 5, "contrast": "learned_minus_fixed", "metric": "score"}
_PLAN = re.compile(r"[0-9a-f]{64}")
_MAX_FAILURES = 50


class GateError(ValueError):
    """A validation gate failed. The run is broken; fix it and run again."""

    def __init__(self, failures):
        self.failures = list(failures)
        super().__init__("; ".join(self.failures))


def _is_int(v):
    return isinstance(v, numbers.Integral) and not isinstance(v, (bool, np.bool_))


def _is_num(v):
    return isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_)) and math.isfinite(v)


def _check_arm(where, arm, out):
    if not isinstance(arm, dict):
        out.append(f"{where}: arm is not a dict")
        return
    if set(arm) != ARM_FIELDS:
        out.append(f"{where}: fields {sorted(map(str, arm))} != {sorted(ARM_FIELDS)}")
        return
    if not _is_num(arm["score"]):
        out.append(f"{where}: score {arm['score']!r} is not a finite number")
    if not isinstance(arm["success"], bool):
        out.append(f"{where}: success {arm['success']!r} is not a bool")
    if not _is_int(arm["profit"]):
        out.append(f"{where}: profit {arm['profit']!r} is not an int")
    if arm["status"] != STATUS:
        out.append(f"{where}: status {arm['status']!r} != {STATUS!r}")
    if not (isinstance(arm["plan"], str) and _PLAN.fullmatch(arm["plan"])):
        out.append(f"{where}: plan is not a lowercase sha256 hex string")
    if not _is_num(arm["seconds"]) or arm["seconds"] < 0:
        out.append(f"{where}: seconds {arm['seconds']!r} is not a finite number >= 0")
    lo, hi = UNIQUE_RANGE
    if not (_is_int(arm["unique"]) and lo <= arm["unique"] <= hi):
        out.append(f"{where}: unique {arm['unique']!r} is not an int in {lo}..{hi}")
    if not (_is_int(arm["proposals"]) and arm["proposals"] == PROPOSALS):
        out.append(f"{where}: proposals {arm['proposals']!r} != {PROPOSALS}")


def _validate(rows):
    """Raise GateError listing every failed gate (capped); return nothing."""
    fails = []
    if not isinstance(rows, (list, tuple)):
        raise GateError(["rows is not a list"])
    seen = set()
    counts = dict.fromkeys(DIFFICULTIES, 0)
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            fails.append(f"row {i}: not a dict")
            continue
        if set(row) != ROW_FIELDS:
            fails.append(f"row {i}: fields {sorted(map(str, row))} != {sorted(ROW_FIELDS)}")
            continue
        rid = row["id"]
        if not (isinstance(rid, str) and rid):
            fails.append(f"row {i}: id {rid!r} is not a non-empty str")
            continue
        where = f"row {rid!r}"
        if rid in seen:
            fails.append(f"{where}: duplicate id")
        seen.add(rid)
        d = row["difficulty"]
        if _is_int(d) and d in COVERAGE:
            counts[int(d)] += 1
        else:
            fails.append(f"{where}: difficulty {d!r} is not 3 or 5")
        arms = row["arms"]
        if not isinstance(arms, dict) or set(arms) != set(ARMS):
            fails.append(
                f"{where}: arms {sorted(map(str, arms)) if isinstance(arms, dict) else arms!r} != {sorted(ARMS)}"
            )
            continue
        before = len(fails)
        for name in ARMS:
            _check_arm(f"{where} arm {name}", arms[name], fails)
        if len(fails) != before:
            continue
        outcome = {}
        for name in ARMS:
            a = arms[name]
            key = (a["score"], a["success"], a["profit"])
            first = outcome.setdefault(a["plan"], (name, key))
            if first[1] != key:
                fails.append(
                    f"{where}: arms {first[0]} and {name} share plan {a['plan'][:12]} but outcomes "
                    f"{first[1]} != {key} (score, success, profit)"
                )
    for d, want in COVERAGE.items():
        if counts[d] != want:
            fails.append(f"coverage: {counts[d]} rows of difficulty {d}, expected {want}")
    if fails:
        if len(fails) > _MAX_FAILURES:
            extra = len(fails) - _MAX_FAILURES
            fails = fails[:_MAX_FAILURES] + [f"... and {extra} more failures"]
        raise GateError(fails)


def _interval(means):
    lo, hi = np.percentile(means, CI_PERCENT)
    return [float(lo), float(hi)]


def _paired(diff, idx):
    """Mean of a per-task difference vector with its paired percentile interval."""
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), _interval(means)


def _arm_table(tasks, arm):
    n = len(tasks)
    cells = [t["arms"][arm] for t in tasks]
    score = [c["score"] for c in cells]
    profit = [c["profit"] for c in cells]
    seconds = [c["seconds"] for c in cells]
    unique = [c["unique"] for c in cells]
    k = sum(c["success"] for c in cells)
    return {
        "n": n,
        "score_total": float(math.fsum(score)),
        "score_mean": float(math.fsum(score) / n),
        "successes": int(k),
        "success_rate": k / n,
        "profit_total": int(sum(profit)),
        "profit_mean": sum(profit) / n,
        "seconds_total": float(math.fsum(seconds)),
        "seconds_mean": float(math.fsum(seconds) / n),
        "proposals_total": int(sum(c["proposals"] for c in cells)),
        "unique_total": int(sum(unique)),
        "unique_mean": sum(unique) / n,
        "unique_counts": {str(u): unique.count(u) for u in range(UNIQUE_RANGE[0], UNIQUE_RANGE[1] + 1)},
    }


def _contrast(tasks, a, b, idx):
    n = len(tasks)
    ca = [t["arms"][a] for t in tasks]
    cb = [t["arms"][b] for t in tasks]

    def diffs(key):
        return np.array([float(x[key]) - float(y[key]) for x, y in zip(ca, cb)], dtype=np.float64)

    def counts(key):
        hi = sum(x[key] > y[key] for x, y in zip(ca, cb))
        lo = sum(x[key] < y[key] for x, y in zip(ca, cb))
        return int(hi), int(lo), int(n - hi - lo)

    s_mean, s_ci = _paired(diffs("score"), idx)
    better, worse, tie = counts("score")
    p_diff = np.array([x["profit"] - y["profit"] for x, y in zip(ca, cb)], dtype=np.float64)
    p_mean, p_ci = _paired(p_diff, idx)
    p_hi, p_lo, p_eq = counts("profit")
    u_diff = np.array([x["success"] - y["success"] for x, y in zip(ca, cb)], dtype=np.float64)
    u_mean, u_ci = _paired(u_diff, idx)
    gained = sum(x["success"] and not y["success"] for x, y in zip(ca, cb))
    lost = sum(y["success"] and not x["success"] for x, y in zip(ca, cb))
    changed = sum(x["plan"] != y["plan"] for x, y in zip(ca, cb))
    return {
        "a": a,
        "b": b,
        "n": n,
        "score": {
            "mean_diff": s_mean,
            "ci95": s_ci,
            "better": better,
            "worse": worse,
            "tie": tie,
        },
        "plans_changed": int(changed),
        "profit": {
            "mean_diff": p_mean,
            "total_diff": int(sum(x["profit"] - y["profit"] for x, y in zip(ca, cb))),
            "ci95": p_ci,
            "higher": p_hi,
            "lower": p_lo,
            "equal": p_eq,
        },
        "success": {
            "a": int(sum(x["success"] for x in ca)),
            "b": int(sum(y["success"] for y in cb)),
            "gained": int(gained),
            "lost": int(lost),
            "net": int(gained - lost),
            "mean_diff": u_mean,
            "ci95": u_ci,
        },
        "seconds_mean_diff": float(diffs("seconds").mean()),
        "unique_mean_diff": float(diffs("unique").mean()),
    }


def _difficulty_report(tasks):
    n = len(tasks)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n, (N_BOOT, n))
    return {
        "n": n,
        "arms": {arm: _arm_table(tasks, arm) for arm in ARMS},
        "contrasts": {name: _contrast(tasks, a, b, idx) for name, (a, b) in CONTRASTS.items()},
    }


def compare(rows):
    """Validate ``rows`` and return the JSON-serializable summary. Raises GateError on any failed gate."""
    _validate(rows)
    report = {}
    for d in DIFFICULTIES:
        tasks = sorted((r for r in rows if r["difficulty"] == d), key=lambda r: r["id"])
        report[f"d{d}"] = _difficulty_report(tasks)
    primary = report[f"d{PRIMARY['difficulty']}"]["contrasts"][PRIMARY["contrast"]]
    return {
        "schema": SCHEMA,
        "arms": list(ARMS),
        "coverage": {f"d{d}": n for d, n in COVERAGE.items()},
        "method": {
            "bootstrap": "paired whole-task draws, percentile interval",
            "n_boot": N_BOOT,
            "seed": BOOT_SEED,
            "rng_restarted_per_difficulty": True,
            "ci_percent": list(CI_PERCENT),
            "tasks_sorted_by": "id",
        },
        "primary": {
            "name": f"d{PRIMARY['difficulty']}_{PRIMARY['contrast']}_{PRIMARY['metric']}",
            "mean_diff": primary["score"]["mean_diff"],
            "ci95": primary["score"]["ci95"],
            "n": primary["n"],
        },
        "difficulties": report,
    }
