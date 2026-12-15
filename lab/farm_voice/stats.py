"""Portable evaluator for the Farm state-reading comparison (offline, pure Python and NumPy).

It reads rows only; it never runs a model, a GPU, the simulator or the network. Protocol: ``PROTOCOL.md`` (frozen).
Experiment: ../experiments/planned/2026-12-15-activation-guided-farm-decisions.md (a planned experiment; this module
is the paired-statistics step only and implies no launch). Style twin: ``lab/farm_search/stats.py``.

Pseudocode (same control flow as the code):

    compare(rows):
        gates:  rows is a list of dicts with exactly the fields id, difficulty, crops, outcomes, scores
                id non-empty str, unique; difficulty is the int 3 or 5
                crops: non-empty list of str, strictly increasing (sorted, unique); m = len(crops)
                outcomes: m dicts with exactly score, profit, success, status
                          score finite real; profit int; success bool; status == "completed"
                scores: dict with exactly the ARMS keys, each a list of m finite reals
                coverage: 64 rows of difficulty 3, 128 rows of difficulty 5
                a failed gate raises GateError listing every failure; nothing is scored partially
        per task:  choice[arm]  = first index of the maximum of scores[arm]   # ties: first alphabetic crop
                   executed[arm] = outcomes[choice[arm]]                     # the arm's actual result
                   oracle       = outcomes with the highest score (first index; "best" allows ties)
        for each difficulty d in (3, 5):
            sort tasks by id
            rng = default_rng(0)                     # restarted for each difficulty
            idx = rng.integers(0, n, (10_000, n))    # whole-task draws, shared by every contrast and metric
            per arm: executed score / profit means, reference successes, oracle-best count, oracle gap
            for (a, b) in CONTRASTS:                 # a minus b on executed outcomes, task by task
                score:  mean difference, percentile 95% interval over idx, wins / losses / ties
                profit: mean difference, interval, higher / lower / equal
                success: a, b, gained, lost, net
                actions_changed: tasks where choice[a] != choice[b]
                available improvement: oracle score minus score of b (the reference): mean, tasks with headroom,
                                       fraction realized = mean_diff / mean headroom (None if no headroom)
            reversals (diagnostic): for every crop pair (c1 < c2 by name):
                states = tasks (by sorted id) holding both crops with strictly different outcome scores
                A = states where c1 verified-wins, B = states where c2 verified-wins
                match the k-th A with the k-th B, k < min(|A|, |B|)      # no state reused within the pair
                per arm, pick(state) = c2 if scores[c2] > scores[c1] else c1         # ties: first alphabetic
                    both_right = picks c1 in A-state and c2 in B-state
                    switched   = picks differ across the two states (both_right plus both_wrong)
                    same       = picks equal in both states (exactly one state is right)
        primary = the d5 context_minus_crop contrast on score (copied to ``primary``)

"Success" is the official reference-success flag of the executed row. A tie is exact equality. Contrasts a minus b
are reported for d3 and d5 separately and are not multiplicity adjusted; the matched pairs overlap across crop pairs
and are diagnostics only. Every value in the summary is a JSON type.
"""

from __future__ import annotations

import itertools
import math
import numbers

import numpy as np

SCHEMA = "farm_voice_stats/1"
ARMS = ("rate", "crop", "context", "early", "late", "inverted", "raw", "mlp_context", "mlp_raw", "mlp_engineered")
DIFFICULTIES = (3, 5)
COVERAGE = {3: 64, 5: 128}
ROW_FIELDS = frozenset(("id", "difficulty", "crops", "outcomes", "scores"))
OUTCOME_FIELDS = frozenset(("score", "profit", "success", "status"))
STATUS = "completed"
N_BOOT = 10_000
BOOT_SEED = 0
CI_PERCENT = (2.5, 97.5)


def _build_contrasts():
    """(a, b) means a minus b. The first is the primary (d5 score); duplicates are dropped in order."""
    pairs = [("context", "crop")]
    pairs += [("context", b) for b in ARMS if b != "context"]
    pairs += [("mlp_context", b) for b in ("mlp_engineered", "rate", "crop", "context", "mlp_raw")]
    pairs += [("mlp_engineered", b) for b in ("rate", "context", "crop")]
    out = {}
    for a, b in pairs:
        out.setdefault(f"{a}_minus_{b}", (a, b))
    return out


CONTRASTS = _build_contrasts()
PRIMARY = {"difficulty": 5, "contrast": "context_minus_crop", "metric": "score"}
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


def _check_row(where, row, out):
    """Check one row with the right fields and a str id; append every failure to ``out``."""
    d = row["difficulty"]
    if not (_is_int(d) and d in COVERAGE):
        out.append(f"{where}: difficulty {d!r} is not 3 or 5")
    crops = row["crops"]
    if not (isinstance(crops, list) and crops and all(isinstance(c, str) and c for c in crops)):
        out.append(f"{where}: crops is not a non-empty list of non-empty str")
        return
    if any(a >= b for a, b in itertools.pairwise(crops)):
        out.append(f"{where}: crops {crops!r} are not sorted and unique")
    m = len(crops)
    outcomes = row["outcomes"]
    if not isinstance(outcomes, list) or len(outcomes) != m:
        out.append(f"{where}: outcomes is not a list of {m} (one per crop)")
    else:
        for j, o in enumerate(outcomes):
            w = f"{where} outcome {j}"
            if not isinstance(o, dict) or set(o) != OUTCOME_FIELDS:
                got = sorted(map(str, o)) if isinstance(o, dict) else "not a dict"
                out.append(f"{w}: fields {got} != {sorted(OUTCOME_FIELDS)}")
                continue
            if not _is_num(o["score"]):
                out.append(f"{w}: score {o['score']!r} is not a finite number")
            if not _is_int(o["profit"]):
                out.append(f"{w}: profit {o['profit']!r} is not an int")
            if not isinstance(o["success"], bool):
                out.append(f"{w}: success {o['success']!r} is not a bool")
            if o["status"] != STATUS:
                out.append(f"{w}: status {o['status']!r} != {STATUS!r}")
    scores = row["scores"]
    if not isinstance(scores, dict) or set(scores) != set(ARMS):
        got = sorted(map(str, scores)) if isinstance(scores, dict) else scores
        out.append(f"{where}: scores arms {got!r} != {sorted(ARMS)}")
        return
    for arm in ARMS:
        s = scores[arm]
        if not isinstance(s, list) or len(s) != m:
            out.append(f"{where} arm {arm}: scores is not a list of {m} (one per crop)")
        elif not all(_is_num(v) for v in s):
            out.append(f"{where} arm {arm}: scores contain a non-finite or non-numeric value")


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
        if rid in seen:
            fails.append(f"row {rid!r}: duplicate id")
        seen.add(rid)
        d = row["difficulty"]
        if _is_int(d) and d in COVERAGE:
            counts[int(d)] += 1
        _check_row(f"row {rid!r}", row, fails)
    for d, want in COVERAGE.items():
        if counts[d] != want:
            fails.append(f"coverage: {counts[d]} rows of difficulty {d}, expected {want}")
    if fails:
        if len(fails) > _MAX_FAILURES:
            extra = len(fails) - _MAX_FAILURES
            fails = fails[:_MAX_FAILURES] + [f"... and {extra} more failures"]
        raise GateError(fails)


def _argmax(values):
    """First index of the maximum: exact ties choose the first (alphabetically first) crop."""
    best = 0
    for j in range(1, len(values)):
        if values[j] > values[best]:
            best = j
    return best


def _prepare(task):
    """Per-task numbers: choice index per arm, the oracle index and the outcome score vector."""
    out = task["outcomes"]
    s = [float(o["score"]) for o in out]
    return {
        "id": task["id"],
        "crops": task["crops"],
        "score": s,
        "profit": [int(o["profit"]) for o in out],
        "success": [o["success"] for o in out],
        "choice": {arm: _argmax(task["scores"][arm]) for arm in ARMS},
        "arm_scores": task["scores"],
        "oracle": _argmax(s),
    }


def _interval(means):
    lo, hi = np.percentile(means, CI_PERCENT)
    return [float(lo), float(hi)]


def _paired(diff, idx):
    """Mean of a per-task difference vector with its paired percentile interval."""
    return float(diff.mean()), _interval(diff[idx].mean(axis=1))


def _executed(tasks, arm, field):
    return [t[field][t["choice"][arm]] for t in tasks]


def _oracle_value(tasks, field):
    return [t[field][t["oracle"]] for t in tasks]


def _arm_table(tasks, arm):
    n = len(tasks)
    score = _executed(tasks, arm, "score")
    profit = _executed(tasks, arm, "profit")
    best = [t["score"][t["oracle"]] for t in tasks]
    return {
        "n": n,
        "score_total": float(math.fsum(score)),
        "score_mean": float(math.fsum(score) / n),
        "successes": int(sum(_executed(tasks, arm, "success"))),
        "profit_total": int(sum(profit)),
        "profit_mean": sum(profit) / n,
        "oracle_best": int(sum(s == b for s, b in zip(score, best, strict=True))),
        "oracle_gap_mean": float(math.fsum(b - s for s, b in zip(score, best, strict=True)) / n),
    }


def _oracle_table(tasks):
    n = len(tasks)
    score = _oracle_value(tasks, "score")
    profit = _oracle_value(tasks, "profit")
    return {
        "n": n,
        "score_total": float(math.fsum(score)),
        "score_mean": float(math.fsum(score) / n),
        "successes": int(sum(_oracle_value(tasks, "success"))),
        "profit_total": int(sum(profit)),
        "profit_mean": sum(profit) / n,
        "tasks_with_choice": int(sum(len(t["crops"]) >= 2 for t in tasks)),
        "tasks_with_headroom": int(sum(max(t["score"]) > min(t["score"]) for t in tasks)),
        "deployable": False,
    }


def _contrast(tasks, a, b, idx):
    n = len(tasks)
    sa = np.array(_executed(tasks, a, "score"))
    sb = np.array(_executed(tasks, b, "score"))
    pa = np.array(_executed(tasks, a, "profit"), dtype=np.int64)
    pb = np.array(_executed(tasks, b, "profit"), dtype=np.int64)
    ka = np.array(_executed(tasks, a, "success"), dtype=bool)
    kb = np.array(_executed(tasks, b, "success"), dtype=bool)
    s_mean, s_ci = _paired(sa - sb, idx)
    p_mean, p_ci = _paired((pa - pb).astype(float), idx)
    best = np.array([t["score"][t["oracle"]] for t in tasks])
    room = best - sb
    room_mean = float(room.mean())
    return {
        "a": a,
        "b": b,
        "n": n,
        "score": {
            "mean_a": float(sa.mean()),
            "mean_b": float(sb.mean()),
            "mean_diff": s_mean,
            "ci95": s_ci,
            "wins": int((sa > sb).sum()),
            "losses": int((sa < sb).sum()),
            "ties": int((sa == sb).sum()),
        },
        "actions_changed": int(sum(t["choice"][a] != t["choice"][b] for t in tasks)),
        "profit": {
            "mean_a": float(pa.mean()),
            "mean_b": float(pb.mean()),
            "mean_diff": p_mean,
            "total_diff": int((pa - pb).sum()),
            "ci95": p_ci,
            "higher": int((pa > pb).sum()),
            "lower": int((pa < pb).sum()),
            "equal": int((pa == pb).sum()),
        },
        "success": {
            "a": int(ka.sum()),
            "b": int(kb.sum()),
            "gained": int((ka & ~kb).sum()),
            "lost": int((~ka & kb).sum()),
            "net": int(ka.sum() - kb.sum()),
        },
        "available_improvement": {
            "reference": b,
            "mean": room_mean,
            "tasks_with_headroom": int((room > 0).sum()),
            "fraction_realized": (s_mean / room_mean) if room_mean > 0 else None,
        },
    }


def _verdict(ci):
    """Protocol rule: a positive interval supports, a negative one is contrary, otherwise inconclusive."""
    if ci[0] > 0:
        return "supports"
    if ci[1] < 0:
        return "contrary"
    return "inconclusive"


def _reversals(tasks):
    """All crop-pair reversal diagnostics (descriptive, overlapping, not independent)."""
    states = {}
    for t in tasks:  # tasks are sorted by id, so every list below is in id order
        for i, j in itertools.combinations(range(len(t["crops"])), 2):
            if t["score"][i] != t["score"][j]:
                key = (t["crops"][i], t["crops"][j])
                states.setdefault(key, ([], []))[0 if t["score"][i] > t["score"][j] else 1].append((t, i, j))
    totals = {arm: {"both_right": 0, "switched": 0, "same": 0} for arm in ARMS}
    pairs = []
    matched_total = 0
    for key in sorted(states):
        wins_first, wins_second = states[key]
        k = min(len(wins_first), len(wins_second))
        if k == 0:
            continue
        per = {arm: {"both_right": 0, "switched": 0, "same": 0} for arm in ARMS}
        for (tx, ix, jx), (ty, iy, jy) in zip(wins_first[:k], wins_second[:k], strict=True):
            for arm in ARMS:
                px = tx["arm_scores"][arm]
                py = ty["arm_scores"][arm]
                pick_x_second = px[jx] > px[ix]  # ties choose the first alphabetic crop
                pick_y_second = py[jy] > py[iy]
                if pick_x_second != pick_y_second:
                    per[arm]["switched"] += 1
                    if not pick_x_second and pick_y_second:
                        per[arm]["both_right"] += 1
                else:
                    per[arm]["same"] += 1
        for arm in ARMS:
            for name, v in per[arm].items():
                totals[arm][name] += v
        matched_total += k
        pairs.append(
            {
                "pair": list(key),
                "states_first_wins": len(wins_first),
                "states_second_wins": len(wins_second),
                "matched": k,
                "arms": per,
            }
        )
    return {
        "pair_types": len(pairs),
        "pair_types_with_both_winners_possible": len(states),
        "matched_pairs": matched_total,
        "arms": totals,
        "pairs": pairs,
    }


def _difficulty_report(tasks):
    n = len(tasks)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n, (N_BOOT, n))
    return {
        "n": n,
        "arms": {arm: _arm_table(tasks, arm) for arm in ARMS},
        "oracle": _oracle_table(tasks),
        "contrasts": {name: _contrast(tasks, a, b, idx) for name, (a, b) in CONTRASTS.items()},
        "reversals": _reversals(tasks),
    }


def compare(rows):
    """Validate ``rows`` and return the JSON-serializable summary. Raises GateError on any failed gate."""
    _validate(rows)
    report = {}
    for d in DIFFICULTIES:
        tasks = sorted((r for r in rows if r["difficulty"] == d), key=lambda r: r["id"])
        report[f"d{d}"] = _difficulty_report([_prepare(t) for t in tasks])
    primary = report[f"d{PRIMARY['difficulty']}"]["contrasts"][PRIMARY["contrast"]]
    return {
        "schema": SCHEMA,
        "arms": list(ARMS),
        "contrasts": list(CONTRASTS),
        "coverage": {f"d{d}": n for d, n in COVERAGE.items()},
        "method": {
            "bootstrap": "paired whole-task draws, percentile interval",
            "n_boot": N_BOOT,
            "seed": BOOT_SEED,
            "rng_restarted_per_difficulty": True,
            "ci_percent": list(CI_PERCENT),
            "tasks_sorted_by": "id",
            "action": "first index of the maximum arm score (ties choose the first alphabetic crop)",
            "oracle": "highest outcome score, post hoc, not deployable; oracle_best counts ties",
        },
        "primary": {
            "name": f"d{PRIMARY['difficulty']}_{PRIMARY['contrast']}_{PRIMARY['metric']}",
            "mean_diff": primary["score"]["mean_diff"],
            "ci95": primary["score"]["ci95"],
            "n": primary["n"],
            "verdict": _verdict(primary["score"]["ci95"]),
        },
        "difficulties": report,
    }
