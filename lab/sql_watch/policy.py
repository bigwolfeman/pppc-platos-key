"""Defaults, verification spending and the promotion gate.

pseudocode
    select_targets(batch, reader, k):  # spend limited extra verification
        candidates = batch jobs whose role is "fit"            (gate jobs are always verified, never fitted)
        rank by p_wrong(reader, job) = P(sign of predicted ln-ratio is wrong) under the family residual sigma
        verify the k highest; the other plan is executed ONLY for those (and for gate jobs)
    gate(candidate, active, gate_receipts):                       # independent of fit: gate receipts are never fitted
        d = sum over gate receipts of cost(active choice) - cost(candidate choice)   (ticks or cpu, per store metric)
        promote iff n >= min_gate and d > 0 and improved > regressed
"""

from __future__ import annotations

from .features import frozen
from .learn import decide, p_wrong
from .receipt import role_of

DEFAULTS = {
    "batch_size": 10,
    "targets_per_batch": 3,
    "min_gate": 6,
    "metric": "ticks",
}


def select_targets(batch, reader, k):
    """Indexes into `batch` of the k fit jobs most likely to be decided wrongly (stable tie order)."""
    cand = [(i, p_wrong(reader, j)) for i, j in enumerate(batch) if role_of(j) == "fit"]
    cand.sort(key=lambda t: (-t[1], t[0]))
    return sorted(i for i, _ in cand[:k])


def gate(candidate, active, receipts, metric, min_gate):
    """Compare two readers (None = frozen heuristic) on verified gate receipts. Costs come from the receipts."""
    d = improved = regressed = 0.0
    for body in receipts:
        job = body["job"]
        cost = [c["ticks" if metric == "ticks" else "cpu_ns"] for c in body["costs"]]
        a, c = cost[decide(active, job)], cost[decide(candidate, job)]
        d += a - c
        improved += c < a
        regressed += c > a
    n = len(receipts)
    ok = n >= min_gate and d > 0 and improved > regressed
    return {"n": n, "gain": d, "improved": int(improved), "regressed": int(regressed), "promote": bool(ok)}


def frozen_regret(body, metric="ticks"):
    """What the frozen heuristic lost on a verified receipt versus the cheaper plan."""
    cost = [c["ticks" if metric == "ticks" else "cpu_ns"] for c in body["costs"]]
    return cost[frozen(body["job"])] - min(cost)
