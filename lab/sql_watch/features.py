"""Frozen original heuristic, public features and the human expert cost model.

pseudocode
    frozen(job)   = index iff 3*q*(1-p) > 9, p = job.p/100        # the older study's closed form, unchanged
    phi(job)      = [1, ln q, ln n, ln p, ln(1-p), ln r (0 if unused), is_head, is_tail]
    prior weights = a vector w0 with phi(job).w0 == ln(3*q*(1-p)/9): sign(phi.w0) is exactly `frozen`
    expert(job)   = hand-written structural tick model per family (rows visited, build, lookups)

Features use only the public job description. They never contain a measured cost.
"""

from __future__ import annotations

import math

from .worlds import FAMILIES, R_FAMILIES

DIM = 8
FEATURE_NAMES = ("bias", "ln_q", "ln_n", "ln_p", "ln_1_minus_p", "ln_r", "head", "tail")
ENCODER = "sqlwatch-features-v1"
PRIOR_SHARED = (-math.log(3.0), 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)


def frozen(job) -> int:
    """The original heuristic. 1 = build the index, 0 = scan. Ties scan."""
    return int(3 * job["q"] * (1 - job["p"] / 100) > 9)


def phi(job) -> list[float]:
    p = job["p"] / 100
    r = job["r"] / 100
    return [
        1.0,
        math.log(job["q"]),
        math.log(job["n"]),
        math.log(p),
        math.log(1 - p),
        math.log(r) if job["family"] in R_FAMILIES else 0.0,
        float(job["layout"] == "head"),
        float(job["layout"] == "tail"),
    ]


def expand(job) -> list[float]:
    """Shared block followed by one block per family (only the job's family is nonzero)."""
    base = phi(job)
    out = list(base)
    for fam in FAMILIES:
        out.extend(base if fam == job["family"] else [0.0] * DIM)
    return out


def full_dim() -> int:
    return DIM * (1 + len(FAMILIES))


def prior_weights() -> list[float]:
    return list(PRIOR_SHARED) + [0.0] * (DIM * len(FAMILIES))


# ---- human expert ---------------------------------------------------------------------------------------------
# Structural tick model. Prior constants were read off development-seed traces (seed 20261215, disjoint from every
# smoke and trial job) and rounded; the calibrated expert re-fits them on the same verified receipts the watcher uses.

SCAN_TERMS = 3  # q, q*rows_scanned, q*sorted_rows
INDEX_TERMS = 4  # n, q, q*rows_index, q*lookups
EXPERT_PRIOR = {"scan": (1.3, 0.33, 0.71), "index": (0.95, 3.7, 0.34, 0.17)}


def _matches(job) -> int:
    return job["n"] * job["p"] // 100


def scan_terms(job) -> list[float]:
    n, q, m, f = job["n"], job["q"], _matches(job), job["family"]
    if f == "exists_limit":
        rows = {"head": 1.0, "tail": n - m + 1.0, "random": (n + 1.0) / (m + 1.0)}[job["layout"]]
    else:
        rows = float(n)
    sorted_rows = float(m) if f == "order_limit" else 0.0
    return [float(q), q * rows, q * sorted_rows]


def index_terms(job) -> list[float]:
    n, q, m, f = job["n"], job["q"], _matches(job), job["family"]
    r = job["r"] / 100
    rows = {"sum_eq": m, "exists_limit": 1, "count_range": m, "cover2_sum": m * r, "order_limit": m * r}[f]
    lookups = {"sum_eq": m, "order_limit": m * r}.get(f, 0)
    return [float(n), float(q), q * float(rows), q * float(lookups)]


def expert_costs(job, coef=EXPERT_PRIOR) -> tuple[float, float]:
    s = sum(c * t for c, t in zip(coef["scan"], scan_terms(job)))
    i = sum(c * t for c, t in zip(coef["index"], index_terms(job)))
    return s, i


def expert(job, coef=EXPERT_PRIOR) -> int:
    s, i = expert_costs(job, coef)
    return int(i < s)
