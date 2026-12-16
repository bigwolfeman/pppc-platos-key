"""Comparison arms that are not the watcher: expert, table learner, trivial rules.

pseudocode
    expert_cal(receipts): rescale each coefficient of the expert's structural tick model by a ridge fit (relative error)
                          on the SAME verified fit receipts the watcher used (matched practice)
    table(receipts):      mean ln(scan/index) per (family, layout, q, p-bin, r-bin) cell; unseen cell -> frozen heuristic
"""

from __future__ import annotations

import numpy as np

from .features import EXPERT_PRIOR, INDEX_TERMS, SCAN_TERMS, expert, frozen, index_terms, scan_terms
from .learn import target

MU = 1.0  # shrink strength toward the human prior constants


def _fit(terms, prior, rows, ys, mu=MU):
    X = np.array(rows) * np.array(prior)  # contribution of each term under the prior constants
    y = np.array(ys, float)
    Xn = X / y[:, None]
    d = len(prior)
    A = Xn.T @ Xn + mu * np.eye(d)
    s = np.linalg.solve(A, Xn.T @ np.ones(len(y)) + mu * np.ones(d))
    return tuple(float(c) for c in np.maximum(s, 0.0) * np.array(prior))


def calibrate(bodies, metric="ticks"):
    """bodies: verified receipt bodies. Returns coefficient dict for features.expert."""
    if not bodies:
        return EXPERT_PRIOR
    jobs = [b["job"] for b in bodies]
    S = [b["costs"][0][metric] for b in bodies]
    I = [b["costs"][1][metric] for b in bodies]
    return {
        "scan": _fit(SCAN_TERMS, EXPERT_PRIOR["scan"], [scan_terms(j) for j in jobs], S),
        "index": _fit(INDEX_TERMS, EXPERT_PRIOR["index"], [index_terms(j) for j in jobs], I),
    }


def expert_decide(job, coef):
    return expert(job, coef)


def cell(job):
    return (job["family"], job["layout"], min(job["q"], 6), job["p"] // 25, job["r"] // 34)


def table_fit(bodies, metric="ticks"):
    acc = {}
    for b in bodies:
        y = target(b["costs"][0][metric], b["costs"][1][metric])
        acc.setdefault(cell(b["job"]), []).append(y)
    return {k: sum(v) / len(v) for k, v in acc.items()}


def table_decide(job, tab):
    k = cell(job)
    return int(tab[k] > 0) if k in tab else frozen(job)
