"""Paired whole-unit bootstrap. Unit = one test case (batch pair with fresh batches); initializations averaged inside."""

from __future__ import annotations

import numpy as np

DRAWS = 10000


def paired(a, b, seed=0, draws=DRAWS):
    """Mean(a-b) with percentile 95% interval over units, and better/worse/tied counts."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    if n == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": n,
        "mean_diff": float(d.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "better": int((d > 1e-12).sum()),
        "worse": int((d < -1e-12).sum()),
        "tied": int((np.abs(d) <= 1e-12).sum()),
    }


def mean_ci(a, seed=0, draws=DRAWS):
    a = np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(draws, len(a)))
    m = a[idx].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return {"n": len(a), "mean": float(a.mean()), "lo": float(lo), "hi": float(hi)}
