"""Whole-group paired intervals and winner bookkeeping.

Pseudocode:
    per file score d_i = mean over TEST_PRICES of (cost_control_i - cost_treatment_i) / (n_i + 1)
    groups sorted by name; G group sums of d and G group counts
    draw 10000 samples of G group indices with NumPy default_rng(0)
    statistic = sum of drawn group sums / sum of drawn group counts
    interval = 2.5 and 97.5 percentiles; strictly above zero supports the treatment, strictly below opposes
"""

from __future__ import annotations

import numpy as np

DRAWS = 10_000


def group_interval(diff, groups, draws: int = DRAWS, seed: int = 0):
    diff = np.asarray(diff, dtype=float)
    if len(diff) != len(groups) or len(diff) == 0:
        raise ValueError("one group per file and at least one file")
    names = sorted(set(groups))
    index = {g: i for i, g in enumerate(names)}
    sums, counts = np.zeros(len(names)), np.zeros(len(names))
    for d, g in zip(diff, groups):
        sums[index[g]] += d
        counts[index[g]] += 1
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(names), size=(draws, len(names)))
    stat = sums[pick].sum(1) / counts[pick].sum(1)
    lo, hi = np.percentile(stat, [2.5, 97.5])
    return {"mean": float(diff.mean()), "ci": [float(lo), float(hi)], "groups": len(names), "files": int(len(diff))}


def verdict(ci) -> str:
    if ci[0] > 0:
        return "positive"
    if ci[1] < 0:
        return "negative"
    return "includes zero"
