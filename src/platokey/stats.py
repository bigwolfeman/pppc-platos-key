"""Paired bootstrap intervals. Every comparison in this repo is paired over the same items."""

from __future__ import annotations

import numpy as np


def paired_diff(a, b, n_boot: int = 10000, seed: int = 0, clusters=None, level: float = 0.95) -> dict:
    """Mean of (a - b) with a percentile bootstrap interval. clusters: optional group id per item; resample groups."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"need equal-length non-empty 1-d arrays, got {a.shape} and {b.shape}")
    d = a - b
    rng = np.random.default_rng(seed)
    if clusters is None:
        idx = rng.integers(0, d.size, size=(n_boot, d.size))
        boots = d[idx].mean(1)
    else:
        clusters = np.asarray(clusters)
        groups = [np.flatnonzero(clusters == c) for c in np.unique(clusters)]
        sums = np.array([d[g].sum() for g in groups])
        counts = np.array([g.size for g in groups])
        pick = rng.integers(0, len(groups), size=(n_boot, len(groups)))
        boots = sums[pick].sum(1) / counts[pick].sum(1)
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": int(d.size),
            "above_zero": bool(lo > 0), "below_zero": bool(hi < 0)}


def mean_ci(x, n_boot: int = 10000, seed: int = 0, level: float = 0.95) -> dict:
    x = np.asarray(x, dtype=np.float64)
    return paired_diff(x, np.zeros_like(x), n_boot, seed, level=level)


def auroc(scores_pos, scores_neg) -> float:
    """Probability a random positive outranks a random negative (ties count half). Anchor: 0.5 = chance."""
    p, n = np.asarray(scores_pos, float), np.asarray(scores_neg, float)
    allv = np.concatenate([p, n])
    ranks = allv.argsort().argsort().astype(float) + 1
    # average ranks for ties
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    rp = ranks[: p.size].sum()
    return float((rp - p.size * (p.size + 1) / 2) / (p.size * n.size))
