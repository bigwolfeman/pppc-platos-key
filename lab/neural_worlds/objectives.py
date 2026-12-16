"""Training objectives on matched cells y[N, action(A,B), world(w,w')].

Pseudocode:

    ordinary:  mean over all cells of (f - y)^2            # = mean term + centered term, equal weights
    mean_dod:  ordinary + lam * mean over quads of (I_f - I_y)^2
               I = (g(A,w) - g(B,w)) - (g(A,w') - g(B,w'))  # difference of differences
    shuffled:  same as mean_dod but the w' half of I comes from a different quad (roll by one)
"""

from __future__ import annotations

import numpy as np

LAM = 4.0
OBJECTIVES = ("ordinary", "mean_dod", "shuffled_dod")


def interaction(g, partner=None):
    """g: (N,2,2). Difference of action differences across worlds; partner re-pairs the second world."""
    first = g[:, 0, 0] - g[:, 1, 0]
    second = g[:, 0, 1] - g[:, 1, 1]
    if partner is not None:
        second = second[partner]
    return first - second


def decomposition(g):
    """Orthogonal contrasts of each action's two worlds: per-action mean and centered (half-difference)."""
    mean = g.mean(axis=2)
    centered = g - mean[:, :, None]
    return mean, centered


def partner_roll(n):
    return (np.arange(n) + 1) % n


def loss(f, y, objective, xp, lam=None):
    """Works with numpy or torch via xp (module providing mean)."""
    ordinary = xp.mean((f - y) ** 2)
    if objective == "ordinary":
        return ordinary
    partner = partner_roll(f.shape[0]) if objective == "shuffled_dod" else None
    di = interaction(f, partner) - interaction(y, partner)
    return ordinary + (LAM if lam is None else lam) * xp.mean(di**2)
