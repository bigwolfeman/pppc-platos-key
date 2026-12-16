"""Readers that rank two first actions from public numbers only, plus scripted controls.

Experiment: [World-paired decision learning](../experiments/planned/2026-12-16-world-paired-learning.md).
Protocol: [PROTOCOL.md](PROTOCOL.md).

Pseudocode:
    a(crop)   = 7 action numbers [log(s/50), log(d/5), log(g/100), log(n/50), log(g/s), log(n/d), log(n/(d s))]
    z(world)  = log(cash / (plots * 50))                      # cash per plot, the only thing that differs
    psi(z)    = [z]                                           # two cash levels identify only a linear term
    y         = log(final cash)                               # official executor result
    observation = (group = one action in one practice slot, fold = practice slot, a, z, y)
    ordinary fit (O):  ridge on [a (x) [1, psi], psi] over all observations, intercept free
    centered fit (C):  # uses only outcome changes of the same action across its two worlds
        theta = ridge on rows centered within group of [a (x) psi, psi]      # no intercept
        m     = ridge on group means:  mean(y) - theta . mean(features)  ~  [1, a]
        score(crop, world) = m . [1, a] + theta . [a (x) psi(z), psi(z)]
    action-only fit (U): ridge y ~ [1, a]                      # cannot reverse by construction
    ridge strength chosen from LAMBDAS by leave-one-slot-out loss on practice forks only
    decide(world, A, B) = argmax over {A, B} of score; ties go to the first listed option
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from lab.farm_challenge import expert

LAMBDAS = (0.01, 0.1, 1.0, 10.0)
KINDS = ("centered", "ordinary", "action_only")


def action_numbers(seed: int, days: int, gross: int) -> np.ndarray:
    net = gross - seed
    if seed < 1 or days < 1 or net < 1:
        raise ValueError(f"not an eligible crop: {seed} {days} {gross}")
    return np.array(
        [
            math.log(seed / 50),
            math.log(days / 5),
            math.log(gross / 100),
            math.log(net / 50),
            math.log(gross / seed),
            math.log(net / days),
            math.log(net / (days * seed)),
        ]
    )


def context(cash: int, plots: int) -> float:
    return math.log(cash / (plots * 50))


def psi(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return z[..., None]


def _features(a: np.ndarray, z: np.ndarray, full: bool) -> np.ndarray:
    """Rows ``a (x) psi`` and ``psi``; ``full`` adds ``a (x) 1`` (the mean term)."""
    p = psi(z)
    blocks = [(a[:, :, None] * p[:, None, :]).reshape(len(a), -1), p]
    if full:
        blocks.insert(0, a)
    return np.concatenate(blocks, axis=1)


def _ridge(x: np.ndarray, y: np.ndarray, lam: float, intercept: bool) -> tuple[np.ndarray, float]:
    """Ridge on columns scaled to unit root-mean-square; returns weights in original units."""
    scale = np.sqrt((x * x).mean(axis=0))
    scale[scale < 1e-12] = np.inf  # columns with no variation get weight 0
    xs = x / scale
    if intercept:
        mx, my = xs.mean(axis=0), float(y.mean())
        xs, ys = xs - mx, y - my
    else:
        mx, my, ys = np.zeros(xs.shape[1]), 0.0, y
    n, k = xs.shape
    w = np.linalg.solve(xs.T @ xs + lam * n * np.eye(k), xs.T @ ys)
    b = my - float(mx @ w) if intercept else 0.0
    return w / scale, b


class Reader:
    """A fitted ranker. ``score(a, z)`` takes one row per option (a: (n, 7), z: (n,))."""

    def __init__(self, kind: str, lam: float, mean_w: np.ndarray, mean_b: float, ctx_w: np.ndarray, ordinary: bool):
        self.kind, self.lam, self.ordinary = kind, lam, ordinary
        self.mean_w, self.mean_b, self.ctx_w = mean_w, mean_b, ctx_w

    def score(self, a: np.ndarray, z: np.ndarray) -> np.ndarray:
        a, z = np.atleast_2d(a), np.atleast_1d(np.asarray(z, dtype=np.float64))
        if self.kind == "action_only":
            return a @ self.mean_w + self.mean_b
        if self.ordinary:
            return _features(a, z, True) @ self.ctx_w + self.mean_b
        return a @ self.mean_w + self.mean_b + _features(a, z, False) @ self.ctx_w

    def swap_context(self, a: np.ndarray, z_partner: float) -> np.ndarray:
        return self.score(a, np.full(len(a), z_partner))


def fit_with(kind: str, lam: float, a: np.ndarray, z: np.ndarray, y: np.ndarray, group: np.ndarray) -> Reader:
    """Fit one reader. ``group`` ids rows of the same action in different worlds (used by the centered fit only)."""
    if kind == "action_only":
        w, b = _ridge(a, y, lam, True)
        return Reader(kind, lam, w, b, np.zeros(0), False)
    if kind == "ordinary":
        w, b = _ridge(_features(a, z, True), y, lam, True)
        return Reader(kind, lam, np.zeros(0), b, w, True)
    if kind != "centered":
        raise ValueError(f"unknown reader kind {kind!r}")
    f = _features(a, z, False)
    ids, inverse = np.unique(group, return_inverse=True)
    counts = np.bincount(inverse).astype(np.float64)
    if np.any(counts < 2):
        raise ValueError("centered fit needs every action observed in at least two worlds")

    def mean_of(v: np.ndarray) -> np.ndarray:
        s = np.zeros((len(ids),) + v.shape[1:])
        np.add.at(s, inverse, v)
        return s / counts.reshape((-1,) + (1,) * (v.ndim - 1))

    fm, ym = mean_of(f), mean_of(y)
    theta, _ = _ridge(f - fm[inverse], y - ym[inverse], lam, False)
    first = np.array([np.flatnonzero(inverse == g)[0] for g in range(len(ids))])
    w, b = _ridge(a[first], ym - fm @ theta, lam, True)
    return Reader(kind, lam, w, b, theta, False)


def fit(
    kind: str,
    a: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    group: np.ndarray,
    fold: np.ndarray,
    pairs: Sequence[tuple[int, int, int]],
    lambdas: Sequence[float] = LAMBDAS,
) -> Reader:
    """Choose lambda by leave-one-slot-out squared error of within-world option differences, then refit on all rows.

    ``pairs`` lists ``(row_of_first_option, row_of_second_option, fold)`` for the two options of one world.
    Only practice rows enter. Ties between lambdas go to the smaller value.
    """
    best, best_loss = None, math.inf
    folds = np.unique(fold)
    for lam in lambdas:
        loss = 0.0
        for k in folds:
            keep = fold != k
            r = fit_with(kind, lam, a[keep], z[keep], y[keep], group[keep])
            for i, j, f in pairs:
                if f != k:
                    continue
                s = r.score(a[[i, j]], z[[i, j]])
                loss += float(((s[0] - s[1]) - (y[i] - y[j])) ** 2)
        if loss < best_loss - 1e-12:
            best, best_loss = lam, loss
    return fit_with(kind, best, a, z, y, group)


# ------------------------------------------------------------------------------------------ scripted controls
SCRIPT_NAMES = tuple(f"expert{h}" for h in expert.HEADS) + tuple(f"prior{h}" for h in expert.HEADS)


def script_scores(trace: dict[str, Any], options: Sequence[str]) -> dict[str, np.ndarray]:
    """Score ``options`` (crop ids at decision 0) with each expert head and each bare prior.

    ``trace`` is a decision-0 trace for head h: we need the features once and the prior per head, so the caller passes
    ``{'crops', 'features', 'priors': {head: prior array}}``.
    """
    idx = [trace["crops"].index(o) for o in options]
    out = {}
    for h in expert.HEADS:
        prior = trace["priors"][h][idx]
        out[f"prior{h}"] = prior
        out[f"expert{h}"] = prior + expert.adjust(h, trace["features"])[idx]
    return out


def choose(scores: np.ndarray) -> int:
    """Index of the best option; the first listed wins ties."""
    return int(np.argmax(scores))
