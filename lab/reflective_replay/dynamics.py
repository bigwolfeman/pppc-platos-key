"""Frozen dynamics, fitting and world generation for the reflective-replay study.

See PROTOCOL.md. Everything is NumPy float64. No selection policy lives here.
"""

from __future__ import annotations

import numpy as np

TOL = 0.12
COMMANDS = np.linspace(-1.0, 1.0, 9)
NOMINAL = np.array(
    [[0.0, 0.8, 0.22, 0.12], [0.0, 0.85, 0.18, -0.12], [0.0, 0.48, 0.82, 0.18]],
    dtype=np.float64,
)
COEF_NOISE = 0.03  # per-coefficient world noise SD
OFFSET = 0.35  # signed prior offset magnitude
PROCESS_NOISE = 0.04  # waking-only SD per module output
# (row, column) of the coefficient offset for module 0 (incoming v), 1 (command u), 2 (contact y)
OFFSET_COEF = ((0, 1), (1, 1), (2, 2))
N_WAKE, N_BASE, N_FRESH = 64, 256, 128
U_COL = 2  # command column in [v, w, u, p, goal]


def phi(a, b) -> np.ndarray:
    """Features [1, a, b, a*b], shape [n, 4]."""
    a = np.atleast_1d(np.asarray(a, dtype=np.float64))
    b = np.atleast_1d(np.asarray(b, dtype=np.float64))
    return np.stack([np.ones_like(a), a, b, a * b], axis=-1)


def predict(theta, states) -> np.ndarray:
    """Recursive forecast [n, 3] of x, y, z from states [n, 5] = v, w, u, p, goal."""
    theta = np.asarray(theta, dtype=np.float64)
    s = np.atleast_2d(np.asarray(states, dtype=np.float64))
    x = phi(s[:, 0], s[:, 1]) @ theta[0]
    y = phi(s[:, 2], s[:, 3]) @ theta[1]
    z = phi(x, y) @ theta[2]
    return np.stack([x, y, z], axis=1)


def fit(prior, records, penalty) -> np.ndarray:
    """Ridge around ``prior`` per module, using measured x, y as contact inputs.

    records [n, 8] = v, w, u, p, goal, x, y, z. Penalty applies to every coefficient.
    """
    prior = np.asarray(prior, dtype=np.float64)
    r = np.atleast_2d(np.asarray(records, dtype=np.float64))
    designs = (phi(r[:, 0], r[:, 1]), phi(r[:, 2], r[:, 3]), phi(r[:, 5], r[:, 6]))
    targets = (r[:, 5], r[:, 6], r[:, 7])
    out = np.empty((3, 4), dtype=np.float64)
    for m in range(3):
        a = designs[m]
        resid = targets[m] - a @ prior[m]
        out[m] = prior[m] + np.linalg.solve(a.T @ a + penalty * np.eye(4), a.T @ resid)
    return out


def _draw_column(rng, col: int, n: int) -> np.ndarray:
    if col == U_COL:
        return rng.choice(COMMANDS, size=n)
    return rng.uniform(-1.0, 1.0, size=n)


def _states(rng, n: int) -> np.ndarray:
    return np.stack([_draw_column(rng, c, n) for c in range(5)], axis=1)


def _companions(rng, base: np.ndarray) -> np.ndarray:
    """One companion per row changing exactly one input; no-ops are redrawn."""
    comp = base.copy()
    for i in range(len(base)):
        col = int(rng.integers(5))
        while True:
            new = _draw_column(rng, col, 1)[0]
            if new != base[i, col]:
                break
        comp[i, col] = new
    return comp


def make_world(rng: np.random.Generator):
    """Return (truth [3,4], priors [2,3,4], injected [2], wake [64,8], proposals [512,5]).

    Proposals: first 256 base rows, last 256 their one-change companions.
    """
    truth = NOMINAL + rng.normal(0.0, COEF_NOISE, size=(3, 4))
    injected = rng.permutation(3)[:2].astype(np.int64)
    priors = np.repeat(NOMINAL[None], 2, axis=0)
    for k, mod in enumerate(injected):
        priors[k][OFFSET_COEF[mod]] += OFFSET * rng.choice([-1.0, 1.0])
    s = _states(rng, N_WAKE)
    x = phi(s[:, 0], s[:, 1]) @ truth[0] + rng.normal(0.0, PROCESS_NOISE, N_WAKE)
    y = phi(s[:, 2], s[:, 3]) @ truth[1] + rng.normal(0.0, PROCESS_NOISE, N_WAKE)
    z = phi(x, y) @ truth[2] + rng.normal(0.0, PROCESS_NOISE, N_WAKE)
    wake = np.column_stack([s, x, y, z])
    base = _states(rng, N_BASE)
    proposals = np.vstack([base, _companions(rng, base)])
    return truth, priors, injected, wake, proposals


def fresh_test(rng: np.random.Generator) -> np.ndarray:
    """[128, 9, 5] scenes: every command per scene, other inputs fixed within a scene."""
    s = np.stack([_draw_column(rng, c, N_FRESH) for c in range(5)], axis=1)
    scenes = np.repeat(s[:, None, :], len(COMMANDS), axis=1)
    scenes[:, :, U_COL] = COMMANDS
    return scenes
