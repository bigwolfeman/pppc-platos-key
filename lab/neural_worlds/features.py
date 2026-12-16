"""Raw descriptor tensors. Features are posted descriptors only: no profit, cost or score formula."""

from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np

from lab.neural_worlds.world import N_JOBS, R

JOB_DIM = 8  # duration, three demands, value, nominal deadline, predecessor count, successor count
WORLD_DIM = 7  # three posted prices, three capacities, deadline scale


def job_matrix(batch):
    succ = [0] * N_JOBS
    for ps in batch.preds:
        for p in ps:
            succ[p] += 1
    rows = []
    for j in range(N_JOBS):
        rows.append(
            [batch.d[j] / 4.0, *[x / 3.0 for x in batch.q[j]], batch.v[j] / 30.0, batch.D[j] / 15.0, len(batch.preds[j]) / 2.0, succ[j] / 3.0]
        )
    return np.asarray(rows, dtype=np.float64)


def world_vector(world):
    return np.asarray(world.vec(), dtype=np.float64)


def cell_tensors(quads, worlds):
    """Tensors for (N,2 actions,2 worlds) cells. worlds is a (N,2) nested sequence of World."""
    J = np.stack([[job_matrix(q.A), job_matrix(q.B)] for q in quads])  # N,2,5,8
    Wv = np.stack([[world_vector(w) for w in ws] for ws in worlds])  # N,2,7
    return J, Wv


_COMBOS = [c for k in (1, 2, 3) for c in combinations_with_replacement(range(JOB_DIM + WORLD_DIM), k)]


def pooled(J, Wv, kind):
    """J: (n,5,8) per-cell job rows; Wv: (n,7). Linear feature maps of raw descriptors pooled over jobs."""
    n = J.shape[0]
    S = J.sum(axis=1)
    if kind == "main":
        return np.concatenate([S, Wv], axis=1)
    if kind == "bilinear":
        cross = np.einsum("nj,nw->njw", S, Wv).reshape(n, -1)
        return np.concatenate([S, Wv, cross], axis=1)
    if kind == "cubic":
        Z = np.concatenate([J, np.broadcast_to(Wv[:, None, :], (n, J.shape[1], WORLD_DIM))], axis=2)  # n,5,15
        cols = [np.prod(Z[:, :, list(c)], axis=2).sum(axis=1) for c in _COMBOS]
        return np.stack(cols, axis=1)
    raise ValueError(kind)
