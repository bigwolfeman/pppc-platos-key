"""One-bit estimators. Counterfactuals and eligibility metadata are not arguments. See NOTES.md."""

import numpy as np


def targets(actions, bits):
    a = np.asarray(actions)
    b = np.asarray(bits)
    if (
        a.ndim != 1
        or a.shape != b.shape
        or a.dtype.kind not in "iu"
        or not np.all((a >= 0) & (a < 4))
        or not np.isin(b, [0, 1]).all()
    ):
        raise ValueError("invalid logged observation")
    hot = np.eye(4)[a]
    return np.where(b[:, None], hot, (1 - hot) / 3)


def ridge(gram, cross, idx, y):
    if not len(idx):
        return np.full((len(cross), y.shape[1]), 0.25)
    m = y.mean(0)
    return cross[:, idx] @ np.linalg.solve(gram[np.ix_(idx, idx)] + 0.1 * np.eye(len(idx)), y - m) + m


def partial(gram, cross, actions, bits):
    t = targets(actions, bits)
    idx = np.arange(len(t))
    yes = idx[bits == 1]
    pred = {}
    pred["uniform"] = ridge(gram, cross, idx, t)
    pred["positive"] = ridge(gram, cross, yes, t[yes])
    cols = []
    for k in range(4):
        ix = idx[actions == k]
        cols.append(ridge(gram, cross, ix, bits[ix, None].astype(float)))
    pred["chosen"] = np.hstack(cols)
    return pred
