"""Feedback masks and fixed ridge fits; no calendar or intent input."""

import numpy as np


def mask(y, method, budget, block):
    n = len(y)
    rng = np.random.default_rng(20261704 + block)
    order = rng.permutation(n)
    cols = np.stack([rng.permutation(4) for _ in range(n)])
    v = np.full((n, 4), -1, dtype=np.int8)
    paid = 0
    if method == "breadth":
        seq = ((j, c) for c in range(4) for j in order)
    elif method in ("complete", "economical"):
        seq = ((j, c) for j in order for c in range(4))
    else:
        raise ValueError(method)
    for j, c in seq:
        if paid >= budget:
            break
        if method == "economical" and (c >= 3 or np.any(v[j] == 1)):
            continue
        k = cols[j, c]
        v[j, k] = y[j, k]
        paid += 1
    if paid > budget or (method != "economical" and paid != budget):
        raise ValueError("receipt count")
    return v


def targets(v, success=False):
    if v.ndim != 2 or v.shape[1] != 4 or not np.all(np.isin(v, [-1, 0, 1])):
        raise ValueError("invalid masked observation")
    yes = (v == 1).sum(1)
    allow = (v != 0).astype(float)
    allow[yes == 1] = v[yes == 1] == 1
    count = allow.sum(1)
    if (count < 1).any() or (yes > 1).any():
        raise ValueError("contradictory receipt")
    keep = yes == 1 if success else (v != -1).any(1)
    return keep, allow / count[:, None]


def train(a, masks, success):
    kernel = a @ a.T + 0.1 * np.eye(len(a))
    alphas = np.zeros((*masks.shape[:2], 4))
    bias = np.full((len(masks), 4), 0.25)
    for i, observed in enumerate(masks):
        keep, t = targets(observed, success)
        if not keep.any():
            continue
        bias[i] = t[keep].mean(0)
        alphas[i, keep] = np.linalg.solve(kernel[np.ix_(keep, keep)], t[keep] - bias[i])
    return alphas, bias


def predict(a, x, alpha, bias):
    # The dual checkpoint is for passing between training stages. Compile into per-workspace vectors on CPU before scoring.
    w = a.T @ alpha.transpose(1, 0, 2).reshape(len(a), -1)
    return (x @ w).reshape(len(x), len(alpha), 4).transpose(1, 0, 2) + bias[:, None, :]


def report(scores, truth):
    m, n = truth.shape
    draws = np.random.default_rng(0).integers(0, m // 4, (10000, m // 4))
    arms = {}
    correct = {}
    for k, a in scores.items():
        if a.shape != (m, n, 4) or not np.isfinite(a).all():
            raise ValueError("invalid policy scores")
        correct[k] = a.argmax(2) == truth
        arms[k] = int(correct[k].sum())
    out = {}
    for b in (n // 4, n // 2, n, n * 2, n * 4):
        prefix = f"{b}."
        base = correct[prefix + "breadth.semantic"]
        cmp = {}
        for key, hit in correct.items():
            if key.startswith(prefix):
                d = base.astype("d") - hit
                v = d.reshape(m // 4, -1).mean(1)
                cmp[key[len(prefix) :]] = {
                    "mean": float(v.mean()),
                    "ci": np.percentile(v[draws].mean(1), [2.5, 97.5]).tolist(),
                    "better": int(sum((d > 0).ravel())),
                    "worse": int(sum((d < 0).ravel())),
                    "up": int(sum(v > 0)),
                    "down": int(sum(v < 0)),
                }
        out[str(b)] = cmp
    return {"correct": arms, "n": m * n, "breadth_minus": out}
