"""Trainable, portable scoring weights; no prompt or query records in a checkpoint. See PROTOCOL.md."""

from itertools import combinations

import numpy as np
import torch
from torch import nn

from lab.voice_transfer.prepare import require

from .actor import questions

LINEAR = ("early", "context", "late", "crop", "raw")
NONLINEAR = ("context", "raw", "engineered")


def design(forks, bank):
    rows = questions(forks)
    order = {r["id"]: i for i, r in enumerate(rows)}
    require(
        bank.ndim == 4 and tuple(bank.shape[:3]) == (len(rows), 3, 2) and bank.dtype == torch.bfloat16, "bank shape"
    )
    opts = [o for f in forks for o in f["options"]]
    ix = [order[o["id"]] for o in opts]
    x = bank.float().numpy()
    require(np.isfinite(x).all(), "bank values")
    first = {}
    ci = [first.setdefault(tuple(o["raw"][:3]), j) for o, j in zip(opts, ix, strict=True)]
    out = {k: x[ix, i, 1] for i, k in enumerate(LINEAR[:3])}
    out.update(
        crop=x[ci, 1, 0],
        raw=np.array([o["raw"] for o in opts], dtype="f"),
        engineered=np.array([o["features"] for o in opts], dtype="f"),
        rate=np.array([o["prior"] for o in opts]),
    )
    return out


def preferences(forks, grades):
    require(len(forks) == len(grades) and {f["id"] for f in forks} == set(grades), "feedback")
    ix = []
    start = 0
    for f in forks:
        g = grades[f["id"]]
        require(len(f["options"]) == len(g) and all(v["status"] == "completed" for v in g), "grading")
        for i, j in combinations(range(len(g)), 2):
            diff = g[j]["profit"] - g[i]["profit"]
            if diff:
                ix.append((i + start, j + start, 1 if diff > 0 else -1))
        start += len(g)
    require(ix, "no preferences")
    return np.array(ix).T


def scale(x, pairs):
    # Statistics count endpoints exactly as often as they occur in a strict comparison.
    ids = pairs[:2].ravel()
    counts = np.bincount(ids, minlength=len(x)) / len(ids)
    mu = counts @ x
    sd = np.sqrt(counts @ ((x - mu) ** 2)).clip(min=1e-6)
    return mu, sd


def linear(x, pairs, raw=False):
    x = x.astype("d")
    i, j, y = pairs
    if raw:
        scale_original = scale(x, pairs)[1]
        x = x / scale_original
    # Solve ridge exactly on the rows of B X, where B is the pair incidence matrix.
    # If the pair design is tall, factor X X^T to keep the solve bounded by min(n_actions,d).
    if x.shape[1] > len(x):
        q, r = np.linalg.qr(x.T, mode="reduced")
        basis = r.T
    else:
        q = None
        basis = x
    v = basis[j] - basis[i]
    s = np.sqrt(np.sum(v * v) / len(v))
    require(s > 0, "no differences")
    w = np.linalg.solve(v.T @ v + np.eye(v.shape[1]) * s**2, v.T @ y)
    if q is not None:
        w = q @ w
    if raw:
        w = w / scale_original
    return w


def neural(x, pairs, steps=160):
    torch.manual_seed(0)
    mu, sd = scale(x, pairs)
    data = torch.tensor(np.clip((x - mu) / sd, -5, 5), dtype=torch.float32)
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, 1), nn.Tanh())
    nn.init.zeros_(net[2].weight)
    nn.init.zeros_(net[2].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.01)
    require(opt.param_groups[0]["lr"] == 0.01, "lr")
    i, j, target = torch.from_numpy(pairs)
    y = (target.float() + 1) / 2
    curve = []
    for k in range(steps + 1):
        score = 1.5 * net(data).flatten()
        loss = nn.functional.binary_cross_entropy_with_logits(score[j] - score[i], y)
        curve.append(loss.item())
        if k < steps:
            opt.zero_grad()
            loss.backward()
            opt.step()
    require(np.isfinite(curve).all() and curve[-1] < curve[0], "fit failed")
    w = [mu, sd, *[v.detach().numpy().copy() for v in net.parameters()]]
    np.testing.assert_allclose(apply(w, x), score.detach().numpy(), atol=2e-4, rtol=2e-4)
    return w, curve


def apply(params, x):
    mu, sd, a, b, c, d = params
    z = np.clip((x - mu) / sd, -5, 5).astype("f")
    return 1.5 * np.tanh(np.tanh(z @ a.T + b) @ c.T + d).ravel()


def fit(features, pairs, path, steps=160):
    weights = {}
    log = {}
    i, j, y = pairs
    for k in LINEAR:
        w = linear(features[k], pairs, k == "raw")
        weights[k] = w
        pred = features[k] @ w
        err = float(np.mean((pred[j] - pred[i] - y) ** 2))
        require(err <= 1.000001, "ridge loss")
        log[k] = err
    for k in NONLINEAR:
        w, curve = neural(features[k], pairs, steps)
        log["mlp_" + k] = curve
        weights.update({f"{k}_{u}": v for u, v in enumerate(w)})
    np.savez(path, **weights)
    restored = load(path)
    require(all(np.array_equal(restored[k], v) for k, v in weights.items()), "resume")
    return log


def load(path):
    with np.load(path, allow_pickle=False) as f:
        weights = dict(f)
    require(
        set(weights) == set(LINEAR) | {f"{k}_{u}" for k in NONLINEAR for u in range(6)}
        and all(np.isfinite(x).all() for x in weights.values()),
        "unexpected payload",
    )
    return weights


def score(features, weights):
    out = {k: features[k] @ weights[k] for k in LINEAR}
    out.update(inverted=-out["context"], rate=features["rate"])
    for k in NONLINEAR:
        out["mlp_" + k] = apply([weights[f"{k}_{u}"] for u in range(6)], features[k])
    require(all(np.isfinite(v).all() for v in out.values()), "read")
    return out
