"""Tiny rank-R tanh recurrent scorer, memoryless control and paired statistics.

Experiment: ../experiments/planned/2026-12-16-recurrent-history-sidecar.md. Idea source: arXiv 2612.21961 (trained input,
low-rank recurrent factors and readout versus a random frozen hidden layer). Finite gradient training only.

    h_t = tanh(W_in x_t + b + gain * m (n . h_{t-1}) / N),  h_0 = 0,  s = w . h_T + c
"""

from __future__ import annotations

import numpy as np
import torch

DIM = 17
ARMS = {  # name -> (trainable parameter names, recurrent)
    "trained_hidden": (("W", "b", "m", "n", "w", "c"), True),
    "random_hidden": (("w", "c"), True),
    "recurrent_readout": (("m", "n", "w", "c"), True),
    "input_readout": (("W", "b", "w", "c"), True),
    "memoryless_mlp": (("W", "b", "w", "c"), False),
}
MAIN, CONTROL = "trained_hidden", "random_hidden"


def init(seed: int, n: int = 32, rank: int = 2, dim: int = DIM) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(1000 + seed)
    r = lambda *s, sc=1.0: torch.randn(*s, generator=g, dtype=torch.float64) * sc  # noqa: E731
    return {
        "W": r(n, dim, sc=dim**-0.5),
        "b": torch.zeros(n, dtype=torch.float64),
        "m": r(n, rank),
        "n": r(n, rank),
        "w": r(n, sc=n**-0.5),
        "c": torch.zeros((), dtype=torch.float64),
    }


def hidden(p, hist, mask, cand, recurrent=True, reset=False, gain=2.0):
    """hist [B,T,D], mask [B,T] (1 = real step), cand [B,D]. Returns (h_T, recurrent drive, pre-activation)."""
    nn_ = p["W"].shape[0]
    h = torch.zeros(len(cand), nn_, dtype=torch.float64)
    if recurrent and not reset:
        for t in range(hist.shape[1]):
            pre = hist[:, t] @ p["W"].T + p["b"] + gain * (h @ p["n"]) @ p["m"].T / nn_
            h = torch.where(mask[:, t : t + 1] > 0, torch.tanh(pre), h)
    drive = gain * (h @ p["n"]) @ p["m"].T / nn_ if recurrent else torch.zeros_like(h)
    base = cand @ p["W"].T + p["b"]
    h_new = torch.tanh(base + drive)
    return h_new, drive, base + drive


def score(p, hist, mask, cand, recurrent=True, reset=False):
    h, _, _ = hidden(p, hist, mask, cand, recurrent, reset)
    return h @ p["w"] + p["c"]


def train(p0, arm, hist, mask, cand_a, cand_r, y, steps=300, lr=0.01):
    names, recurrent = ARMS[arm]
    p = {k: v.clone().requires_grad_(k in names) for k, v in p0.items()}
    opt = torch.optim.Adam([p[k] for k in names], lr=lr)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        pred = score(p, hist, mask, cand_r, recurrent) - score(p, hist, mask, cand_a, recurrent)
        loss = ((pred - y) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        pred = score(p, hist, mask, cand_r, recurrent) - score(p, hist, mask, cand_a, recurrent)
        losses.append(float(((pred - y) ** 2).mean()))
    return {k: v.detach() for k, v in p.items()}, losses


def pad(histories, dim=DIM):
    t = max([len(h) for h in histories] + [1])
    x = np.zeros((len(histories), t, dim))
    m = np.zeros((len(histories), t))
    for i, h in enumerate(histories):
        if len(h):
            x[i, : len(h)] = h
            m[i, : len(h)] = 1
    return torch.tensor(x), torch.tensor(m)


def bootstrap(a, b=None, draws=10000, seed=0):
    """Paired task bootstrap of mean(a - b) (b optional). a, b: per-task arrays."""
    d = np.asarray(a, dtype=float) - (0 if b is None else np.asarray(b, dtype=float))
    idx = np.random.default_rng(seed).integers(0, len(d), size=(draws, len(d)))
    means = d[idx].mean(1)
    return {
        "mean": float(d.mean()),
        "lo": float(np.percentile(means, 2.5)),
        "hi": float(np.percentile(means, 97.5)),
        "n": len(d),
        "excludes_zero": bool(np.percentile(means, 2.5) > 0 or np.percentile(means, 97.5) < 0),
    }
