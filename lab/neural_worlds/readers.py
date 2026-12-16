"""Learned readers and fixed comparators. A reader maps ONE (batch, world) cell to a predicted profit.

No reader sees the other batch, the paired world, or an outcome at inference; decisions compare two
independent per-cell predictions. Learned features are raw posted descriptors only (features.py).

Pseudocode, neural interaction reader (DeepSets conditioned on the world):

    h_j  = MLP_job([job_j ; world])                 # every job interacts with the world constraint
    pool = mean_j h_j
    f    = MLP_head([pool ; world])                 # predicted profit (standardized)
    train full batch with AdamW + cosine decay on the chosen objective (objectives.py)

Pseudocode, linear controls: ridge on pooled raw descriptors (``main``), plus job-by-world products
(``bilinear``), plus all monomials up to degree three of per-job descriptors and world (``cubic``).
Objectives are exact in closed form by stacking cell rows and weighted difference-of-difference rows.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from torch import nn

from lab.neural_worlds import features, objectives, world as W

torch.set_num_threads(1)
HIDDEN = 32


class Net(nn.Module):
    """arch: interaction (world enters every job encoder), late_fusion (world meets the pooled batch only in
    the head), additive (batch effect + world effect, no interaction possible: negative architecture control)."""

    def __init__(self, arch="interaction"):
        super().__init__()
        self.arch = arch
        wd = features.WORLD_DIM if arch == "interaction" else 0
        self.job = nn.Sequential(nn.Linear(features.JOB_DIM + wd, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN), nn.GELU())
        if arch == "additive":
            self.head = nn.Sequential(nn.Linear(HIDDEN, 32), nn.GELU(), nn.Linear(32, 1))
            self.world = nn.Sequential(nn.Linear(features.WORLD_DIM, 32), nn.GELU(), nn.Linear(32, 1))
        else:
            self.head = nn.Sequential(nn.Linear(HIDDEN + features.WORLD_DIM, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, J, Wv):
        n, k, _ = J.shape
        x = torch.cat([J, Wv[:, None, :].expand(n, k, Wv.shape[1])], dim=2) if self.arch == "interaction" else J
        h = self.job(x).mean(dim=1)
        if self.arch == "additive":
            return (self.head(h) + self.world(Wv)).squeeze(1)
        return self.head(torch.cat([h, Wv], dim=1)).squeeze(1)


def _grid(J, Wv):
    """(N,2,5,8),(N,2,7) -> flat cells in [quad][action][world] order (torch or numpy)."""
    N = J.shape[0]
    shape_j, shape_w = (N, 2, 2, *J.shape[2:]), (N, 2, 2, Wv.shape[2])
    if isinstance(J, torch.Tensor):
        Jf, Wf = J[:, :, None].expand(*shape_j), Wv[:, None].expand(*shape_w)
    else:
        Jf, Wf = np.broadcast_to(J[:, :, None], shape_j), np.broadcast_to(Wv[:, None], shape_w)
    return Jf.reshape(N * 4, *J.shape[2:]), Wf.reshape(N * 4, Wv.shape[2])


class NeuralReader:
    def __init__(self, seed, blind=False, arch="interaction"):
        torch.manual_seed(seed)
        self.net = Net(arch)
        self.arch = arch
        self.seed, self.blind = seed, blind
        self.ymean, self.ystd = 0.0, 1.0
        self.history = []

    def _w(self, Wv):
        return torch.zeros_like(Wv) if self.blind else Wv

    def predict(self, J, Wv):
        with torch.no_grad():
            out = self.net(torch.as_tensor(J, dtype=torch.float32), self._w(torch.as_tensor(Wv, dtype=torch.float32)))
        return out.numpy().astype(np.float64) * self.ystd + self.ymean

    def state(self):
        return {"net": self.net.state_dict(), "ymean": self.ymean, "ystd": self.ystd, "seed": self.seed, "blind": self.blind, "arch": self.arch}

    def load_state(self, s):
        self.net.load_state_dict(s["net"])
        self.ymean, self.ystd = s["ymean"], s["ystd"]


def lr_at(step, steps, lr):
    return lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * step / steps)))


def fit_neural(J, Wv, Y, objective, seed, steps, lr, blind=False, ckpt=None, resume=False, stop_at=None, wd=1e-4, arch="interaction", lam=None):
    """Full-batch training. J:(N,2,5,8) Wv:(N,2,7) Y:(N,2,2). ckpt enables save/resume; stop_at halts early."""
    reader = NeuralReader(seed, blind, arch)
    reader.ymean, reader.ystd = float(Y.mean()), float(Y.std() + 1e-9)
    Jf, Wf = _grid(torch.as_tensor(J, dtype=torch.float32), torch.as_tensor(Wv, dtype=torch.float32))
    Wf = reader._w(Wf)
    y = torch.as_tensor((Y - reader.ymean) / reader.ystd, dtype=torch.float32)
    opt = torch.optim.AdamW(reader.net.parameters(), lr=lr, weight_decay=wd)
    start = 0
    if resume and ckpt and os.path.exists(ckpt):
        s = torch.load(ckpt, weights_only=False)
        reader.net.load_state_dict(s["net"])
        opt.load_state_dict(s["opt"])
        reader.history = s["history"]
        start = s["step"]
    end = steps if stop_at is None else stop_at
    for step in range(start, end):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr)
        f = reader.net(Jf, Wf).reshape(-1, 2, 2)
        l = objectives.loss(f, y, objective, torch, lam)
        opt.zero_grad()
        l.backward()
        opt.step()
        if step % 10 == 0 or step == steps - 1:
            reader.history.append((step, float(l.detach())))
    if ckpt and stop_at is not None:
        torch.save({"net": reader.net.state_dict(), "opt": opt.state_dict(), "history": reader.history, "step": end}, ckpt)
    return reader


def save_reader(reader, path):
    torch.save(reader.state(), path)


def load_reader(path):
    s = torch.load(path, weights_only=False)
    r = NeuralReader(s["seed"], s["blind"], s.get("arch", "interaction"))
    r.load_state(s)
    return r


# ------------------------------------------------------------------ linear controls


class LinearReader:
    def __init__(self, kind, beta, xmean, xstd, intercept):
        self.kind, self.beta, self.xmean, self.xstd, self.intercept = kind, beta, xmean, xstd, intercept

    def predict(self, J, Wv):
        X = (features.pooled(J, Wv, self.kind) - self.xmean) / self.xstd
        return X @ self.beta + self.intercept


def fit_linear(kind, J, Wv, Y, objective, alpha):
    """Exact minimizer of ordinary MSE (+ LAM * DoD) + alpha * |beta|^2 on standardized features, mean-form."""
    N = J.shape[0]
    Jf, Wf = _grid(J, Wv)
    X = features.pooled(Jf, Wf, kind)
    xmean, xstd = X.mean(axis=0), X.std(axis=0) + 1e-9
    Xs = ((X - xmean) / xstd).reshape(N, 2, 2, -1)
    ym = Y.mean()
    rows = [Xs.reshape(N * 4, -1)]
    tgt = [(Y - ym).reshape(-1)]
    wts = [np.ones(N * 4) / (N * 4)]
    if objective != "ordinary":
        partner = objectives.partner_roll(N) if objective == "shuffled_dod" else None
        first = Xs[:, 0, 0] - Xs[:, 1, 0]
        second = Xs[:, 0, 1] - Xs[:, 1, 1]
        if partner is not None:
            second = second[partner]
        rows.append(first - second)
        tgt.append(objectives.interaction(Y, partner))
        wts.append(np.full(N, objectives.LAM / N))
    A = np.concatenate(rows)
    b = np.concatenate(tgt)
    w = np.concatenate(wts)
    G = (A * w[:, None]).T @ A + alpha * np.eye(A.shape[1])
    beta = np.linalg.solve(G, (A * w[:, None]).T @ b)
    return LinearReader(kind, beta, xmean, xstd, ym)


# ------------------------------------------------------------------ fixed comparators


def raw_cells(batch, world):
    return features.job_matrix(batch)[None], features.world_vector(world)[None]


class Comparator:
    """predict(batch, world) -> scalar. Fixed or fitted by simulation; not a learned-feature model."""

    name = "?"

    def predict(self, batch, world):
        raise NotImplementedError


class Oracle(Comparator):
    name = "oracle"

    def predict(self, batch, world):
        return W.profit(batch, world, W.TRUE)


class PublicSimulator(Comparator):
    """Strongest public-information scripted control: the exact executor run on the posted descriptors."""

    name = "public_simulator"

    def predict(self, batch, world):
        return W.profit(batch, world, W.PUBLIC)


class PostedFormula(Comparator):
    """Naive scripted estimate: posted value minus posted price x demand x duration. No scheduling."""

    name = "posted_formula"

    def predict(self, batch, world):
        v = sum(batch.v)
        c = sum(world.p[r] * batch.q[j][r] * batch.d[j] for j in range(W.N_JOBS) for r in range(W.R))
        return v - c


class MaxValue(Comparator):
    name = "max_value_routine"

    def predict(self, batch, world):
        return float(sum(batch.v))


class MinResourceTime(Comparator):
    name = "min_resource_routine"

    def predict(self, batch, world):
        return -float(sum(batch.q[j][r] * batch.d[j] for j in range(W.N_JOBS) for r in range(W.R)))


class StructuralFit(Comparator):
    """Informed white-box control: the exact executor with fitted hidden parameters (surcharge h, overrun kappa).

    It assumes the true mechanism class (including the overrun threshold), so it is an upper-reference for acquiring the hidden information."""

    name = "structural_fit"
    H_GRID = tuple(np.linspace(-0.6, 1.0, 9))
    K_GRID = (1.0, 1.25, 1.5, 1.75, 2.0)

    def __init__(self, cells, rounds=3):
        """cells: list of (batch, world, y)."""
        self.hidden = W.Hidden((0.0, 0.0, 0.0), 1.0, W.TRUE.kmin)
        best = self._mse(self.hidden, cells)
        for _ in range(rounds):
            for k in range(W.R):
                for g in self.H_GRID:
                    h = list(self.hidden.h)
                    h[k] = float(g)
                    cand = W.Hidden(tuple(h), self.hidden.kappa, W.TRUE.kmin)
                    m = self._mse(cand, cells)
                    if m < best - 1e-12:
                        best, self.hidden = m, cand
            for kap in self.K_GRID:
                cand = W.Hidden(self.hidden.h, kap, W.TRUE.kmin)
                m = self._mse(cand, cells)
                if m < best - 1e-12:
                    best, self.hidden = m, cand
        self.fit_mse = best

    @staticmethod
    def _mse(hidden, cells):
        return float(np.mean([(W.profit(b, w, hidden) - y) ** 2 for b, w, y in cells]))

    def predict(self, batch, world):
        return W.profit(batch, world, self.hidden)
