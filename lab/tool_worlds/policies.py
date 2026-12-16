"""Choosers fitted on calibration outcomes only, each deployed with file features and one world price.

Pseudocode (c_ia(r) = (bytes_ia + r * memKiB_ia) / (n_i + 1); store costs exactly 1 at every price):
    fixed(a)            always action a
    price_only          argmin_a mean_i c_ia(r)             one winner per world, any file
    freq_table          per size bin, the action that most often wins across calibration files and
                        training prices; ignores the test price
    size_table          per size bin, argmin_a [mean_i bytes_ia/s_i + r * mean_i mem_ia/s_i]
    decomposed(cols)    ridge predicts bytes_ia/s_i from features[cols]; memory is the per-bin mean of
                        calibration memory; argmin_a [bytes_hat + r * mem_hat / s_i]
    decomposed_perm     decomposed with content columns shuffled across calibration files
    gap_world_scaled    follow-up only: gap_world with every target clipped to [-1, 1] (store costs exactly 1)
    gap_world           ridge on kron(features, [1, t, t^2]) with t = log10(r + 0.01) / 2 predicts
                        c_ia(r) - c_i,anchor(r) for every non-anchor action, fitted at TRAIN_PRICES;
                        choose the anchor unless a predicted gap is negative
    oracle              argmin_a c_ia(r) on the file itself (grading only, never a deployable chooser)
Ties go to the lowest action index. Ridge penalty is picked from LAMBDAS by 5-fold calibration CV
where folds are whole groups. Test outcomes never reach a fit. Protocol: lab/tool_worlds/PROTOCOL.md.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from lab.tool_worlds.actions import ACTIONS
from lab.tool_worlds.features import BINS, N_CONTENT, N_SIZE, size_bin

TRAIN_PRICES = (0.0, 0.03, 0.3, 3.0, 30.0)
TEST_PRICES = (0.01, 0.1, 1.0, 10.0, 100.0)
FOLLOWUP_PRICES = (0.005, 0.05, 0.5, 5.0, 50.0, 500.0)
PRICES = {"smoke": TEST_PRICES, "trial": TEST_PRICES, "followup": FOLLOWUP_PRICES}
REGRESSION_PRICE = 0.0
ANCHOR = 1
LAMBDAS = (0.1, 1.0, 10.0, 100.0)
K = len(ACTIONS)


@dataclass
class Data:
    n: np.ndarray  # (N,) bytes
    B: np.ndarray  # (N, K) shipped bytes including the method tag
    M: np.ndarray  # (N, K) decoder memory KiB
    X: np.ndarray  # (N, d) features
    groups: list

    def __len__(self):
        return len(self.n)

    def subset(self, idx):
        idx = np.asarray(idx)
        return Data(self.n[idx], self.B[idx], self.M[idx], self.X[idx], [self.groups[i] for i in idx])

    @property
    def s(self):
        return self.n + 1.0


def cost(D: Data, r: float) -> np.ndarray:
    return (D.B + r * D.M) / D.s[:, None]


def first_min(c: np.ndarray) -> np.ndarray:
    return np.argmin(c, axis=-1)


def _fold(group: str) -> int:
    return int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 5


class Ridge:
    def fit(self, X, Y, lam):
        self.mu = X.mean(0)
        sd = X.std(0)
        self.sd = np.where(sd > 1e-9, sd, 1.0)
        Z = (X - self.mu) / self.sd
        self.ym = Y.mean(0)
        A = Z.T @ Z + lam * np.eye(Z.shape[1])
        self.W = np.linalg.solve(A, Z.T @ (Y - self.ym))
        return self

    def predict(self, X):
        return ((X - self.mu) / self.sd) @ self.W + self.ym


def fit_ridge(X, Y, groups):
    """Choose the penalty by whole-group CV on calibration, then refit on everything."""
    folds = np.array([_fold(g) for g in groups])
    best, best_err = LAMBDAS[0], np.inf
    for lam in LAMBDAS:
        err, used = 0.0, 0
        for f in range(5):
            tr, va = folds != f, folds == f
            if tr.sum() < 5 or va.sum() == 0:
                continue
            err += float(((Ridge().fit(X[tr], Y[tr], lam).predict(X[va]) - Y[va]) ** 2).sum())
            used += int(va.sum())
        err = err / used if used else np.inf
        if err < best_err:
            best, best_err = lam, err
    return Ridge().fit(X, Y, best), best


def _nearest(table: dict, b: int):
    keys = sorted(table)
    return table[min(keys, key=lambda k: (abs(k - b), k))]


class Fixed:
    def __init__(self, a):
        self.a = a

    def pick(self, X, n, r):
        return np.full(len(n), self.a)


class PriceOnly:
    def __init__(self, D: Data):
        self.D = D

    def pick(self, X, n, r):
        return np.full(len(n), int(first_min(cost(self.D, r).mean(0))))


class FreqTable:
    def __init__(self, D: Data):
        wins = {}
        bins = [size_bin(int(v)) for v in D.n]
        for r in TRAIN_PRICES:
            w = first_min(cost(D, r))
            for b, a in zip(bins, w):
                wins.setdefault(b, np.zeros(K))[a] += 1
        self.t = {b: int(np.argmax(v)) for b, v in wins.items()}

    def pick(self, X, n, r):
        return np.array([_nearest(self.t, size_bin(int(v))) for v in n])


class SizeTable:
    def __init__(self, D: Data):
        self.t = {}
        bins = np.array([size_bin(int(v)) for v in D.n])
        for b in set(bins.tolist()):
            m = bins == b
            self.t[b] = ((D.B[m] / D.s[m, None]).mean(0), (D.M[m] / D.s[m, None]).mean(0))

    def pick(self, X, n, r):
        out = []
        for v in n:
            ratio, mem = _nearest(self.t, size_bin(int(v)))
            out.append(int(first_min(ratio + r * mem)))
        return np.array(out)


class Decomposed:
    def __init__(self, D: Data, cols, permute_from=None, seed=0):
        X = D.X[:, cols].copy()
        if permute_from is not None:
            perm = np.random.default_rng(seed).permutation(len(X))
            X[:, permute_from] = X[perm][:, permute_from]
        self.cols = cols
        self.model, self.lam = fit_ridge(X, D.B / D.s[:, None], D.groups)
        self.mem = {}
        bins = np.array([size_bin(int(v)) for v in D.n])
        for b in set(bins.tolist()):
            self.mem[b] = D.M[bins == b].mean(0)

    def pick(self, X, n, r):
        ratio = np.clip(self.model.predict(X[:, self.cols]), 0.01, None)
        ratio[:, 0] = 1.0
        out = []
        for i, v in enumerate(n):
            mem = _nearest(self.mem, size_bin(int(v)))
            out.append(int(first_min(ratio[i] + r * mem / (v + 1.0))))
        return np.array(out)


def psi(r: float) -> np.ndarray:
    t = np.log10(r + 0.01) / 2
    return np.array([1.0, t, t * t])


class GapWorld:
    def __init__(self, D: Data, clip: float | None = None):
        rows, targets, groups = [], [], []
        for r in TRAIN_PRICES:
            c = cost(D, r)
            gap = c - c[:, [ANCHOR]]
            if clip is not None:
                gap = np.clip(gap, -clip, clip)
            for i in range(len(D)):
                rows.append(np.kron(D.X[i], psi(r)))
                targets.append(gap[i])
                groups.append(D.groups[i])
        self.model, self.lam = fit_ridge(np.array(rows), np.array(targets), groups)

    def pick(self, X, n, r):
        Z = np.array([np.kron(x, psi(r)) for x in X])
        g = self.model.predict(Z)
        g[:, ANCHOR] = 0.0
        return first_min(g)


def build(D: Data, seed: int = 0, extra: bool = False) -> dict:
    """Every deployable chooser, fitted on the calibration set D."""
    size_cols = list(range(N_SIZE))
    all_cols = list(range(N_SIZE + N_CONTENT))
    content_slice = list(range(N_SIZE, N_SIZE + N_CONTENT))
    out = {f"fixed_{a}": Fixed(i) for i, a in enumerate(ACTIONS)}
    out["price_only"] = PriceOnly(D)
    out["freq_table"] = FreqTable(D)
    out["size_table"] = SizeTable(D)
    out["decomposed"] = Decomposed(D, all_cols)
    out["decomposed_size"] = Decomposed(D, size_cols)
    out["decomposed_perm"] = Decomposed(D, all_cols, content_slice, seed)
    out["gap_world"] = GapWorld(D)
    if extra:
        out["gap_world_scaled"] = GapWorld(D, clip=1.0)
    return out


__all__ = ["Data", "cost", "build", "TRAIN_PRICES", "TEST_PRICES", "BINS", "first_min"]
