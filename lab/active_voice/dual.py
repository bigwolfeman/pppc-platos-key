"""Exact dual form of lab.close_call.policy.Agent for wide features (d = 4096) and short runs. CPU NumPy float64.

The primal agent keeps d x d statistics A = sum d d^T. At d = 4096 that is 134 MB per voter. This agent keeps the
n previous verified differences instead (n x d rows, n = verified updates, small in a short run) and works with
n x n matrices only. No d x d matrix is ever built. Same arms, same tie rules, same random streams.

Pseudocode (the code has the same control flow):

    teach(pair[2,d], rewards[2], event, verified):
        validate everything; event must be > every earlier event (no duplicate, no going back)
        if not verified: record the event, return 0
        d_n = pair[1] - pair[0];  t_n = (rewards[1] - rewards[0]) / 1000      # a tie is a row with target 0
        append d_n, t_n; G[n, :] = D d_n (Gram of rows); norm_n = |d_n|; n += 1
        k_n[m] = default_rng(SeedSequence([seed, event, 1])).poisson(1, 9)   # vote only; same stream as the primal
        everything is checked before anything is stored (all or nothing)

    ridge(K):                                    # K[i] >= 0 copies of row i (K = 1 for the all-data reader)
        s     = sum K_i |d_i|^2 / sum K_i        # = trace(A) / count of the primal; 0 if no rows or no energy
        alpha = solve(sqrt(K) sqrt(K)^T * G + s I, sqrt(K) * t)               # only rows with K_i > 0
        w     = D^T (sqrt(K) * alpha)            # = solve(A + s I, b) with A = D^T K D, b = D^T K t (push-through)
        s == 0 (nothing taught, or every difference is zero) -> w = 0

    choose(diffs[8,d], event):
        order = default_rng(SeedSequence([seed, event, 3])).permutation(8)
        score per pair, larger is better (see lab.close_call.policy for the arms):
            uniform -> pick order[0]            vote  -> min(p, 1-p) over the 9 member vectors ridge(K_m)
            close   -> -|d . w|                 normalized -> -|d . w| / |d|, zero vector scores 0
            short   -> -|d|
            geometry-> q' (I + Q^T Q)^-1 q = |q|^2 - c' (I + Q Q^T)^-1 c,  c = Q q   (Woodbury, exact)
                       q = d / |d| for the candidate, Q = normalized previous d (not y); zero vector scores 0
        pick the first pair in `order` whose score is within 1e-10 of the best score

Equal to the primal up to floating-point roundoff (tests in tests/unit/test_active_dual.py). The reader is a
detached `lab.stream_voice.memory.Reader` holding only w; this trainer keeps the differences, a reader never does.
The primal is the reference: ../close_call/policy.py, ../committee/policy.py, ../stream_voice/memory.py.
"""

from __future__ import annotations

import numpy as np

from lab.close_call.policy import ARMS, TASKS, TIE
from lab.committee.policy import _ENCODER
from lab.stream_voice.memory import Reader

MEMBERS = 9  # lab.committee.policy.Committee default
_START = 16  # initial row capacity, doubled on demand

__all__ = ["ARMS", "MEMBERS", "TASKS", "TIE", "Agent"]


def _int(v, name: str, low: int = 0) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < low:
        raise ValueError(f"{name} must be an int >= {low}")
    return int(v)


class Agent:
    def __init__(self, arm: str, seed: int, dim: int = 17):
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        self.arm = arm
        self.seed = _int(seed, "seed")
        self.dim = _int(dim, "dim", 1)
        self._cap = _START
        self._rows = np.zeros((_START, self.dim))  # d_i = x1 - x0 of every verified pair
        self._target = np.zeros(_START)  # (y1 - y0) / 1000, zero for a tie
        self._norm = np.zeros(_START)  # |d_i|
        self._gram = np.zeros((_START, _START))  # d_i . d_j
        self._reps = np.zeros((_START, MEMBERS), dtype=np.int64)  # Poisson copies per voter (vote only)
        self._last = -1
        self._count = 0
        self._w = None  # cached all-data vector for the current count

    @property
    def count(self) -> int:
        """Number of verified updates taught so far."""
        return self._count

    # ---- exact ridge in the dual ---------------------------------------------------------------------------

    def _ridge(self, copies: np.ndarray | None) -> np.ndarray:
        """w = solve(A + s I, b) for rows repeated `copies` times (None: once), computed with n x n algebra."""
        n = self._count
        k = np.ones(n) if copies is None else copies[:n].astype(np.float64)
        use = np.flatnonzero(k > 0)
        if len(use) == 0:
            return np.zeros(self.dim)
        k = k[use]
        g = self._gram[np.ix_(use, use)]
        s = float(np.dot(k, np.diag(g))) / float(k.sum())  # trace(A) / count
        if not s > 0:
            return np.zeros(self.dim)
        root = np.sqrt(k)
        with np.errstate(over="ignore", invalid="ignore"):
            alpha = np.linalg.solve(g * np.outer(root, root) + s * np.eye(len(use)), root * self._target[:n][use])
            w = self._rows[:n][use].T @ (root * alpha)
        if not np.isfinite(w).all():
            raise ValueError("serving weights nonfinite")
        return w

    def _all_data(self) -> np.ndarray:
        if self._w is None:
            self._w = self._ridge(None)
        return self._w

    def weights(self) -> np.ndarray:
        """Bootstrap member vectors, shape [members, dim] (a fresh array). Defined for the vote arm only."""
        if self.arm != "vote":
            raise ValueError("weights() is only defined for the vote arm")
        return np.stack([self._ridge(self._reps[:, m]) for m in range(MEMBERS)])

    def reader(self) -> Reader:
        """Detached reader of the all-data ridge. Holds no differences; later teaching never changes it."""
        return Reader(self._all_data(), _ENCODER, self._count)

    # ---- acquisition ---------------------------------------------------------------------------------------

    def _event(self, event) -> int:
        event = _int(event, "event")
        if event <= self._last:
            raise ValueError(f"event {event} is not after the last taught event {self._last}")
        return event

    def _geometry_score(self, d: np.ndarray, norms: np.ndarray) -> np.ndarray:
        """q' (I + Q^T Q)^-1 q for q = unit(d) by Woodbury on the normalized previous differences."""
        n = self._count
        q2 = (norms > 0).astype(np.float64)  # |q|^2 is 1, or 0 for a zero difference
        if n == 0:
            return q2
        pn = self._norm[:n]
        inv_p = np.divide(1.0, pn, out=np.zeros(n), where=pn > 0)
        inv_c = np.divide(1.0, norms, out=np.zeros(TASKS), where=norms > 0)
        c = (d @ self._rows[:n].T) * inv_c[:, None] * inv_p[None, :]  # Q q, [8, n]
        m = np.eye(n) + self._gram[:n, :n] * np.outer(inv_p, inv_p)  # I + Q Q^T
        return q2 - np.einsum("pi,ip->p", c, np.linalg.solve(m, c.T))

    def choose(self, diffs, event) -> int:
        """Index in [0, 8) of the pair to verify. Never mutates state."""
        event = self._event(event)
        try:
            d = np.array(diffs, dtype=np.float64)
        except (TypeError, ValueError) as e:
            raise ValueError("diffs is not numeric") from e
        if d.shape != (TASKS, self.dim):
            raise ValueError(f"diffs must be [{TASKS}, {self.dim}]")
        if not np.isfinite(d).all():
            raise ValueError("nonfinite diffs")
        order = np.random.default_rng(np.random.SeedSequence([self.seed, event, 3])).permutation(TASKS)
        if self.arm == "uniform":
            return int(order[0])
        norms = np.linalg.norm(d, axis=1)
        if self.arm == "vote":
            gaps = d @ self.weights().T  # [8, members]
            p = ((gaps > 0).sum(1) + 0.5 * (gaps == 0).sum(1)) / gaps.shape[1]
            score = np.minimum(p, 1 - p)
        elif self.arm == "close":
            score = -np.abs(d @ self._all_data())
        elif self.arm == "normalized":
            gap = np.abs(d @ self._all_data())
            score = -np.divide(gap, norms, out=np.zeros(TASKS), where=norms > 0)
        elif self.arm == "short":
            score = -norms
        else:  # geometry
            score = self._geometry_score(d, norms)
        near = order[score[order] >= score.max() - TIE]
        return int(near[0])  # `order` lists the ties in shared tie-break order

    def _grow(self) -> None:
        cap = self._cap * 2
        rows = np.zeros((cap, self.dim))
        rows[: self._cap] = self._rows
        gram = np.zeros((cap, cap))
        gram[: self._cap, : self._cap] = self._gram
        reps = np.zeros((cap, MEMBERS), dtype=np.int64)
        reps[: self._cap] = self._reps
        for name in ("_target", "_norm"):
            v = np.zeros(cap)
            v[: self._cap] = getattr(self, name)
            setattr(self, name, v)
        self._rows, self._gram, self._reps, self._cap = rows, gram, reps, cap

    def teach(self, pair, rewards, event, *, verified: bool = True) -> int:
        """At most one update per event, from this agent's own verified pair. Returns 1 if updated, else 0."""
        if not isinstance(verified, (bool, np.bool_)):
            raise TypeError("verified must be a bool")
        event = self._event(event)
        try:
            x = np.array(pair, dtype=np.float64)
            r = np.array(rewards, dtype=np.float64)
        except (TypeError, ValueError) as e:
            raise ValueError("pair or rewards is not numeric") from e
        if x.shape != (2, self.dim) or r.shape != (2,):
            raise ValueError(f"pair must be [2, {self.dim}] and rewards [2]")
        if not (np.isfinite(x).all() and np.isfinite(r).all()):
            raise ValueError("nonfinite pair or rewards")
        if not verified:
            self._last = event
            return 0
        n = self._count
        with np.errstate(over="ignore", invalid="ignore"):
            d = x[1] - x[0]
            t = (r[1] - r[0]) / 1000
            dots = self._rows[:n] @ d
            sq = float(d @ d)
            norm = float(np.linalg.norm(d))
        if not (np.isfinite(d).all() and np.isfinite(t) and np.isfinite(dots).all() and np.isfinite(sq)):
            raise ValueError("statistics overflow")
        reps = None
        if self.arm == "vote":
            reps = np.random.default_rng(np.random.SeedSequence([self.seed, event, 1])).poisson(1, MEMBERS)
        # every check passed: commit
        if n == self._cap:
            self._grow()
        self._rows[n] = d
        self._target[n] = t
        self._norm[n] = norm
        self._gram[n, :n] = dots
        self._gram[:n, n] = dots
        self._gram[n, n] = sq
        if reps is not None:
            self._reps[n] = reps
        self._count = n + 1
        self._w = None
        self._last = event
        return 1
