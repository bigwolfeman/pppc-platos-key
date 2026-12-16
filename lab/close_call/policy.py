"""Close-call acquisition: choose which of 8 preselected pairs to verify. Generic CPU NumPy, no data, no I/O.

Cheaper follow-up of lab/committee/policy.py. Only `vote` pays for a committee.

Pseudocode (the code has the same control flow):

    teach(pair[2,d], rewards[2], event, verified):
        validate everything; event must be > every earlier event (no duplicate, no going back)
        if not verified: record the event, return 0
        all-data GapMemory.observe(pair, rewards)            # same update, every arm, own pair only
        vote:     the Committee also updates its 9 Poisson-bootstrap voters (lab.committee.policy)
        geometry: G += q q^T with q = unit(pair[1] - pair[0])
        count += 1

    choose(diffs[8,d], event):                               # diffs = rival - anchor, one pair per task
        order = default_rng(SeedSequence([seed, event, 3])).permutation(8)
        w     = the 17 all-data coefficients (the reader); vote uses the voters' coefficients instead
        score per pair, larger is better:
            uniform    -> pick order[0]                      # no score, no reader
            vote       -> min(p, 1-p), p = mean of (gap > 0) + half of (gap == 0) over voters, gap = w_m . d
            close      -> -|d . w|
            normalized -> -|d . w| / norm(d)                 # zero vector scores 0
            short      -> -norm(d)                           # no trained scores, no reader
            geometry   -> q' solve(I + sum q_prior q_prior', q), q = d / norm(d), zero vector -> 0
        pick the first pair in `order` whose score is within 1e-10 of the best score

Only `vote` builds a lab.committee.policy.Committee. The reader of every arm is its all-data GapMemory
with no prior term. `uniform`, `short` and `geometry` never ask for a reader inside `choose`.
"""

from __future__ import annotations

import numpy as np

from lab.committee.policy import _ENCODER, Committee
from lab.stream_voice.memory import GapMemory, Reader

ARMS = ("uniform", "vote", "close", "normalized", "short", "geometry")
TIE = 1e-10
TASKS = 8


def _int(v, name: str, low: int = 0) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < low:
        raise ValueError(f"{name} must be an int >= {low}")
    return int(v)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else np.zeros_like(v)


class Agent:
    def __init__(self, arm: str, seed: int, dim: int = 17):
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        self.arm = arm
        self.seed = _int(seed, "seed")
        self.dim = _int(dim, "dim", 1)
        self._committee = Committee(self.seed, self.dim) if arm == "vote" else None
        self._mem = None if arm == "vote" else GapMemory(self.dim, _ENCODER)
        self._geometry = np.eye(self.dim) if arm == "geometry" else None
        self._last = -1
        self._count = 0

    @property
    def count(self) -> int:
        """Number of verified updates taught so far."""
        return self._count

    def reader(self) -> Reader:
        """Detached reader of the all-data memory (for `vote`, the committee's all-data reader)."""
        return self._committee.reader() if self._committee is not None else self._mem.reader()

    def _event(self, event) -> int:
        event = _int(event, "event")
        if event <= self._last:
            raise ValueError(f"event {event} is not after the last taught event {self._last}")
        return event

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
            gaps = d @ self._committee.weights().T  # [8, members]
            p = ((gaps > 0).sum(1) + 0.5 * (gaps == 0).sum(1)) / gaps.shape[1]
            score = np.minimum(p, 1 - p)
        elif self.arm == "close":
            score = -np.abs(d @ self.reader().w)
        elif self.arm == "normalized":
            gap = np.abs(d @ self.reader().w)
            score = -np.divide(gap, norms, out=np.zeros(TASKS), where=norms > 0)
        elif self.arm == "short":
            score = -norms
        else:  # geometry
            q = np.stack([_unit(v) for v in d])
            score = np.einsum("pi,ip->p", q, np.linalg.solve(self._geometry, q.T))
        near = order[score[order] >= score.max() - TIE]
        return int(near[0])  # `order` lists the ties in shared tie-break order

    def teach(self, pair, rewards, event, *, verified: bool) -> int:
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
        if self._committee is not None:
            self._committee.teach(x, r, event, verified=True)  # raises before it changes anything
        else:
            self._mem.observe(x, r, verified=True)
        if self._geometry is not None:
            q = _unit(x[1] - x[0])
            self._geometry = self._geometry + np.outer(q, q)
        self._last = event
        self._count += 1
        return 1
