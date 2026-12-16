"""Committee acquisition policy: pick which public comparison to ask about next. Generic CPU NumPy, no data, no I/O.

Pseudocode (the code has the same control flow):

    teach(pair[2,d], rewards[2], event, verified):
        validate everything; event must be > every earlier event (no duplicate, no going back)
        record the event; if not verified: return 0 (no update)
        k[m] = default_rng(SeedSequence([seed, event, 1])).poisson(1, members)   # same for every arm
        member m sees the comparison k[m] times; the all-data memory sees it once
        G += u u^T with u = unit(pair[1] - pair[0])                              # geometry only
        count += 1

    choose(menus, anchors, event, arm):
        pairs = (task, rival) ascending over tasks then candidates, skipping the anchor
        rank  = inverse of default_rng(SeedSequence([seed, event, 0])).permutation(len(pairs))
        for each pair: gaps_m = w_m . (x_rival - x_anchor)
            vote     = min(p, 1 - p), p = (#gap>0 + #gap==0 / 2) / members
            spread   = population std of gaps
            leverage = q' inv(G) q, q = unit(x_rival - x_anchor), G = I + sum of previous u u^T
        task0 = default_rng(SeedSequence([seed, event, 2])).integers(len(menus))   # uniform task
        nominee[t] = lowest-rank pair of task t
        uniform  -> nominee[task0]              rival    -> max vote inside task0
        task     -> max vote over the nominees  joint    -> max vote over all pairs
        spread   -> max spread over all pairs   geometry -> max leverage over all pairs
        max ties: within 1e-10 of the best; the lowest rank wins. Every arm computes everything above.

Voters are the `members` bootstrap GapMemory objects; the all-data GapMemory is the reader, not a voter.
`info["candidates"]` is the number of menus (tasks) offered. Reads use stored state only: no future data.
"""

from __future__ import annotations

import copy

import numpy as np

from lab.stream_voice.memory import GapMemory, Reader

ARMS = ("uniform", "rival", "task", "joint", "spread", "geometry")
TIE = 1e-10
_ENCODER = "committee-policy-1"


def _int(v, name: str, low: int = 0) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < low:
        raise ValueError(f"{name} must be an int >= {low}")
    return int(v)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else np.zeros_like(v)


class Committee:
    def __init__(self, seed: int, dim: int = 17, members: int = 9):
        self.seed = _int(seed, "seed")
        self.dim = _int(dim, "dim", 1)
        self.members = _int(members, "members", 1)
        self._voters = [GapMemory(self.dim, _ENCODER) for _ in range(self.members)]
        self._full = GapMemory(self.dim, _ENCODER)
        self._geometry = np.eye(self.dim)
        self._last = -1
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    def weights(self) -> np.ndarray:
        """Current member vectors, shape [members, dim] (a fresh array)."""
        return np.stack([m.weights() for m in self._voters])

    def reader(self) -> Reader:
        """Detached reader of the all-data memory (never the ensemble)."""
        return self._full.reader()

    def _event(self, event) -> int:
        event = _int(event, "event")
        if event <= self._last:
            raise ValueError(f"event {event} is not after the last taught event {self._last}")
        return event

    def teach(self, pair, rewards, event, *, verified: bool) -> int:
        """At most one update per event. Returns 1 if it updated, 0 if unverified. All-or-nothing."""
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
        reps = np.random.default_rng(np.random.SeedSequence([self.seed, event, 1])).poisson(1, self.members)
        voters = copy.deepcopy(self._voters)
        full = copy.deepcopy(self._full)
        for m, k in zip(voters, reps, strict=True):
            if k:
                m.observe_batch([(x, r)] * int(k), verified=True)
        full.observe_batch([(x, r)], verified=True)
        u = _unit(x[1] - x[0])
        self._voters, self._full = voters, full  # commit only after every member succeeded
        self._geometry = self._geometry + np.outer(u, u)
        self._last = event
        self._count += 1
        return 1

    def choose(self, menus, anchors, event, arm: str):
        """Returns (task_index, rival_index, info) for the selected public comparison."""
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        event = self._event(event)
        if not isinstance(menus, (list, tuple)) or len(menus) not in (1, 8):
            raise ValueError("menus must be a list of 1 or 8 candidate matrices")
        if not isinstance(anchors, (list, tuple)) or len(anchors) != len(menus):
            raise ValueError("anchors must align with menus")
        mats, anc = [], []
        for i, (m, a) in enumerate(zip(menus, anchors, strict=True)):
            try:
                m = np.array(m, dtype=np.float64)
            except (TypeError, ValueError) as e:
                raise ValueError(f"menu {i} is not numeric") from e
            if m.ndim != 2 or m.shape[1] != self.dim or m.shape[0] < 2 or not np.isfinite(m).all():
                raise ValueError(f"menu {i} must be finite with shape [n>=2, {self.dim}]")
            a = _int(a, f"anchor {i}")
            if a >= len(m):
                raise ValueError(f"anchor {i} out of range")
            mats.append(m)
            anc.append(a)

        pairs = [(t, c) for t, m in enumerate(mats) for c in range(len(m)) if c != anc[t]]
        order = np.random.default_rng(np.random.SeedSequence([self.seed, event, 0])).permutation(len(pairs))
        rank = np.empty(len(pairs), dtype=np.int64)
        rank[order] = np.arange(len(pairs))
        task0 = int(np.random.default_rng(np.random.SeedSequence([self.seed, event, 2])).integers(len(mats)))

        diffs = np.stack([mats[t][c] - mats[t][anc[t]] for t, c in pairs])
        gaps = diffs @ self.weights().T  # [pairs, members]
        p = ((gaps > 0).sum(1) + 0.5 * (gaps == 0).sum(1)) / self.members
        vote = np.minimum(p, 1 - p)
        spread = gaps.std(axis=1)
        q = np.stack([_unit(d) for d in diffs])
        leverage = np.einsum("pi,ip->p", q, np.linalg.solve(self._geometry, q.T))

        tasks = np.array([t for t, _ in pairs])

        def best(idx: np.ndarray, value: np.ndarray) -> int:
            v = value[idx]
            near = idx[v >= v.max() - TIE]
            return int(near[np.argmin(rank[near])])

        every = np.arange(len(pairs))
        nominee = np.array([best(np.flatnonzero(tasks == t), -rank.astype(float)) for t in range(len(mats))])
        picks = {
            "uniform": int(nominee[task0]),
            "rival": best(np.flatnonzero(tasks == task0), vote),
            "task": best(nominee, vote),
            "joint": best(every, vote),
            "spread": best(every, spread),
            "geometry": best(every, leverage),
        }
        k = picks[arm]
        info = {
            "vote": float(vote[k]),
            "spread": float(spread[k]),
            "leverage": float(leverage[k]),
            "candidates": len(mats),
        }
        return int(pairs[k][0]), int(pairs[k][1]), info
