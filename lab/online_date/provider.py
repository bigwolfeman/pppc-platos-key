"""Strict outcome provider. The only path from the sealed receipt table to a learner is one bit per job.

Vectorized over replicas (rotation x noise) of ONE learner; the ledger charges every call.
The one-receipt provider has no method that returns another column, the table, or the job's intent.
"""

import numpy as np


class ProviderError(RuntimeError):
    pass


class StrictProvider:
    """query(job, actions) -> bits of the selected actions only. One call per job, in order. 1 charge per replica."""

    def __init__(self, table, noise, flips, cursor=0):
        # table [R, T, 4] int8 (held privately); noise [R] flip probability; flips [T] shared uniforms
        self._table = np.asarray(table)
        self._noise = np.asarray(noise, dtype=np.float64)
        self._flips = np.asarray(flips, dtype=np.float64)
        self._cursor = int(cursor)  # a restarted process resumes at its saved job
        self.replicas = len(self._table)
        self.calls = 0

    def query(self, job, actions):
        if job != self._cursor:
            raise ProviderError(f"out-of-order or repeated query: job {job}, expected {self._cursor}")
        actions = np.asarray(actions)
        if actions.shape != (self.replicas,) or actions.min() < 0 or actions.max() > 3:
            raise ProviderError("one action in 0..3 per replica")
        bit = self._table[np.arange(self.replicas), job, actions].astype(np.int8)
        bit ^= (self._flips[job] < self._noise).astype(np.int8)
        self._cursor += 1
        self.calls += self.replicas
        return bit


class PrivilegedProvider(StrictProvider):
    """Full-information ceiling: returns the true action and charges 4 receipts. Noise-free by design."""

    CHARGE = 4

    def query(self, job, actions):  # no selected-action path for ceilings
        raise ProviderError("privileged provider answers query_full only")

    def query_full(self, job):
        if job != self._cursor:
            raise ProviderError(f"out-of-order or repeated query: job {job}, expected {self._cursor}")
        self._cursor += 1
        self.calls += self.CHARGE * self.replicas
        return self._table[:, job, :].argmax(1)


def poison_table(table, actions, rng):
    """Keep only the cell of each job's chosen action; every other cell becomes a random bit.

    table [R,T,4], actions [R,T]. Replaying with this table must not change any one-receipt learner.
    """
    table = np.asarray(table)
    keep = np.arange(4)[None, None, :] == np.asarray(actions)[:, :, None]
    junk = rng.integers(0, 2, table.shape).astype(table.dtype)
    return np.where(keep, table, junk)
