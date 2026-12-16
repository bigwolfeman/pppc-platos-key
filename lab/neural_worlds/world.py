"""Synthetic batch-scheduling world: public descriptors, hidden mechanics, verified discrete-event execution.

Pseudocode (same control flow as ``simulate``; see PROTOCOL.md):

    d_eff[j] = ceil(kappa * d[j]) if q[j][2] >= 2 else d[j]        # hidden overrun (kappa=1 publicly)
    t = 0; free = capacity; running = []; started = {}
    loop until every job finished:
        release running jobs with finish == t; mark done
        for j in pending ordered by (deadline, index):             # EDF with backfilling
            if all predecessors done and q[j] <= free: start j at t, finish t + d_eff[j]
        if nothing running and nothing startable: error (cannot happen, demand <= capacity)
        t = earliest finish among running
    revenue = sum v[j] * max(0, 1 - max(0, finish[j] - deadline_scale * D[j]) / LATE_WINDOW)
    cost    = sum_j sum_r price[r] * (1 + h[r]) * q[j][r] * d_eff[j]  # hidden surcharge h (0 publicly)
    profit  = revenue - cost

``verify_ledger`` re-derives feasibility and profit from the ledger alone with a different code path
(time-grid accounting) so the executor is independently checked.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

R = 3  # resources: cpu, memory, io
N_JOBS = 5
LATE_WINDOW = 3.0
PRICE_RANGE = (0.6, 3.0)
CAPS = (3, 4, 5)
TAU_RANGE = (0.8, 1.4)
FAMILY_MEANS = {
    "cpu": (2.2, 0.3, 0.3),
    "mem": (0.3, 2.2, 0.3),
    "io": (0.3, 0.3, 2.2),
    "balanced": (1.1, 1.1, 1.1),
    "cpu_mem": (1.8, 1.8, 0.2),
    "mem_io": (0.2, 1.8, 1.8),
    "cpu_io": (1.8, 0.2, 1.8),
    "pipeline": (1.2, 1.2, 1.2),
}
PRACTICE_FAMILIES = ("cpu", "mem", "io", "balanced")
FRESH_FAMILIES = ("cpu_mem", "mem_io", "cpu_io", "pipeline")


@dataclass(frozen=True)
class Hidden:
    """Mechanics the posted descriptors do not state."""

    h: tuple = (0.0, 0.0, 0.0)
    kappa: float = 1.0
    kmin: int = 2  # io demand at or above which the overrun applies


PUBLIC = Hidden()
TRUE = Hidden(h=(0.2, -0.1, 0.15), kappa=1.5, kmin=3)


@dataclass(frozen=True)
class Batch:
    d: tuple  # durations
    q: tuple  # per job demand tuple of length R
    v: tuple
    D: tuple  # nominal deadlines (time units)
    preds: tuple  # per job tuple of predecessor indices (all < j)
    family: str

    def ident(self):
        raw = repr((self.d, self.q, self.v, self.D, self.preds)).encode()
        return hashlib.sha256(raw).hexdigest()[:16]


@dataclass(frozen=True)
class World:
    p: tuple  # posted price per resource unit-time
    c: tuple  # capacity per resource
    tau: float  # deadline scale

    def vec(self):
        return (*[x / 3.0 for x in self.p], *[x / 5.0 for x in self.c], self.tau)


def effective_duration(batch, j, hidden):
    d = batch.d[j]
    if hidden.kappa != 1.0 and batch.q[j][2] >= hidden.kmin:
        return int(math.ceil(hidden.kappa * d - 1e-9))
    return d


def simulate(batch, world, hidden=TRUE):
    """Run the batch; return (profit, ledger). Ledger rows are (job, start, finish)."""
    n = len(batch.d)
    deff = [effective_duration(batch, j, hidden) for j in range(n)]
    free = list(world.c)
    done, started, finish = set(), {}, {}
    running = []
    t = 0
    order = sorted(range(n), key=lambda j: (batch.D[j], j))
    while len(done) < n:
        for j, f in list(running):
            if f == t:
                running.remove((j, f))
                done.add(j)
                for r in range(R):
                    free[r] += batch.q[j][r]
        for j in order:
            if j in started:
                continue
            if all(pr in done for pr in batch.preds[j]) and all(batch.q[j][r] <= free[r] for r in range(R)):
                started[j] = t
                finish[j] = t + deff[j]
                running.append((j, finish[j]))
                for r in range(R):
                    free[r] -= batch.q[j][r]
        if len(done) < n:
            if not running:
                raise RuntimeError("deadlock")
            t = min(f for _, f in running)
    ledger = [(j, started[j], finish[j]) for j in range(n)]
    revenue = sum(
        batch.v[j] * max(0.0, 1.0 - max(0.0, finish[j] - world.tau * batch.D[j]) / LATE_WINDOW) for j in range(n)
    )
    cost = sum(
        world.p[r] * (1.0 + hidden.h[r]) * batch.q[j][r] * deff[j] for j in range(n) for r in range(R)
    )
    return revenue - cost, ledger


def verify_ledger(batch, world, ledger, hidden=TRUE):
    """Independent check by time-grid accounting. Returns recomputed profit; raises on any violation."""
    n = len(batch.d)
    by = {j: (s, f) for j, s, f in ledger}
    assert sorted(by) == list(range(n)), "every job exactly once"
    horizon = max(f for _, f in by.values())
    cost = 0.0
    for t in range(horizon):
        used = [0] * R
        for j, (s, f) in by.items():
            if s <= t < f:
                for r in range(R):
                    used[r] += batch.q[j][r]
        for r in range(R):
            assert used[r] <= world.c[r], f"capacity r{r} at t={t}"
            cost += world.p[r] * (1.0 + hidden.h[r]) * used[r]
    revenue = 0.0
    for j, (s, f) in by.items():
        assert f - s == effective_duration(batch, j, hidden), "duration"
        for pr in batch.preds[j]:
            assert by[pr][1] <= s, "dependency"
        late = max(0.0, f - world.tau * batch.D[j])
        revenue += batch.v[j] * max(0.0, 1.0 - late / LATE_WINDOW)
    return revenue - cost


def profit(batch, world, hidden=TRUE):
    return simulate(batch, world, hidden)[0]


# ---------------------------------------------------------------- generation


def make_batch(rng, family):
    mean = FAMILY_MEANS[family]
    d = [int(rng.integers(1, 5)) for _ in range(N_JOBS)]
    q = []
    for _ in range(N_JOBS):
        row = [int(np.clip(round(mean[r] + rng.normal(0, 0.8)), 0, 3)) for r in range(R)]
        if sum(row) == 0:
            row[int(np.argmax(mean))] = 1
        q.append(tuple(row))
    chain = 0.8 if family == "pipeline" else 0.25
    preds = []
    for j in range(N_JOBS):
        ps = []
        for i in range(j):
            if rng.random() < (chain if i == j - 1 else chain * 0.35):
                ps.append(i)
        preds.append(tuple(ps[:2]))
    early = []
    for j in range(N_JOBS):
        start = max((early[i] for i in preds[j]), default=0)
        early.append(start + d[j])
    D = [int(math.ceil(early[j] * rng.uniform(1.0, 2.2))) for j in range(N_JOBS)]
    v = []
    for j in range(N_JOBS):
        base = 1.5 * sum(q[j]) * d[j]
        v.append(int(max(1, round(base * (1.0 + rng.uniform(-0.1, 0.7))))))
    return Batch(tuple(d), tuple(q), tuple(v), tuple(D), tuple(preds), family)


def make_world(rng):
    lo, hi = PRICE_RANGE
    p = tuple(float(math.exp(rng.uniform(math.log(lo), math.log(hi)))) for _ in range(R))
    c = tuple(int(rng.choice(CAPS)) for _ in range(R))
    tau = float(rng.uniform(*TAU_RANGE))
    return World(p, c, tau)


INTERVENTIONS = [("price", 0), ("price", 1), ("price", 2), ("cap", 0), ("cap", 1), ("cap", 2), ("deadline", 0)]


def intervene(rng, w, kind=None):
    """Return a world differing from ``w`` in exactly one constraint, and the intervention label."""
    kind = kind if kind is not None else INTERVENTIONS[int(rng.integers(len(INTERVENTIONS)))]
    what, k = kind
    if what == "price":
        lo, hi = PRICE_RANGE
        while True:
            x = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
            if max(x, w.p[k]) / min(x, w.p[k]) >= 1.7:
                break
        p = list(w.p)
        p[k] = x
        return World(tuple(p), w.c, w.tau), kind
    if what == "cap":
        choices = [x for x in CAPS if x != w.c[k]]
        c = list(w.c)
        c[k] = int(rng.choice(choices))
        return World(w.p, tuple(c), w.tau), kind
    while True:
        x = float(rng.uniform(*TAU_RANGE))
        if abs(x - w.tau) >= 0.25:
            break
    return World(w.p, w.c, x), kind


@dataclass(frozen=True)
class Quad:
    """Two candidate batches seen in a world and in a one-constraint variant (and an independent random world)."""

    A: Batch
    B: Batch
    w: World
    w_matched: World
    w_random: World
    kind: tuple


def make_quad(role_seed, index, families):
    ss = np.random.SeedSequence([role_seed, index])
    r_act, r_world, r_int, r_rand = (np.random.default_rng(s) for s in ss.spawn(4))
    fa, fb = (families[i] for i in r_act.choice(len(families), size=2, replace=False))
    A, B = make_batch(r_act, fa), make_batch(r_act, fb)
    w = make_world(r_world)
    wm, kind = intervene(r_int, w)
    wr = make_world(r_rand)
    return Quad(A, B, w, wm, wr, kind)
