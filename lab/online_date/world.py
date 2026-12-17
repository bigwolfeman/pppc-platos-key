"""Evaluator-side world: calendar receipts, mapping blocks, per-block streams and common random numbers.

Independent re-derivation of lab/bank_dates/score.py::receipts (test: tests/unit/test_online_date_world.py).
Nothing here is imported by learners; learners never see intents, tables or text.
"""

import numpy as np

OFFSETS = (1, 2, 4, 7)
SEED_MAPS = 20261713  # published study
SEED_STREAM = 20261718  # this spike, precommitted in PLAN.md


def mapping(n_intents, blocks, seed=SEED_MAPS):
    """Workspace maps [blocks*4, n_intents] of action indices; workspace w = 4*block + rotation."""
    rng = np.random.default_rng(seed)
    maps = np.stack([rng.permutation(np.arange(n_intents) % 4) for _ in range(blocks)])
    return ((maps[:, None, :] + np.arange(4)[None, :, None]) % 4).reshape(-1, n_intents)


def receipts(starts, intents, maps):
    """Receipt table [workspaces, jobs, 4] int8, exactly one 1 per job and per (block, action) column set."""
    starts = np.asarray(starts, dtype="datetime64[D]")
    intents = np.asarray(intents)
    expected = np.busday_offset(starts[:, None], list(OFFSETS))  # [jobs, 4]
    truth = expected[np.arange(len(starts)), maps[:, intents]]  # [W, jobs]
    y = (expected[None, :, :] == truth[:, :, None]).astype("i1")
    if not np.all(y.sum(2) == 1):
        raise ValueError("calendar: deadlines not distinct")
    blocks = len(maps) // 4
    if not np.all(y.reshape(blocks, 4, len(starts), 4).sum(1) == 1):
        raise ValueError("calendar: rotations not balanced")
    return y


def calendar_strict(start):
    """Original calendar() equivalent, kept here so tests can compare both without import side effects."""
    return [str(d) for d in np.busday_offset(np.datetime64(start), list(OFFSETS))]


def block_draws(block, jobs):
    """Permutation and common random numbers for one mapping block (shared by all learners/rotations/noise)."""
    perm = np.random.default_rng([SEED_STREAM, 1, block]).permutation(jobs)
    u1 = np.random.default_rng([SEED_STREAM, 2, block]).random(jobs)
    u2 = np.random.default_rng([SEED_STREAM, 3, block]).random(jobs)
    v = np.random.default_rng([SEED_STREAM, 4, block]).random(jobs)
    return perm, u1, u2, v
