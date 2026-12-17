"""Synthetic fixture rehearsal for the four arms. Reuses the L1 invented world with planted hidden rules; nothing here
comes from the benchmark. The stream and test tasks are identical for every arm and seed."""

from __future__ import annotations

from lab.retail_signal.fixture import World, episode, fixture_record

from .actor import GuardActor
from .bridge import GuardMethod


class _R:
    def __init__(self, i, rew, rec):
        self.instruction, self.reward, self.record = i, rew, rec


def run_guard_fixture(arm: str, seed: int = 0, windows: int = 5, serving: int = 120, test: int = 64, mix=(("cancel", 1), ("return", 3), ("modify", 1))) -> dict:
    world = World(1000)
    kinds = [k for k, w in mix for _ in range(w)]
    method = GuardMethod(arm, seed)
    actor = GuardActor()
    pos, wins, details = 0, [], []
    for w in range(windows):
        batch = []
        for _ in range(serving):
            pos += 1
            text, _ = world.make(pos, world.rng.choice(kinds))
            if method.learns:
                rew, trace = episode(world, method, text, w, actor)
                batch.append(_R(text, rew, fixture_record(text, trace, rew)))
                if len(batch) == method.block_size:
                    method.update(batch)
                    batch = []
        if batch:
            method.update(batch)
        hits = []
        for _ in range(test):
            text, _ = world.make(pos, world.rng.choice(kinds))
            rew, _tr = episode(world, method, text, w, actor)
            hits.append(rew)
            info = dict(episode.last or {})
            details.append(dict(info, window=w, reward=rew, changed=int(bool(info) and info["chosen"] != info["d0"])))
        wins.append(sum(hits) / len(hits))
    return {"window_test": wins, "method": method, "details": details}


def fixture_gate(seed: int = 0, **kw) -> dict:
    """G7. Counts only; returns the evidence and the verdict of each clause."""
    res = {a: run_guard_fixture(a, seed, **kw) for a in ("docs", "local_optimistic", "local_conservative")}
    planted = range(1, len(res["docs"]["window_test"]))
    gain = sum(res["local_conservative"]["window_test"][w] - res["docs"]["window_test"][w] for w in planted)
    changes = {a: [sum(d["changed"] for d in r["details"] if d["window"] == w) for w in range(len(r["window_test"]))] for a, r in res.items()}
    return {
        "window_test": {a: r["window_test"] for a, r in res.items()},
        "changes_per_window": changes,
        "conservative_leaves_docs_where_wrong": gain > 0 and sum(changes["local_conservative"][w] for w in planted) > 0,
        "window0_changes_optimistic_gt_conservative": changes["local_optimistic"][0] > changes["local_conservative"][0],
    }
