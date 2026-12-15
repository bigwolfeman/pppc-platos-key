import json

import numpy as np
import pytest

from lab.farm_challenge import run
from lab.farm_search import policy, stats


def test_field_replay_and_checksums():
    p = run.OLD
    rows = run.read(p / "rows.json")
    bodies = run.read(p / "plans.json")
    assert stats.compare(rows) == run.read(p / "result.json")
    for row in rows:
        for name, x in row["arms"].items():
            s = bodies[row["id"]][name]
            assert policy.sha(s) == x["plan"]
            assert json.loads(s)["task_id"] == row["id"]
    assert len(run.restore()) == 3


def test_role_disjointness():
    old = {k for group in run.read(run.cohort.HERE / "split.json").values() for _, _, k in group}
    fresh = [k for d in run.read(run.HERE / "split.json").values() for group in d.values() for _, k in group]
    assert len(fresh) == len(set(fresh)) == 262 and not set(fresh) & old


def test_reject_exposure(tmp_path):
    with pytest.raises(ValueError, match="unexpected field"):
        run.select(tmp_path, [{"task_id": "x", "reference_method": "leak"}])


def test_frozen_behavior():
    weights = run.restore()
    x = np.random.default_rng(0).normal(size=(10, 17))
    y = x.copy()
    y[:, 7:] *= -3
    assert not policy.forward(weights["fixed"], x).any()
    np.testing.assert_array_equal(
        policy.forward(weights["static"], x, True), policy.forward(weights["static"], y, True)
    )
    assert np.any(policy.forward(weights["learned"], x) != policy.forward(weights["learned"], y))


def test_challenge_replay():
    p = run.OLD.parent / "2026-12-15-resource-aware-farm-challenge"
    rows = run.read(p / "rows.json")
    plans = run.read(p / "plans.json")
    assert run.summarize(rows) == run.read(p / "result.json")
    for r in rows:
        for a, v in r["arms"].items():
            assert policy.sha(plans[r["id"]][a]) == v["plan"] and v["status"] == "completed"
            assert v["seconds"] < 1 and v["proposals"] == 4
