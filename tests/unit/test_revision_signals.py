import math
from copy import deepcopy

import numpy as np
import pytest

from lab.revision.decisions import actor, decode, first_cash, js, posterior, ranks, review, terms
from lab.revision.run import compose, fit, ranking


def example():
    return {
        "seed": 1,
        "horizon": 16,
        "offers": [
            {"crop": str(i), "cost": 10, "revenue": 25, "estimate": 6, "actual": m, "day": d}
            for i, (m, d) in enumerate([(5, 11), (6, 12), (7, 10)])
        ],
    }


def test_local_and_revised_context():
    w = example()
    o = w["offers"][0]
    before = actor(w, o, "prior")
    assert actor(w, {**o, "actual": 9}, "prior") == before
    assert actor(w, o, "evidence") == before.replace("maturity 06", "maturity 05")
    assert actor(w, o, "placebo") == before.replace("ID 55", "ID 54")
    assert actor(w, o, "misleading") == before.replace("maturity 06", "maturity 07")
    assert len({terms(w["offers"][1], m) for m in ["prior", "evidence", "placebo", "misleading"]}) == 1
    assert first_cash(w, [0, 1, 0]) == 5 and "profit: 5." in review(w, [0, 1, 0], "forced")
    assert "choose D." in review(w, [0, 1, 0], "abstain")


def test_js_and_competing_selection():
    assert js([1, 0], [0, 1]) == pytest.approx(math.log(2))
    assert js([0.5, 0.5], [0.5, 0.5]) == 0
    base = [[-1.0, -1.0], [-7.0, -1.0]]
    tie = [[-2.0, -2.0], [-2.0, -2.0]]
    assert posterior(base)[0] > 0.99
    logs = {
        "prior": [base, tie, base],
        "evidence": [base[::-1], tie, base],
        "misleading": [base, tie, base[::-1]],
        "placebo": [base, tie, base],
    }
    _, p = ranks(example(), logs, [0, 1, 0], [1, 0, 0], [0, 0, 1])
    assert p["js"] == 0 and p["margin"] == p["surprise"] == 1 and p["misleading"] == p["review"] == 2
    assert decode(logs["prior"]) == [0, 0, 0]
    with pytest.raises(ValueError):
        decode([tie, tie, [[float("nan"), 0], [0, 0]]])


def test_one_slot_only_and_no_future_input_to_rank():
    w = example()
    v = np.array([[[[1, 0], [0, 1]], [[1, 1], [1, 1]], [[0, 1], [1, 0]]]], dtype=float)
    z = [[-1, -1], [-2, -1]]
    logs = {k: [z, z, z] for k in ("prior", "evidence", "misleading", "placebo")}
    a = [{"seed": 1, "choices": [0, 0, 0], "revised": [0, 0, 0], "logs": logs, "review": [1, 2, 3]}]
    key, n = fit([w], a, v)
    assert n == 2
    mem = ranking([w], a, key, v)
    before = deepcopy(mem)
    future = [{"seed": 1, "choices": [0, 0, 0], "revised": [1, 1, 1]}]
    compose(mem, future, [w])
    assert all(sum(bits) == 1 for bits in future[0]["plans"].values()) and mem == before
    assert future[0]["plans"]["review"] == [0, 0, 1]
    mem[0]["write"]["review"][1] += 1
    with pytest.raises(ValueError):
        compose(mem, future, [w])
    with pytest.raises(ValueError):
        fit([w], [{"choices": [0, 1, 1]}], v)


def test_failure_saved_and_one_exception_not_enough(tmp_path):
    from lab.revision.run import checkpoint_actor, read, require_disjoint

    w = example()
    z = np.zeros((3, 5))
    r = {"choices": [0, 0, 0]}
    with pytest.raises(ValueError, match="constant actor"):
        checkpoint_actor(tmp_path, [w], [r], z)
    assert read(tmp_path / "initial.json") == [r] and np.array_equal(np.load(tmp_path / "states.npy"), z)
    r["choices"] = [0, 1, 0]
    with pytest.raises(ValueError, match="one distinct offer"):
        checkpoint_actor(tmp_path, [w, w], [r, r], z, calibration=True)
    assert read(tmp_path / "calibration.json") == [r, r]
    with pytest.raises(ValueError, match="reused prior prompts"):
        require_disjoint({"smoke": [w], "audit": [{**w, "seed": 12}]})
    with pytest.raises(ValueError, match="reused prior prompts"):
        require_disjoint({"audit": [w]}, [w])


def test_archived_practice_would_stop_before_audit(tmp_path):
    from dataclasses import asdict
    from pathlib import Path

    from lab.revision import world
    from lab.revision.run import checkpoint_actor, read

    if not world.planner_path().exists():
        pytest.skip("pinned simulator unavailable")
    prior = read(Path("lab/spikes/revision-audit/invalid/practice.json"))
    with pytest.raises(ValueError, match="one distinct offer"):
        checkpoint_actor(tmp_path, [asdict(w) for w in world.worlds("smoke")], prior, np.zeros(1))
