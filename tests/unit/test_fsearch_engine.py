"""Tests for lab.farm_search.engine on invented tasks only (no benchmark, data, network or GPU)."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from lab.farm_search import engine
from lab.field_views import farm


def _task(catalog, *, plots=4, money=100, days=10, task_id="invented"):
    """catalog: name -> (seed_price, maturity_days, yield_per_harvest, fruit_price)."""
    crops = {
        name: {
            "id": name,
            "name": name,
            "seed_price": s,
            "maturity_days": m,
            "yield_per_harvest": y,
            "fruit_price": p,
        }
        for name, (s, m, y, p) in catalog.items()
    }
    return {
        "task_id": task_id,
        "difficulty": 1,
        "initial_money": money,
        "farmland_count": plots,
        "duration_days": days,
        "available_crops": sorted(crops),
        "crop_catalog": crops,
        "rules": {"day_numbering": "1-based", "harvest_day": "plant_day + maturity_days"},
    }


def _random_task(rng: np.random.Generator, n: int) -> dict:
    catalog = {}
    for i in range(int(rng.integers(1, 6))):
        catalog[f"c{i}"] = (
            int(rng.integers(1, 80)),
            int(rng.integers(1, 9)),
            int(rng.integers(1, 5)),
            int(rng.integers(1, 90)),
        )
    return _task(
        catalog,
        plots=int(rng.integers(0, 12)),
        money=int(rng.integers(0, 600)),
        days=int(rng.integers(1, 25)),
        task_id=f"random-{n}",
    )


def _replay(task, plan) -> int:
    """Independent executor: enforces cash, plot capacity, ripening and horizon; returns profit."""
    table = farm._crop_table(task)
    cash, planted, ripe = task["initial_money"], 0, {}
    for entry in sorted(plan["days"], key=lambda item: item["day"]):
        day = entry["day"]
        for op in entry["harvest"]:
            assert ripe[day][op["crop"]] >= op["quantity"]
            ripe[day][op["crop"]] -= op["quantity"]
            planted -= op["quantity"]
        for op in entry["sell"]:
            cash += op["quantity"] * (table[op["crop"]]["gross"] // table[op["crop"]]["yield"])
        for op in entry["buy_seeds"]:
            cash -= op["quantity"] * table[op["crop"]]["seed"]
            assert cash >= 0
        for op in entry["plant"]:
            planted += op["quantity"]
            at = day + table[op["crop"]]["days"]
            assert at <= task["duration_days"]
            ripe.setdefault(at, {})
            ripe[at][op["crop"]] = ripe[at].get(op["crop"], 0) + op["quantity"]
        assert planted <= task["farmland_count"]
    assert all(q == 0 for left in ripe.values() for q in left.values())
    return cash - task["initial_money"]


def test_exports():
    assert engine.DIM == 17
    assert engine.HEADS == (0, 1, 2, 3)


def test_single_crop_hand_plan():
    task = _task({"a": (10, 2, 1, 25)}, plots=2, money=30, days=4)
    plan, profit, trace = engine.rollout(task, 0)
    assert plan == {
        "task_id": "invented",
        "days": [
            {
                "day": 1,
                "harvest": [],
                "sell": [],
                "buy_seeds": [{"crop": "a", "quantity": 2}],
                "plant": [{"crop": "a", "quantity": 2}],
            },
            {
                "day": 3,
                "harvest": [{"crop": "a", "quantity": 2}],
                "sell": [{"crop": "a", "quantity": 2}],
                "buy_seeds": [],
                "plant": [],
            },
        ],
    }
    assert list(plan["days"][0]) == ["day", "harvest", "sell", "buy_seeds", "plant"]
    assert profit == 30
    assert [(t["day"], t["crops"], t["chosen"]) for t in trace] == [(1, ["a"], 0)]
    assert set(trace[0]) == {"crops", "features", "prior", "chosen", "day"}


def test_never_plants_past_horizon_and_skips_unprofitable():
    task = _task({"loss": (10, 1, 1, 5), "flat": (10, 1, 1, 10), "slow": (5, 5, 1, 50), "ok": (5, 2, 1, 9)}, days=4)
    for head in engine.HEADS:
        plan, _, trace = engine.rollout(task, head)
        for entry in plan["days"]:
            for op in entry["plant"]:
                assert op["crop"] == "ok"
                assert entry["day"] + 2 <= 4
        assert all(t["crops"] == ["ok"] for t in trace)  # loss/flat unprofitable, slow cannot ripen by day 4


def test_no_candidates_gives_empty_plan():
    for task in (
        _task({"a": (10, 2, 1, 25)}, money=5),
        _task({"a": (10, 2, 1, 25)}, plots=0),
        _task({"a": (10, 2, 1, 5)}),
        _task({"a": (10, 5, 1, 25)}, days=5),
    ):
        plan, profit, trace = engine.rollout(task, 0)
        assert plan == {"task_id": "invented", "days": []}
        assert profit == 0
        assert trace == []


def test_same_day_repeat_decisions_and_trace():
    task = _task({"a": (10, 2, 1, 40), "b": (5, 2, 1, 10)}, plots=3, money=25, days=4)
    plan, profit, trace = engine.rollout(task, 0)
    assert [(t["day"], t["crops"], t["chosen"]) for t in trace] == [(1, ["a", "b"], 0), (1, ["b"], 0)]
    assert plan["days"][0]["buy_seeds"] == [{"crop": "a", "quantity": 2}, {"crop": "b", "quantity": 1}]
    assert plan["days"][0]["plant"] == plan["days"][0]["buy_seeds"]
    # day 1: 2 a (20) + 1 b (5), cash 0. day 3: 2*40 + 10 = 90 cash, nothing fits the horizon.
    assert profit == 90 - 25
    assert [entry["day"] for entry in plan["days"]] == [1, 3]


def test_alphabetic_tie_breaks():
    task = _task({"y": (10, 2, 1, 30), "x": (10, 2, 1, 30), "z": (10, 2, 1, 30)}, plots=1, money=10, days=3)
    for head in engine.HEADS:
        plan, _, trace = engine.rollout(task, head)
        assert trace[0]["crops"] == ["x", "y", "z"]
        assert trace[0]["chosen"] == 0
        assert plan["days"][0]["plant"] == [{"crop": "x", "quantity": 1}]


def test_priors_for_each_head():
    # day 1, D = 11, remaining 10. a: seed 10, 3 days, gross 40, net 30. b: seed 4, 4 days, gross 12, net 8.
    task = _task({"a": (10, 3, 1, 40), "b": (4, 4, 3, 4)}, plots=5, money=40, days=11)
    expected = {
        0: [math.log(30 / 3), math.log(8 / 4)],
        1: [math.log(30 / (10 * 3)), math.log(8 / (4 * 4))],
        2: [math.log(math.log(40 / 10) / 3), math.log(math.log(12 / 4) / 4)],
        3: [math.log(30 * (10 // 3) / 10), math.log(8 * (10 // 4) / 4)],
    }
    for head, want in expected.items():
        _, _, trace = engine.rollout(task, head)
        assert trace[0]["crops"] == ["a", "b"]
        assert trace[0]["prior"].dtype == np.float64
        np.testing.assert_allclose(trace[0]["prior"], want, rtol=0, atol=1e-12)


def test_head3_uses_remaining_horizon():
    task = _task({"a": (10, 3, 1, 40)}, plots=1, money=10, days=11)
    _, _, trace = engine.rollout(task, 3)
    assert [t["day"] for t in trace] == [1, 4, 7]
    for t, floors in zip(trace, (3, 2, 1), strict=True):
        np.testing.assert_allclose(t["prior"], [math.log(30 * floors / 10)], atol=1e-12)


def test_features_values():
    task = _task({"a": (10, 3, 1, 40), "b": (4, 4, 3, 4)}, plots=5, money=40, days=11)
    _, _, trace = engine.rollout(task, 0)
    first = trace[0]
    features = first["features"]
    assert features.dtype == np.float64
    assert features.shape == (2, engine.DIM)
    # candidate a: seed 10, days 3, gross 40, net 30; day 1: remaining 10, free 5, cash 40, nothing pending
    maxqty = min(5, 40 // 10)
    want_a = [
        math.log(10 / 50),
        math.log(3 / 5),
        math.log(40 / 100),
        math.log(30 / 50),
        math.log(40 / 10),
        math.log(30 / 3),
        math.log(30 / (3 * 10)),
        10 / 24,
        5 / 24,
        math.log(40 / (5 * 50)),
        3 / 10,
        (10 // 3) / 6,
        (10 % 3) / 3,
        maxqty / 5,
        maxqty * 10 / 40,
        math.log(1 + 40 / (5 * 10)),
        math.log(1 + 0 / 41),
    ]
    np.testing.assert_allclose(features[0], want_a, rtol=0, atol=1e-12)


def test_context_features_after_pending_purchase():
    # one decision plants 2 a (cash 25 -> 5, free 3 -> 1, pending 2*25 = 50), then b (seed 5) is the only candidate
    task = _task({"a": (10, 2, 1, 25), "b": (5, 2, 1, 8)}, plots=3, money=25, days=6)
    _, _, trace = engine.rollout(task, 0)
    assert [t["crops"] for t in trace[:2]] == [["a", "b"], ["b"]]
    row = trace[1]["features"][0]
    cash, free, remaining = 5, 1, 5
    maxqty = min(free, cash // 5)
    np.testing.assert_allclose(
        row[7:],
        [
            remaining / 24,
            free / 24,
            math.log(cash / (free * 50)),
            2 / remaining,
            (remaining // 2) / 6,
            (remaining % 2) / 2,
            maxqty / free,
            maxqty * 5 / cash,
            math.log(1 + cash / (free * 5)),
            math.log(1 + 50 / (cash + 1)),
        ],
        rtol=0,
        atol=1e-12,
    )


def test_matches_public_plan_task_for_arithmetic_heads():
    rng = np.random.default_rng(1234)
    for n in range(40):
        task = _random_task(rng, n)
        for head, planner in ((0, "net_per_day"), (1, "return_rate")):
            plan, profit, _ = engine.rollout(task, head)
            assert plan == farm.plan_task(task, planner)
            assert profit == _replay(task, plan)


def test_profit_matches_independent_replay_for_all_heads():
    rng = np.random.default_rng(99)
    for n in range(40):
        task = _random_task(rng, n)
        for head in engine.HEADS:
            plan, profit, trace = engine.rollout(task, head)
            assert isinstance(profit, int)
            assert profit == _replay(task, plan)
            assert all(t["features"].shape == (len(t["crops"]), engine.DIM) for t in trace)
            assert all(t["prior"].shape == (len(t["crops"]),) for t in trace)
            assert all(isinstance(t["chosen"], int) and isinstance(t["day"], int) for t in trace)


def test_deterministic_and_no_mutation():
    task = _task({"a": (10, 2, 1, 25), "b": (5, 3, 2, 9)}, plots=6, money=70, days=12)
    before = copy.deepcopy(task)
    first = engine.rollout(task, 2)
    second = engine.rollout(task, 2)
    assert task == before
    assert first[0] == second[0] and first[1] == second[1]
    for a, b in zip(first[2], second[2], strict=True):
        assert a["crops"] == b["crops"] and a["chosen"] == b["chosen"] and a["day"] == b["day"]
        np.testing.assert_array_equal(a["features"], b["features"])


def test_adjust_changes_choice_and_sees_float64_features():
    task = _task({"a": (10, 2, 1, 40), "b": (5, 2, 1, 10)}, plots=1, money=10, days=4)
    seen = []

    def prefer_b(features):
        seen.append(features)
        assert features.dtype == np.float64 and features.shape == (2, engine.DIM)
        return np.array([0.0, 100.0])

    plan, _, trace = engine.rollout(task, 0, adjust=prefer_b)
    assert trace[0]["crops"] == ["a", "b"]
    assert trace[0]["chosen"] == 1
    assert plan["days"][0]["plant"] == [{"crop": "b", "quantity": 1}]
    np.testing.assert_allclose(trace[0]["prior"], [math.log(30 / 2), math.log(5 / 2)], atol=1e-12)
    assert len(seen) == len(trace)


def test_adjust_none_and_zero_match_baseline_and_callback_cannot_alter_trace():
    task = _task({"a": (10, 2, 1, 40), "b": (5, 2, 1, 10)}, plots=3, money=25, days=6)
    base = engine.rollout(task, 1)

    def zero(features):
        features[:] = 123.0  # mutating the callback copy must not leak into the trace
        return np.zeros(features.shape[0])

    for adjust in (lambda f: None, zero):
        plan, profit, trace = engine.rollout(task, 1, adjust=adjust)
        assert (plan, profit) == base[:2]
        assert all(np.all(t["features"] != 123.0) for t in trace)


@pytest.mark.parametrize(
    "bad",
    [
        lambda f: np.zeros(f.shape[0] + 1),
        lambda f: np.zeros((f.shape[0], 1)),
        lambda f: np.full(f.shape[0], np.nan),
        lambda f: np.full(f.shape[0], np.inf),
    ],
)
def test_bad_adjust_fails_loud(bad):
    task = _task({"a": (10, 2, 1, 40), "b": (5, 2, 1, 10)}, plots=1, money=10, days=4)
    with pytest.raises(ValueError, match="adjust"):
        engine.rollout(task, 0, adjust=bad)


def test_force_overrides_exactly_one_decision():
    task = _task({"a": (10, 2, 1, 40), "b": (5, 2, 1, 10)}, plots=3, money=25, days=4)
    base_plan, _, base_trace = engine.rollout(task, 0)
    assert [t["crops"][t["chosen"]] for t in base_trace] == ["a", "b"]
    plan, profit, trace = engine.rollout(task, 0, force=(0, "b"))
    # decision 0 forced to b (cash 25 buys 3 b, free 0); no later decision exists
    assert [(t["day"], t["crops"][t["chosen"]]) for t in trace] == [(1, "b")]
    assert plan["days"][0]["plant"] == [{"crop": "b", "quantity": 3}]
    assert profit == 30 - 15
    # forcing decision 1 keeps decision 0 as the head chooses it (not a prefix replay of anything else)
    plan, _, trace = engine.rollout(task, 0, force=(1, "b"))
    assert [t["crops"][t["chosen"]] for t in trace] == ["a", "b"]
    # forcing the same crop the head picks is a no-op
    assert engine.rollout(task, 0, force=(0, "a"))[0] == base_plan


def test_force_applies_only_to_the_named_decision_later_ones_stay_free():
    task = _task({"a": (10, 2, 1, 40), "b": (10, 2, 1, 25)}, plots=1, money=10, days=7)
    # decisions: day 1, 3, 5 (each plants one crop). Head 0 prefers a each time.
    _, _, base = engine.rollout(task, 0)
    assert [t["crops"][t["chosen"]] for t in base] == ["a", "a", "a"]
    _, _, trace = engine.rollout(task, 0, force=(1, "b"))
    assert [t["crops"][t["chosen"]] for t in trace] == ["a", "b", "a"]


def test_force_validation():
    task = _task({"a": (10, 2, 1, 40), "b": (5, 2, 1, 10)}, plots=1, money=10, days=4)
    for force in ((0, "zzz"), (1, "a"), (-1, "a"), (0,), ["0", "a"], (True, "a"), "a"):
        with pytest.raises(ValueError, match="force|forced"):
            engine.rollout(task, 0, force=force)
    with pytest.raises(TypeError, match="force crop"):
        engine.rollout(task, 0, force=(0, 1))
    # crop unaffordable at the decision is ineligible
    poor = _task({"a": (10, 2, 1, 40), "b": (50, 2, 1, 200)}, plots=1, money=10, days=4)
    with pytest.raises(ValueError, match="not eligible"):
        engine.rollout(poor, 0, force=(0, "b"))


@pytest.mark.parametrize("head", [-1, 4, True, 1.0, "0", None])
def test_head_validation(head):
    with pytest.raises(ValueError, match="head"):
        engine.rollout(_task({"a": (10, 2, 1, 40)}), head)


def test_numpy_integer_head_accepted():
    task = _task({"a": (10, 2, 1, 40)})
    assert engine.rollout(task, np.int64(2))[1] == engine.rollout(task, 2)[1]


def test_invalid_task_fields_fail_loud():
    with pytest.raises(ValueError):
        engine.rollout(_task({"a": (0, 2, 1, 40)}), 0)
    with pytest.raises(ValueError):
        engine.rollout(_task({"a": (10, 0, 1, 40)}), 0)
    with pytest.raises(ValueError):
        engine.rollout(_task({"a": (10, 2, 1, 40)}, days=0), 0)
    broken = _task({"a": (10, 2, 1, 40)})
    del broken["farmland_count"]
    with pytest.raises(KeyError):
        engine.rollout(broken, 0)
