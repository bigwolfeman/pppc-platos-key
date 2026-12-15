"""Tests for lab.farm_challenge.expert on invented farms only (no benchmark task, data, outcome, network or GPU)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lab.farm_challenge import expert
from lab.farm_search import engine
from lab.field_views import farm


def _row(seed, days, gross):
    return {"seed": seed, "days": days, "gross": gross, "net": gross - seed}


def _task(catalog, *, plots, money, days, task_id="invented"):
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


def _random_task(rng, n, plots, days):
    catalog = {
        f"c{i}": (
            int(rng.integers(5, 90)),
            int(rng.integers(1, 9)),
            int(rng.integers(1, 5)),
            int(rng.integers(5, 90)),
        )
        for i in range(int(rng.integers(2, 7)))
    }
    return _task(catalog, plots=plots, money=200, days=days, task_id=f"invented-{n}")


def _final_cash(task, plan):
    """Independent executor for a plan; returns final cash and fails on any illegal step."""
    table = farm._crop_table(task)
    cash, planted, ripe = task["initial_money"], 0, {}
    for entry in sorted(plan["days"], key=lambda e: e["day"]):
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
    return cash


def _scores(head, rows, remaining, free, cash, pending):
    x = engine._features(rows, remaining, free, cash, pending)
    prior = engine._log_prior(head, rows, remaining)
    return x, prior, prior + expert.adjust(head, x)


def test_decode_recovers_integers_on_every_decision_of_invented_farms():
    rng = np.random.default_rng(7)
    checked = 0
    for n, (plots, days) in enumerate([(16, 16), (24, 24), (28, 28), (7, 12)]):
        task = _random_task(rng, n, plots, days)
        table = farm._crop_table(task)
        for head in engine.HEADS:
            _, _, trace = engine.rollout(task, head)
            for step in trace:
                state = expert.decode(step["features"])
                for i, crop in enumerate(step["crops"]):
                    row = table[crop]
                    assert state["seed"][i] == row["seed"]
                    assert state["days"][i] == row["days"]
                    assert state["gross"][i] == row["gross"]
                    assert state["net"][i] == row["net"]
                    assert state["remaining"][i] == days - step["day"]
                    assert state["cycles"][i] == (days - step["day"]) // row["days"]
                    assert state["batch"][i] == min(state["free"][i], state["cash"][i] // row["seed"])
                    assert state["pending"][i] >= 0
                    checked += 1
    assert checked > 100


def test_prior_rederived_from_features_matches_the_engine_prior():
    rng = np.random.default_rng(3)
    for n in range(6):
        task = _random_task(rng, n, 24, 24)
        for head in engine.HEADS:
            _, _, trace = engine.rollout(task, head)
            for step in trace:
                np.testing.assert_allclose(
                    expert.prior(head, expert.decode(step["features"])), step["prior"], rtol=0, atol=1e-12
                )


def test_adjust_is_finite_pure_deterministic_and_does_not_touch_input():
    rows = [_row(20, 2, 50), _row(50, 5, 200), _row(35, 3, 90)]
    x = engine._features(rows, 23, 16, 200, 0)
    snapshot = x.copy()
    for head in expert.HEADS:
        a = expert.adjust(head, x)
        b = expert.adjust(head, x)
        assert a.shape == (3,) and a.dtype == np.float64 and np.all(np.isfinite(a))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(x, snapshot)
    # offsets also work for numpy-integer heads and float32 input
    assert expert.adjust(np.int64(2), x.astype(np.float32)).shape == (3,)


def test_offsets_depend_on_the_candidate_row_only_up_to_the_tie_bias():
    rows = [_row(20, 2, 50), _row(50, 5, 200), _row(35, 3, 90), _row(12, 4, 40)]
    x = engine._features(rows, 20, 12, 260, 300)
    for head in expert.HEADS:
        full = expert.adjust(head, x)
        for i in range(len(rows)):
            alone = expert.adjust(head, x[[i]])[0]
            assert full[i] == pytest.approx(alone - 1e-9 * i, abs=1e-12)
        perm = [2, 0, 3, 1]
        shuffled = expert.adjust(head, x[perm])
        np.testing.assert_allclose(shuffled + 1e-9 * np.arange(4), full[perm] + 1e-9 * np.array(perm), atol=1e-12)


def test_hand_computed_final_cash_on_a_blank_farm():
    # Day 1 of a 24 day farm: T = 23, 16 free plots, $200. A: seed 20, 2 days, gross 50. B: seed 50, 5 days, gross 200.
    a, b = _row(20, 2, 50), _row(50, 5, 200)
    state = expert.decode(engine._features([a, b], 23, 16, 200, 0))
    assert list(state["batch"]) == [10, 4] and list(state["cycles"]) == [11, 4]
    assert list(state["tail"]) == pytest.approx([0.5, 0.6])
    # head 1: 200 + q * net * (n + 0.5 * tail)
    np.testing.assert_allclose(expert.final_cash(1, state), [200 + 10 * 30 * 11.25, 200 + 4 * 150 * 4.3])
    # head 2: no tail credit; A fills 16 plots after 1 harvest (4 * 50 * 4 + 3 * 16 * 150 for B)
    np.testing.assert_allclose(expert.final_cash(2, state), [10 * 20 * 2.5 + 10 * 16 * 30, 4 * 50 * 4 + 3 * 16 * 150])
    # head 0: same plus 0.35 * tail * cap * net (both lines are at the 16 plot cap)
    np.testing.assert_allclose(
        expert.final_cash(0, state),
        [5300 + 0.35 * 0.5 * 16 * 30, 8000 + 0.35 * 0.6 * 16 * 150],
    )


def test_offset_plus_prior_is_log_final_cash_minus_tie_bias():
    rows = [_row(20, 2, 50), _row(50, 5, 200), _row(35, 3, 90)]
    for head in expert.HEADS:
        x, prior, score = _scores(head, rows, 23, 16, 200, 0)
        state = expert.decode(x)
        target = np.log(expert.final_cash(head, state)) - 1e-9 * np.arange(3)
        np.testing.assert_allclose(score, target, atol=1e-12)
        np.testing.assert_allclose(prior, expert.prior(head, state), atol=1e-12)


def test_exact_ties_resolve_to_the_first_alphabetical_candidate():
    rows = [_row(30, 3, 80)] * 3
    x = engine._features(rows, 20, 10, 300, 0)
    for head in expert.HEADS:
        assert int(np.argmax(engine._log_prior(head, rows, 20) + expert.adjust(head, x))) == 0


def test_land_regime_prefers_net_per_plot_day_over_roi():
    a, b = _row(10, 2, 25), _row(60, 6, 120)  # A: ROI 2.5 per 2 days, net 7.5/day. B: ROI 2 per 6 days, net 10/day.
    for head in expert.HEADS:
        _, _, score = _scores(head, [a, b], 18, 8, 600, 0)  # cash for every plot of both crops
        assert int(np.argmax(score)) == 1


def test_scarce_cash_prefers_fast_compounding_and_pending_cash_can_flip_the_choice():
    a, b = _row(10, 2, 25), _row(60, 6, 120)
    for head in expert.HEADS:
        _, _, score = _scores(head, [a, b], 18, 8, 120, 0)
        assert int(np.argmax(score)) == 0  # B would buy only 2 of 8 plots
    picks = [int(np.argmax(_scores(head, [a, b], 18, 8, 120, 600)[2])) for head in expert.HEADS]
    assert picks[1] == 0 and picks[2] == 0  # no pending reinvestment assumed
    assert picks[3] == 1  # all pending cash reinvested: land fills, so net per plot matters


def test_heads_are_diverse_on_invented_states_and_tail_credit_differs():
    # T = 5: crop 0 (3 days) fits once with 2 idle days, crop 1 (5 days) fits once exactly.
    rows = [_row(40, 3, 100), _row(40, 5, 100)]
    x = engine._features(rows, 5, 10, 400, 0)
    state = expert.decode(x)
    assert list(state["tail"]) == pytest.approx([2 / 3, 0.0])
    # head 2 (no tail credit) and head 3 (generous tail credit) disagree about how much the idle tail is worth
    cash2, cash3 = expert.final_cash(2, state), expert.final_cash(3, state)
    assert cash3[0] / cash2[0] > cash3[1] / cash2[1]
    # each head ranks the same pair differently from the next at some invented state
    rng = np.random.default_rng(11)
    choices = set()
    for _ in range(200):
        n = int(rng.integers(2, 6))
        pool = [
            _row(int(s), int(d), int(s) + int(rng.integers(1, 90)))
            for s, d in zip(rng.integers(5, 90, n), rng.integers(1, 9, n), strict=True)
        ]
        remaining, free = int(rng.integers(9, 28)), int(rng.integers(1, 29))
        cash = int(rng.integers(max(r["seed"] for r in pool), 800))
        pending = int(rng.integers(0, 3)) * int(rng.integers(0, 600))
        x = engine._features(pool, remaining, free, cash, pending)
        choices.add(
            tuple(int(np.argmax(engine._log_prior(h, pool, remaining) + expert.adjust(h, x))) for h in range(4))
        )
    assert any(len(set(c)) > 1 for c in choices)
    assert len({c[0] for c in choices} | {c[1] for c in choices}) > 1


@pytest.mark.parametrize(("plots", "days"), [(16, 16), (24, 24), (28, 28)])
def test_rollouts_with_every_head_stay_legal_and_use_the_same_candidate_set(plots, days):
    rng = np.random.default_rng(plots)
    for n in range(4):
        task = _random_task(rng, n, plots, days)
        for head in expert.HEADS:
            base_plan, base_cash, base_trace = engine.rollout(task, head)
            plan, cash, trace = engine.rollout(task, head, adjust=lambda x, h=head: expert.adjust(h, x))
            assert _final_cash(task, plan) - task["initial_money"] == cash
            assert _final_cash(task, base_plan) - task["initial_money"] == base_cash
            # the first decision of every farm offers the same legal set; a farm always reaches a plan
            assert trace[0]["crops"] == base_trace[0]["crops"]
            for step in trace:
                assert step["features"].shape == (len(step["crops"]), expert.DIM)


def test_adjust_counts_one_call_per_decision_and_never_returns_nan_across_the_state_space():
    rng = np.random.default_rng(5)
    for _ in range(300):
        n = int(rng.integers(1, 6))
        pool = [
            _row(int(s), int(d), int(s) + int(rng.integers(1, 120)))
            for s, d in zip(rng.integers(1, 100, n), rng.integers(1, 12, n), strict=True)
        ]
        remaining = int(rng.integers(max(r["days"] for r in pool), 28))
        free = int(rng.integers(1, 30))
        cash = int(rng.integers(max(r["seed"] for r in pool), 5000))
        pending = int(rng.integers(0, 4000))
        x = engine._features(pool, remaining, free, cash, pending)
        for head in expert.HEADS:
            out = expert.adjust(head, x)
            assert out.shape == (n,) and np.all(np.isfinite(out))


def test_secondary_cohort_28_plots_uses_the_same_code_and_plot_cap():
    a = _row(20, 2, 50)
    # blank 28 plot farm: cap is every free plot, no metadata needed
    state = expert.decode(engine._features([a], 27, 28, 200, 0))
    assert expert._plots(state)[0] == 28
    # busy 28 day farm with few free plots: the remaining time says 28 plots, not 16 or 24
    state = expert.decode(engine._features([a], 25, 6, 200, 900))
    assert expert._plots(state)[0] == 28
    # busy farm, 12 days left, 3 free plots: smallest public size 16
    state = expert.decode(engine._features([a], 12, 3, 200, 900))
    assert expert._plots(state)[0] == 16
    # the plot cap is identical for all candidates of one decision
    rows = [_row(20, 2, 50), _row(50, 5, 200), _row(7, 1, 12)]
    state = expert.decode(engine._features(rows, 20, 5, 300, 700))
    assert len(set(expert._plots(state))) == 1


def test_rejects_bad_heads_shapes_and_non_finite_or_impossible_features():
    x = engine._features([_row(20, 2, 50)], 10, 4, 100, 0)
    for bad in (4, -1, True, 1.0, "0", None):
        with pytest.raises(ValueError, match="head"):
            expert.adjust(bad, x)
    with pytest.raises(ValueError, match="shape"):
        expert.adjust(0, x[:, :16])
    with pytest.raises(ValueError, match="shape"):
        expert.adjust(0, x[:0])
    bad = x.copy()
    bad[0, 3] = math.nan
    with pytest.raises(ValueError, match="finite"):
        expert.adjust(0, bad)
    bad = x.copy()
    bad[0, 7] = 1 / 24  # one day left cannot fit a 2 day crop
    with pytest.raises(ValueError, match="mature"):
        expert.adjust(0, bad)
