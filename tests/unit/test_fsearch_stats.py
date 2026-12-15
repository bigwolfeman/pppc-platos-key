"""Gates and numbers of the Farm proposal-construction evaluator, on fabricated rows only."""

import copy
import hashlib
import json
import math

import numpy as np
import pytest

from lab.farm_search import stats
from lab.farm_search.stats import ARMS, GateError, compare

N3, N5 = 64, 128


def plan_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def make_arm(plan, score=0.5, success=False, profit=100, seconds=1.0, unique=2):
    return {
        "score": score,
        "success": success,
        "profit": profit,
        "status": "completed",
        "plan": plan_hash(plan),
        "seconds": seconds,
        "unique": unique,
        "proposals": 4,
    }


def make_rows(shuffle_seed=None):
    """Fabricated rows with the sealed coverage.

    Every arm starts as the same plan with the same outcome. Then ``learned`` gets its own plan: higher score on
    tasks with i % 4 == 0, lower on i % 4 == 1, same plan (so a tie) otherwise. ``static`` has its own plan that
    scores 0.25 higher than fixed on every task.
    """
    rows = []
    for d, n in ((3, N3), (5, N5)):
        for i in range(n):
            base = make_arm(f"base-{d}-{i}", score=0.4 + 0.001 * i, profit=100 + i, seconds=2.0)
            arms = {name: dict(base) for name in ARMS}
            if i % 4 == 0:
                arms["learned"] = make_arm(
                    f"learned-{d}-{i}",
                    score=base["score"] + 0.5,
                    success=True,
                    profit=base["profit"] + 10,
                    seconds=3.0,
                    unique=4,
                )
            elif i % 4 == 1:
                arms["learned"] = make_arm(
                    f"learned-{d}-{i}", score=base["score"] - 0.1, profit=base["profit"] - 5, seconds=3.0, unique=3
                )
            arms["static"] = make_arm(
                f"static-{d}-{i}", score=base["score"] + 0.25, profit=base["profit"] + 1, seconds=0.5, unique=1
            )
            arms["inverted"] = make_arm(f"inverted-{d}-{i}", score=base["score"] - 0.2, profit=base["profit"] - 2)
            rows.append({"id": f"t{d}-{i:03d}", "difficulty": d, "arms": arms})
    if shuffle_seed is not None:
        np.random.default_rng(shuffle_seed).shuffle(rows)
    return rows


def failures(rows):
    with pytest.raises(GateError) as info:
        compare(rows)
    return info.value.failures


def test_output_is_json_and_deterministic():
    rows = make_rows()
    out = compare(rows)
    assert json.loads(json.dumps(out)) == out
    assert compare(copy.deepcopy(rows)) == out
    assert out["schema"] == stats.SCHEMA
    assert set(out["difficulties"]) == {"d3", "d5"}
    for d in out["difficulties"].values():
        assert set(d["arms"]) == set(ARMS)
        assert set(d["contrasts"]) == {
            "learned_minus_fixed",
            "learned_minus_inverted",
            "learned_minus_static",
            "learned_minus_shuffled",
            "learned_minus_early",
            "static_minus_fixed",
        }
    assert out["coverage"] == {"d3": 64, "d5": 128}


def test_row_order_does_not_change_result():
    assert compare(make_rows(shuffle_seed=1)) == compare(make_rows())


def test_primary_counts_and_mean():
    out = compare(make_rows())
    c = out["difficulties"]["d5"]["contrasts"]["learned_minus_fixed"]
    quarter = N5 // 4
    assert c["score"]["better"] == quarter
    assert c["score"]["worse"] == quarter
    assert c["score"]["tie"] == N5 - 2 * quarter
    assert c["plans_changed"] == 2 * quarter
    expected = (quarter * 0.5 - quarter * 0.1) / N5
    assert c["score"]["mean_diff"] == pytest.approx(expected)
    lo, hi = c["score"]["ci95"]
    assert lo < c["score"]["mean_diff"] < hi
    assert out["primary"]["name"] == "d5_learned_minus_fixed_score"
    assert out["primary"]["mean_diff"] == c["score"]["mean_diff"]
    assert out["primary"]["ci95"] == c["score"]["ci95"]
    assert out["primary"]["n"] == N5


def test_profit_and_success_contrasts():
    c = compare(make_rows())["difficulties"]["d3"]["contrasts"]["learned_minus_fixed"]
    q = N3 // 4
    assert c["profit"]["higher"] == q and c["profit"]["lower"] == q and c["profit"]["equal"] == N3 - 2 * q
    assert c["profit"]["total_diff"] == q * 10 - q * 5
    assert c["profit"]["mean_diff"] == pytest.approx((q * 10 - q * 5) / N3)
    assert c["success"] == {
        "a": q,
        "b": 0,
        "gained": q,
        "lost": 0,
        "net": q,
        "mean_diff": pytest.approx(q / N3),
        "ci95": c["success"]["ci95"],
    }
    assert c["seconds_mean_diff"] == pytest.approx(2 * q * 1.0 / N3)
    # reversed contrast: static minus fixed has every task better, no losses, no ties
    s = compare(make_rows())["difficulties"]["d3"]["contrasts"]["static_minus_fixed"]
    assert (s["score"]["better"], s["score"]["worse"], s["score"]["tie"]) == (N3, 0, 0)
    assert s["score"]["mean_diff"] == pytest.approx(0.25)
    assert s["score"]["ci95"][0] == pytest.approx(0.25) and s["score"]["ci95"][1] == pytest.approx(0.25)
    assert s["unique_mean_diff"] == pytest.approx(1 - 2)


def test_lost_successes_counted():
    rows = make_rows()
    for r in rows:
        if r["difficulty"] == 5:
            r["arms"]["inverted"]["success"] = True  # inverted differs in plan from learned
    # an arm with its own plan may carry any outcome
    c = compare(rows)["difficulties"]["d5"]["contrasts"]["learned_minus_inverted"]
    assert c["success"]["b"] == N5
    assert c["success"]["lost"] == N5 - N5 // 4
    assert c["success"]["gained"] == 0
    assert c["success"]["net"] == -c["success"]["lost"]


def test_arm_tables():
    out = compare(make_rows())["difficulties"]["d5"]["arms"]
    q = N5 // 4
    fixed, learned, static = out["fixed"], out["learned"], out["static"]
    assert fixed["n"] == N5
    assert fixed["score_total"] == pytest.approx(sum(0.4 + 0.001 * i for i in range(N5)))
    assert fixed["score_mean"] == pytest.approx(fixed["score_total"] / N5)
    assert fixed["successes"] == 0 and learned["successes"] == q
    assert fixed["profit_total"] == sum(100 + i for i in range(N5))
    assert fixed["seconds_total"] == pytest.approx(2.0 * N5)
    assert fixed["unique_total"] == 2 * N5 and fixed["unique_mean"] == 2
    assert fixed["proposals_total"] == 4 * N5
    assert learned["unique_counts"] == {"1": 0, "2": N5 - 2 * q, "3": q, "4": q}
    assert static["unique_counts"]["1"] == N5


def test_bootstrap_matches_independent_computation():
    rows = make_rows()
    out = compare(rows)
    for d, n in ((3, N3), (5, N5)):
        tasks = sorted((r for r in rows if r["difficulty"] == d), key=lambda r: r["id"])
        diff = np.array([t["arms"]["learned"]["score"] - t["arms"]["fixed"]["score"] for t in tasks])
        rng = np.random.default_rng(0)
        idx = rng.integers(0, n, (10_000, n))
        lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
        got = out["difficulties"][f"d{d}"]["contrasts"]["learned_minus_fixed"]["score"]["ci95"]
        assert got == [float(lo), float(hi)]


def test_rng_is_restarted_per_difficulty():
    base = compare(make_rows())
    rows = make_rows()
    for r in rows:
        if r["difficulty"] == 5:
            for a in r["arms"].values():
                a["score"] += 1.0
                a["plan"] = plan_hash(a["plan"] + "x")
    changed = compare(rows)
    assert changed["difficulties"]["d3"] == base["difficulties"]["d3"]


def test_mean_and_interval_are_paired_not_independent():
    # score of every arm moves by the same task effect: the paired interval is tight around zero
    rows = make_rows()
    for r in rows:
        eff = (hash(r["id"]) % 7) / 10
        for a in r["arms"].values():
            a["score"] += eff
        r["arms"]["learned"] = dict(r["arms"]["fixed"])
    # learned is a copy of fixed, so every paired difference is exactly zero
    c = compare(rows)["difficulties"]["d5"]["contrasts"]["learned_minus_fixed"]
    assert c["score"]["mean_diff"] == 0 and c["score"]["ci95"] == [0.0, 0.0]
    assert c["score"]["tie"] == N5 and c["plans_changed"] == 0


def test_score_can_exceed_one():
    rows = make_rows()
    rows[0]["arms"]["static"]["score"] = 3.5
    assert compare(rows)["difficulties"]["d3"]["arms"]["static"]["score_total"] > 0


def test_coverage_gates():
    rows = make_rows()
    assert any("difficulty 3" in f for f in failures(rows[1:]))
    assert any("difficulty 5" in f for f in failures(rows[:-1]))
    assert any("difficulty" in f for f in failures(rows + [copy.deepcopy(rows[0])]))
    assert any("not a list" in f for f in failures("rows"))


def test_duplicate_id_and_bad_row_shape():
    rows = make_rows()
    rows[1]["id"] = rows[0]["id"]
    assert any("duplicate id" in f for f in failures(rows))
    rows = make_rows()
    rows[0]["extra"] = 1
    assert any("fields" in f for f in failures(rows))
    rows = make_rows()
    rows[0] = "nope"
    assert any("not a dict" in f for f in failures(rows))
    rows = make_rows()
    rows[0]["id"] = ""
    assert any("non-empty" in f for f in failures(rows))
    rows = make_rows()
    rows[0]["id"] = 7
    assert any("non-empty" in f for f in failures(rows))


@pytest.mark.parametrize("bad", [4, 0, True, "3", 3.0 + 0.5])
def test_difficulty_gate(bad):
    rows = make_rows()
    rows[0]["difficulty"] = bad
    assert any("is not 3 or 5" in f for f in failures(rows))


def test_arm_set_gate():
    rows = make_rows()
    del rows[0]["arms"]["early"]
    assert any("arms" in f for f in failures(rows))
    rows = make_rows()
    rows[0]["arms"]["bonus"] = dict(rows[0]["arms"]["fixed"])
    assert any("arms" in f for f in failures(rows))
    rows = make_rows()
    rows[0]["arms"] = []
    assert any("arms" in f for f in failures(rows))


@pytest.mark.parametrize(
    ("field", "bad", "text"),
    [
        ("score", float("nan"), "score"),
        ("score", float("inf"), "score"),
        ("score", True, "score"),
        ("score", "0.5", "score"),
        ("success", 1, "success"),
        ("success", None, "success"),
        ("profit", 1.5, "profit"),
        ("profit", True, "profit"),
        ("profit", float("nan"), "profit"),
        ("status", "failed", "status"),
        ("plan", "abc", "plan"),
        ("plan", "A" * 64, "plan"),
        ("plan", 5, "plan"),
        ("seconds", float("nan"), "seconds"),
        ("seconds", -0.1, "seconds"),
        ("seconds", float("inf"), "seconds"),
        ("unique", 0, "unique"),
        ("unique", 5, "unique"),
        ("unique", 2.0, "unique"),
        ("proposals", 3, "proposals"),
        ("proposals", 5, "proposals"),
    ],
)
def test_arm_field_gates(field, bad, text):
    rows = make_rows()
    rows[0]["arms"]["learned"] = dict(rows[0]["arms"]["learned"])
    rows[0]["arms"]["learned"][field] = bad
    got = failures(rows)
    assert any(text in f and "learned" in f for f in got)


def test_arm_extra_or_missing_field():
    rows = make_rows()
    rows[0]["arms"]["learned"] = dict(rows[0]["arms"]["learned"], hidden_reference=1.0)
    assert any("fields" in f for f in failures(rows))
    rows = make_rows()
    rows[0]["arms"]["learned"] = {k: v for k, v in rows[0]["arms"]["learned"].items() if k != "seconds"}
    assert any("fields" in f for f in failures(rows))


def test_identical_plan_must_have_identical_outcome():
    rows = make_rows()
    # fixed and early share a plan on task 0; changing early's score breaks the invariant
    rows[0]["arms"]["early"] = dict(rows[0]["arms"]["early"], score=rows[0]["arms"]["early"]["score"] + 0.01)
    assert any("share plan" in f for f in failures(rows))
    rows = make_rows()
    rows[0]["arms"]["early"] = dict(rows[0]["arms"]["early"], success=True)
    assert any("share plan" in f for f in failures(rows))
    rows = make_rows()
    rows[0]["arms"]["early"] = dict(rows[0]["arms"]["early"], profit=rows[0]["arms"]["early"]["profit"] + 1)
    assert any("share plan" in f for f in failures(rows))


def test_identical_plan_may_differ_in_seconds_and_unique():
    rows = make_rows()
    rows[0]["arms"]["early"] = dict(rows[0]["arms"]["early"], seconds=9.0, unique=4)
    assert compare(rows)["difficulties"]["d3"]["n"] == N3


def test_same_plan_across_tasks_is_not_constrained():
    rows = make_rows()
    shared = plan_hash("shared")
    rows[0]["arms"]["static"] = make_arm("shared", score=0.1)
    rows[1]["arms"]["static"] = make_arm("shared", score=0.9)
    assert shared == rows[0]["arms"]["static"]["plan"]
    compare(rows)


def test_all_failures_listed_and_capped():
    rows = make_rows()
    for r in rows:
        r["arms"]["learned"] = dict(r["arms"]["learned"], seconds=float("nan"))
    got = failures(rows)
    assert len(got) == stats._MAX_FAILURES + 1
    assert got[-1].startswith("... and ")
    rows = make_rows()
    rows[0]["arms"]["learned"] = dict(rows[0]["arms"]["learned"], score=float("nan"), seconds=-1.0)
    got = failures(rows)
    assert sum("row 't3-000'" in f for f in got) == 2


def test_numpy_scalars_are_accepted_and_summary_stays_json():
    rows = make_rows()
    a = rows[0]["arms"]["learned"]
    a["score"] = np.float64(a["score"])
    a["profit"] = np.int64(a["profit"])
    a["unique"] = np.int64(a["unique"])
    out = compare(rows)
    json.dumps(out)
    assert all(math.isfinite(x) for x in out["primary"]["ci95"])
