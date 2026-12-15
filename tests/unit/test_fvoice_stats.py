"""Gates and numbers of the Farm state-reading evaluator, on fabricated rows only (no data, model, network or GPU)."""

from __future__ import annotations

import copy
import json
import random

import numpy as np
import pytest

from lab.farm_voice import stats
from lab.farm_voice.stats import ARMS, CONTRASTS, GateError, compare

N3, N5 = 64, 128
CROPS = ["apple", "beet", "corn"]


def outcome(score, profit=0, success=False):
    return {"score": score, "profit": profit, "success": success, "status": "completed"}


def row(rid, difficulty, crops, scores, arm_scores=None, profits=None, successes=None):
    """One fabricated row. ``arm_scores``: arm -> list; default every arm prefers the first crop."""
    m = len(crops)
    default = [1.0] + [0.0] * (m - 1)
    return {
        "id": rid,
        "difficulty": difficulty,
        "crops": list(crops),
        "outcomes": [
            outcome(s, (profits or [100 + 10 * j for j in range(m)])[j], (successes or [False] * m)[j])
            for j, s in enumerate(scores)
        ],
        "scores": {arm: list((arm_scores or {}).get(arm, default)) for arm in ARMS},
    }


def onehot(m, j):
    return [1.0 if k == j else 0.0 for k in range(m)]


def filler(rid, difficulty):
    return row(rid, difficulty, ["zed"], [0.5], profits=[7])


def pad(rows):
    """Fill each difficulty with single-crop tasks (no choice, no pairs) up to the sealed coverage."""
    out = list(rows)
    for d, want in stats.COVERAGE.items():
        have = sum(r["difficulty"] == d for r in out)
        out += [filler(f"pad-{d}-{i:03d}", d) for i in range(want - have)]
    return out


def make_rows(shuffle_seed=None):
    """Three-crop tasks at both difficulties.

    Task i has winner w = i % 3 (score 1.0); the other crops score 0.1 * (j + 1), all distinct from 1.0.
    context picks the winner when i is even, else crop 0; crop always picks crop 0; rate always picks crop 2;
    inverted picks the lowest-scoring crop; late is all ties (so crop 0); other arms default to crop 0.
    """
    rows = []
    for d, n in stats.COVERAGE.items():
        for i in range(n):
            w = i % 3
            sc = [1.0 if j == w else 0.1 * (j + 1) for j in range(3)]
            low = min(range(3), key=lambda j: sc[j])
            arm_scores = {
                "context": onehot(3, w if i % 2 == 0 else 0),
                "crop": onehot(3, 0),
                "rate": onehot(3, 2),
                "inverted": onehot(3, low),
                "late": [0.0, 0.0, 0.0],
            }
            profits = [100 + 10 * j + i for j in range(3)]
            succ = [j == w for j in range(3)]
            rows.append(row(f"d{d}-{i:03d}", d, CROPS, sc, arm_scores, profits, succ))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(rows)
    return rows


def tasks_of(rows, d):
    return sorted((r for r in rows if r["difficulty"] == d), key=lambda r: r["id"])


def chosen(r, arm):
    s = r["scores"][arm]
    return s.index(max(s))  # list.index returns the first maximum


def test_arms_and_contrasts_are_exact():
    assert ARMS == (
        "rate",
        "crop",
        "context",
        "early",
        "late",
        "inverted",
        "raw",
        "mlp_context",
        "mlp_raw",
        "mlp_engineered",
    )
    want = (
        ["context_minus_crop"]
        + [f"context_minus_{b}" for b in ARMS if b not in ("context", "crop")]
        + [f"mlp_context_minus_{b}" for b in ("mlp_engineered", "rate", "crop", "context", "mlp_raw")]
        + [f"mlp_engineered_minus_{b}" for b in ("rate", "context", "crop")]
    )
    # context_minus_crop comes first (primary); the context-minus-others list has no duplicate
    assert list(CONTRASTS) == [want[0]] + sorted(want[1:], key=want.index)
    assert len(CONTRASTS) == len(set(CONTRASTS)) == 1 + 8 + 5 + 3
    assert CONTRASTS["context_minus_crop"] == ("context", "crop")
    assert CONTRASTS["mlp_engineered_minus_context"] == ("mlp_engineered", "context")


def test_output_is_json_deterministic_and_input_untouched():
    rows = make_rows()
    frozen = copy.deepcopy(rows)
    out = compare(rows)
    assert rows == frozen
    assert json.loads(json.dumps(out)) == out
    assert compare(copy.deepcopy(rows)) == out
    assert out["schema"] == stats.SCHEMA
    assert out["arms"] == list(ARMS) and out["contrasts"] == list(CONTRASTS)
    assert out["coverage"] == {"d3": 64, "d5": 128}
    assert set(out["difficulties"]) == {"d3", "d5"}
    for d, n in (("d3", N3), ("d5", N5)):
        rep = out["difficulties"][d]
        assert rep["n"] == n
        assert set(rep["arms"]) == set(ARMS)
        assert set(rep["contrasts"]) == set(CONTRASTS)
        assert set(rep) == {"n", "arms", "oracle", "contrasts", "reversals"}


def test_row_order_does_not_change_result():
    assert compare(make_rows(shuffle_seed=1)) == compare(make_rows())


def test_executed_scores_match_independent_computation():
    rows = make_rows()
    out = compare(rows)
    for d, n in ((3, N3), (5, N5)):
        tasks = tasks_of(rows, d)
        rep = out["difficulties"][f"d{d}"]
        for arm in ARMS:
            ex = [t["outcomes"][chosen(t, arm)] for t in tasks]
            tab = rep["arms"][arm]
            assert tab["n"] == n
            assert tab["score_mean"] == pytest.approx(sum(o["score"] for o in ex) / n)
            assert tab["score_total"] == pytest.approx(sum(o["score"] for o in ex))
            assert tab["profit_total"] == sum(o["profit"] for o in ex)
            assert tab["profit_mean"] == pytest.approx(sum(o["profit"] for o in ex) / n)
            assert tab["successes"] == sum(o["success"] for o in ex)
            best = [max(o["score"] for o in t["outcomes"]) for t in tasks]
            assert tab["oracle_best"] == sum(o["score"] == b for o, b in zip(ex, best, strict=True))
            assert tab["oracle_gap_mean"] == pytest.approx(sum(best) / n - sum(o["score"] for o in ex) / n)
        for name, (a, b) in CONTRASTS.items():
            c = rep["contrasts"][name]
            ea = [t["outcomes"][chosen(t, a)] for t in tasks]
            eb = [t["outcomes"][chosen(t, b)] for t in tasks]
            assert (c["a"], c["b"], c["n"]) == (a, b, n)
            assert c["score"]["wins"] == sum(x["score"] > y["score"] for x, y in zip(ea, eb, strict=True))
            assert c["score"]["losses"] == sum(x["score"] < y["score"] for x, y in zip(ea, eb, strict=True))
            assert c["score"]["ties"] == sum(x["score"] == y["score"] for x, y in zip(ea, eb, strict=True))
            assert c["score"]["wins"] + c["score"]["losses"] + c["score"]["ties"] == n
            assert c["score"]["mean_diff"] == pytest.approx(
                sum(x["score"] - y["score"] for x, y in zip(ea, eb, strict=True)) / n
            )
            assert c["actions_changed"] == sum(chosen(t, a) != chosen(t, b) for t in tasks)
            assert c["profit"]["total_diff"] == sum(x["profit"] - y["profit"] for x, y in zip(ea, eb, strict=True))
            assert c["profit"]["higher"] + c["profit"]["lower"] + c["profit"]["equal"] == n
            ga = sum(x["success"] and not y["success"] for x, y in zip(ea, eb, strict=True))
            la = sum(y["success"] and not x["success"] for x, y in zip(ea, eb, strict=True))
            assert (c["success"]["gained"], c["success"]["lost"]) == (ga, la)
            assert c["success"]["net"] == c["success"]["a"] - c["success"]["b"] == ga - la
            room = [max(o["score"] for o in t["outcomes"]) - y["score"] for t, y in zip(tasks, eb, strict=True)]
            ai = c["available_improvement"]
            assert ai["reference"] == b
            assert ai["mean"] == pytest.approx(sum(room) / n)
            assert ai["tasks_with_headroom"] == sum(r > 0 for r in room)


def test_known_primary_numbers():
    """context vs crop on the fabricated d5 rows, by hand: crop always takes crop 0."""
    out = compare(make_rows())
    c = out["difficulties"]["d5"]["contrasts"]["context_minus_crop"]
    # even i: context takes the winner w = i % 3; crop takes crop 0 (score 0.1 unless w == 0, then 1.0)
    gain = 0.0
    better = worse = 0
    for i in range(N5):
        w = i % 3
        ctx = 1.0 if i % 2 == 0 else (1.0 if w == 0 else 0.1)
        crop = 1.0 if w == 0 else 0.1
        gain += ctx - crop
        better += ctx > crop
        worse += ctx < crop
    assert c["score"]["mean_diff"] == pytest.approx(gain / N5)
    assert (c["score"]["wins"], c["score"]["losses"]) == (better, worse) == (better, 0)
    lo, hi = c["score"]["ci95"]
    assert lo > 0 and lo < c["score"]["mean_diff"] < hi
    assert out["primary"] == {
        "name": "d5_context_minus_crop_score",
        "mean_diff": c["score"]["mean_diff"],
        "ci95": c["score"]["ci95"],
        "n": N5,
        "verdict": "supports",
    }
    # rate always takes crop 2 (score 1.0 if w == 2 else 0.3); context is 1.0 on even i, else 1.0 if w == 0 else 0.1
    r = out["difficulties"]["d5"]["contrasts"]["context_minus_rate"]
    win = sum(1 for i in range(N5) if (i % 2 == 0 and i % 3 != 2) or (i % 2 == 1 and i % 3 == 0))
    lose = sum(1 for i in range(N5) if i % 2 == 1 and i % 3 != 0)
    assert (r["score"]["wins"], r["score"]["losses"]) == (win, lose)


def test_oracle_table_and_available_improvement():
    out = compare(make_rows())
    rep = out["difficulties"]["d5"]
    o = rep["oracle"]
    assert o["score_mean"] == 1.0 and o["score_total"] == N5 and o["successes"] == N5
    assert o["tasks_with_choice"] == N5 and o["tasks_with_headroom"] == N5 and o["deployable"] is False
    assert o["profit_total"] == sum(100 + 10 * (i % 3) + i for i in range(N5))
    assert rep["arms"]["crop"]["oracle_best"] == len([i for i in range(N5) if i % 3 == 0])
    c = rep["contrasts"]["context_minus_crop"]
    ai = c["available_improvement"]
    assert ai["mean"] == pytest.approx(1.0 - rep["arms"]["crop"]["score_mean"])
    assert ai["fraction_realized"] == pytest.approx(c["score"]["mean_diff"] / ai["mean"])


def test_fraction_realized_is_none_without_headroom():
    rows = make_rows()
    for r in rows:
        r["scores"]["crop"] = onehot(3, r["outcomes"].index(max(r["outcomes"], key=lambda o: o["score"])))
    out = compare(rows)
    ai = out["difficulties"]["d5"]["contrasts"]["context_minus_crop"]["available_improvement"]
    assert ai["mean"] == 0.0 and ai["tasks_with_headroom"] == 0 and ai["fraction_realized"] is None
    assert out["difficulties"]["d5"]["arms"]["crop"]["oracle_best"] == N5


def test_ties_choose_first_alphabetic_crop_and_oracle_allows_ties():
    rows = make_rows()
    # d5 task 0: two crops tie for the best outcome; late's scores are all tied and choose the first crop
    r0 = tasks_of(rows, 5)[0]
    r0["outcomes"][0]["score"] = 1.0  # apple (1.0) is already the winner here; make beet tie it
    r0["outcomes"][1]["score"] = 1.0
    r0["scores"]["crop"] = [0.0, 1.0, 0.0]  # beet
    r0["scores"]["late"] = [0.3, 0.3, 0.3]
    out = compare(rows)
    rep = out["difficulties"]["d5"]
    # oracle score is 1.0 in both; both arms hit the best outcome on this task (ties allowed)
    assert chosen(r0, "late") == 0 and chosen(r0, "crop") == 1
    crop_best = sum(
        max(o["score"] for o in t["outcomes"]) == t["outcomes"][chosen(t, "crop")]["score"] for t in tasks_of(rows, 5)
    )
    assert rep["arms"]["crop"]["oracle_best"] == crop_best
    # crop picks beet on task 0, which ties the best, so it joins the tasks (i % 3 == 0) where crop 0 is best
    assert crop_best == len([i for i in range(N5) if i % 3 == 0])
    # a task where arm picks a different crop with the exact same executed score is a tie, not a change in score
    c = rep["contrasts"]["context_minus_crop"]
    assert c["actions_changed"] == sum(chosen(t, "context") != chosen(t, "crop") for t in tasks_of(rows, 5))


def test_ties_in_outcome_score_give_score_tie_but_changed_action():
    rows = make_rows()
    t = tasks_of(rows, 5)[1]  # i = 1: winner beet, context takes crop 0, crop takes crop 0 -> same action
    t["scores"]["context"] = [0.0, 0.0, 1.0]  # now context takes corn; make corn tie crop 0's executed score
    t["outcomes"][2]["score"] = t["outcomes"][0]["score"]
    c = compare(rows)["difficulties"]["d5"]["contrasts"]["context_minus_crop"]
    base = compare(make_rows())["difficulties"]["d5"]["contrasts"]["context_minus_crop"]
    assert c["actions_changed"] == base["actions_changed"] + 1
    assert c["score"]["ties"] == base["score"]["ties"]  # changed action, same score: still a tie


def test_bootstrap_matches_independent_computation():
    rows = make_rows()
    out = compare(rows)
    for d, n in ((3, N3), (5, N5)):
        tasks = tasks_of(rows, d)
        rng = np.random.default_rng(0)
        idx = rng.integers(0, n, (10_000, n))
        for name in ("context_minus_crop", "mlp_context_minus_context", "context_minus_rate"):
            a, b = CONTRASTS[name]
            diff = np.array(
                [t["outcomes"][chosen(t, a)]["score"] - t["outcomes"][chosen(t, b)]["score"] for t in tasks]
            )
            lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
            got = out["difficulties"][f"d{d}"]["contrasts"][name]["score"]["ci95"]
            assert got == [float(lo), float(hi)]
            pd = np.array(
                [t["outcomes"][chosen(t, a)]["profit"] - t["outcomes"][chosen(t, b)]["profit"] for t in tasks],
                dtype=float,
            )
            lo, hi = np.percentile(pd[idx].mean(axis=1), [2.5, 97.5])
            assert out["difficulties"][f"d{d}"]["contrasts"][name]["profit"]["ci95"] == [float(lo), float(hi)]


def test_rng_is_restarted_per_difficulty_and_difficulties_are_independent():
    base = compare(make_rows())
    rows = make_rows()
    for r in rows:
        if r["difficulty"] == 5:
            for o in r["outcomes"]:
                o["score"] += 1.0  # shift only d5 outcomes; d3 must not move
    new = compare(rows)
    assert new["difficulties"]["d3"] == base["difficulties"]["d3"]
    assert new["difficulties"]["d5"] != base["difficulties"]["d5"]
    # d3 interval is exactly the one from a fresh generator, not a continuation of any stream
    assert (
        new["difficulties"]["d3"]["contrasts"]["context_minus_crop"]["score"]["ci95"]
        == base["difficulties"]["d3"]["contrasts"]["context_minus_crop"]["score"]["ci95"]
    )


@pytest.mark.parametrize(
    ("ci", "verdict"),
    [
        ([0.01, 0.2], "supports"),
        ([-0.2, -0.01], "contrary"),
        ([-0.1, 0.1], "inconclusive"),
        ([0.0, 0.1], "inconclusive"),
    ],
)
def test_verdict_rule(ci, verdict):
    assert stats._verdict(ci) == verdict


def test_primary_verdict_contrary():
    rows = make_rows()
    for r in tasks_of(rows, 5):
        r["scores"]["context"] = r["scores"]["inverted"]  # picks the lowest-scoring crop
        r["scores"]["crop"] = onehot(3, r["outcomes"].index(max(r["outcomes"], key=lambda o: o["score"])))
    out = compare(rows)
    assert out["primary"]["verdict"] == "contrary"
    assert out["primary"]["ci95"][1] < 0


# ---------------------------------------------------------------------------------------------- reversals


def reversal_rows(shuffle=False):
    """Two-crop d5 states with hand-set winners. Winner 'a' = apple, 'b' = beet; None = tie.

    sorted ids: t01 a, t02 b, t03 a, t04 b, t05 a (unmatched), t06 tie (excluded).
    """
    spec = {"t01": "a", "t02": "b", "t03": "a", "t04": "b", "t05": "a", "t06": None}
    picks = {  # arm -> pick per state, a/b
        "context": {"t01": "a", "t02": "b", "t03": "a", "t04": "b", "t05": "a", "t06": "a"},  # always right
        "crop": dict.fromkeys(spec, "a"),  # same pick everywhere
        "inverted": {"t01": "b", "t02": "a", "t03": "b", "t04": "a", "t05": "b", "t06": "b"},  # always wrong
        "rate": {"t01": "a", "t02": "b", "t03": "a", "t04": "a", "t05": "a", "t06": "a"},
    }
    rows = []
    for rid, w in spec.items():
        sc = [0.5, 0.5] if w is None else ([1.0, 0.0] if w == "a" else [0.0, 1.0])
        arm_scores = {arm: ([1.0, 0.0] if p[rid] == "a" else [0.0, 1.0]) for arm, p in picks.items()}
        rows.append(row(rid, 5, ["apple", "beet"], sc, arm_scores))
    rows = pad(rows)
    if shuffle:
        random.Random(3).shuffle(rows)
    return rows


def test_reversals_hand_computed():
    rev = compare(reversal_rows())["difficulties"]["d5"]["reversals"]
    assert rev["pair_types"] == 1 and rev["matched_pairs"] == 2
    (p,) = rev["pairs"]
    assert p["pair"] == ["apple", "beet"]
    assert (p["states_first_wins"], p["states_second_wins"], p["matched"]) == (3, 2, 2)
    # matches: (t01, t02) and (t03, t04); t05 is unused; t06 (tie) is excluded
    assert p["arms"]["context"] == {"both_right": 2, "switched": 2, "same": 0}
    assert p["arms"]["crop"] == {"both_right": 0, "switched": 0, "same": 2}
    assert p["arms"]["inverted"] == {"both_right": 0, "switched": 2, "same": 0}  # always wrong, but switched
    assert p["arms"]["rate"] == {"both_right": 1, "switched": 1, "same": 1}
    # arms left at the default (crop 0 = apple) never switch
    assert p["arms"]["late"] == {"both_right": 0, "switched": 0, "same": 2}
    assert rev["arms"]["context"] == p["arms"]["context"]
    for arm in ARMS:
        a = p["arms"][arm]
        assert a["switched"] + a["same"] == p["matched"] and a["both_right"] <= a["switched"]
    # d3 has only single-crop states: no pairs
    assert compare(reversal_rows())["difficulties"]["d3"]["reversals"]["pair_types"] == 0


def test_reversals_ignore_row_order_and_ties_choose_first_alphabetic():
    a = compare(reversal_rows())["difficulties"]["d5"]["reversals"]
    assert compare(reversal_rows(shuffle=True))["difficulties"]["d5"]["reversals"] == a
    rows = reversal_rows()
    for r in rows:
        if r["id"] in ("t01", "t02", "t03", "t04"):
            r["scores"]["raw"] = [0.4, 0.4]  # tie: first alphabetic crop (apple) in every state
    got = compare(rows)["difficulties"]["d5"]["reversals"]["pairs"][0]["arms"]["raw"]
    assert got == {"both_right": 0, "switched": 0, "same": 2}


def test_reversals_matching_uses_sorted_id_and_is_not_reused_within_pair():
    # ids sorted lexicographically: 'a10' < 'a2'. Four 'a' winners and two 'b' winners -> two matches only.
    ids_a = ["a2", "a10", "a1", "a3"]
    ids_b = ["b2", "b1"]
    rows = []
    for rid in ids_a:
        rows.append(row(rid, 5, ["apple", "beet"], [1.0, 0.0], {"context": [1.0, 0.0]}))
    for rid in ids_b:
        rows.append(row(rid, 5, ["apple", "beet"], [0.0, 1.0], {"context": [0.0, 1.0]}))
    rev = compare(pad(rows))["difficulties"]["d5"]["reversals"]
    assert rev["matched_pairs"] == 2
    assert rev["pairs"][0]["arms"]["context"] == {"both_right": 2, "switched": 2, "same": 0}
    # a state with a different arm pick only in an unmatched 'a' state must not change anything
    rows2 = copy.deepcopy(rows)
    for r in rows2:
        if r["id"] == "a3":  # last by sorted id among a-winners: unmatched
            r["scores"]["context"] = [0.0, 1.0]
    assert compare(pad(rows2))["difficulties"]["d5"]["reversals"] == rev
    # but a matched one (a1 is the first sorted) does
    rows3 = copy.deepcopy(rows)
    for r in rows3:
        if r["id"] == "a1":
            r["scores"]["context"] = [0.0, 1.0]
    changed = compare(pad(rows3))["difficulties"]["d5"]["reversals"]["pairs"][0]["arms"]["context"]
    assert changed == {"both_right": 1, "switched": 1, "same": 1}


def test_reversals_three_crops_overlap_and_denominators():
    # one three-crop state yields up to three crop pairs; each pair type keeps its own matches
    rows = [
        row("s1", 5, CROPS, [3.0, 2.0, 1.0], {"context": [3.0, 2.0, 1.0]}),  # apple>beet>corn
        row("s2", 5, CROPS, [1.0, 2.0, 3.0], {"context": [1.0, 2.0, 3.0]}),  # corn>beet>apple
    ]
    rev = compare(pad(rows))["difficulties"]["d5"]["reversals"]
    names = [tuple(p["pair"]) for p in rev["pairs"]]
    # beet is middle in both: apple/beet and beet/corn have opposite winners too? s1: apple>beet, s2: beet>apple
    assert names == [("apple", "beet"), ("apple", "corn"), ("beet", "corn")]
    assert rev["pair_types"] == 3 and rev["matched_pairs"] == 3  # the same two states are reused across pair types
    for p in rev["pairs"]:
        assert p["matched"] == 1
        assert p["arms"]["context"] == {"both_right": 1, "switched": 1, "same": 0}
    assert rev["arms"]["context"] == {"both_right": 3, "switched": 3, "same": 0}


# ---------------------------------------------------------------------------------------------- gates


def break_rows(mutate):
    rows = make_rows()
    mutate(rows)
    return rows


def expect_gate(rows, fragment):
    with pytest.raises(GateError) as info:
        compare(rows)
    assert any(fragment in f for f in info.value.failures), info.value.failures
    return info.value.failures


BAD_CASES = {
    "nan_arm_score": (lambda rows: rows[0]["scores"]["context"].__setitem__(0, float("nan")), "non-finite"),
    "inf_arm_score": (lambda rows: rows[0]["scores"]["raw"].__setitem__(1, float("inf")), "non-finite"),
    "neg_inf_arm_score": (lambda rows: rows[0]["scores"]["raw"].__setitem__(1, float("-inf")), "non-finite"),
    "bool_arm_score": (lambda rows: rows[0]["scores"]["raw"].__setitem__(1, True), "non-finite or non-numeric"),
    "str_arm_score": (lambda rows: rows[0]["scores"]["raw"].__setitem__(1, "1.0"), "non-finite or non-numeric"),
    "nan_outcome_score": (lambda rows: rows[0]["outcomes"][0].__setitem__("score", float("nan")), "score"),
    "inf_outcome_score": (lambda rows: rows[0]["outcomes"][0].__setitem__("score", float("inf")), "score"),
    "bool_outcome_score": (lambda rows: rows[0]["outcomes"][0].__setitem__("score", True), "score"),
    "float_profit": (lambda rows: rows[0]["outcomes"][0].__setitem__("profit", 1.5), "profit"),
    "bool_profit": (lambda rows: rows[0]["outcomes"][0].__setitem__("profit", True), "profit"),
    "int_success": (lambda rows: rows[0]["outcomes"][0].__setitem__("success", 1), "success"),
    "bad_status": (lambda rows: rows[0]["outcomes"][1].__setitem__("status", "failed"), "status"),
    "missing_status": (lambda rows: rows[0]["outcomes"][1].pop("status"), "fields"),
    "extra_outcome_field": (lambda rows: rows[0]["outcomes"][1].__setitem__("plan", "x"), "fields"),
    "short_outcomes": (lambda rows: rows[0]["outcomes"].pop(), "outcomes is not a list of 3"),
    "long_arm_list": (lambda rows: rows[0]["scores"]["early"].append(0.0), "arm early"),
    "short_arm_list": (lambda rows: rows[0]["scores"]["early"].pop(), "arm early"),
    "empty_arm_list": (lambda rows: rows[0]["scores"].__setitem__("early", []), "arm early"),
    "tuple_arm_list": (lambda rows: rows[0]["scores"].__setitem__("early", (1.0, 0.0, 0.0)), "arm early"),
    "missing_arm": (lambda rows: rows[0]["scores"].pop("mlp_raw"), "scores arms"),
    "extra_arm": (lambda rows: rows[0]["scores"].__setitem__("oracle", [0.0] * 3), "scores arms"),
    "unsorted_crops": (lambda rows: rows[0].__setitem__("crops", ["beet", "apple", "corn"]), "sorted and unique"),
    "duplicate_crops": (lambda rows: rows[0].__setitem__("crops", ["apple", "apple", "corn"]), "sorted and unique"),
    "empty_crops": (lambda rows: rows[0].__setitem__("crops", []), "crops"),
    "non_str_crop": (lambda rows: rows[0].__setitem__("crops", ["apple", "beet", 3]), "crops"),
    "tuple_crops": (lambda rows: rows[0].__setitem__("crops", ("apple", "beet", "corn")), "crops"),
    "duplicate_id": (lambda rows: rows[1].__setitem__("id", rows[0]["id"]), "duplicate id"),
    "empty_id": (lambda rows: rows[0].__setitem__("id", ""), "id"),
    "int_id": (lambda rows: rows[0].__setitem__("id", 7), "id"),
    "difficulty_4": (lambda rows: rows[0].__setitem__("difficulty", 4), "difficulty"),
    "difficulty_float": (lambda rows: rows[0].__setitem__("difficulty", 3.0), "difficulty"),
    "difficulty_bool": (lambda rows: rows[0].__setitem__("difficulty", True), "difficulty"),
    "extra_row_field": (lambda rows: rows[0].__setitem__("arms", {}), "fields"),
    "missing_row_field": (lambda rows: rows[0].pop("crops"), "fields"),
    "row_not_dict": (lambda rows: rows.__setitem__(0, [1, 2]), "not a dict"),
    "missing_d3_row": (lambda rows: rows.pop(0), "coverage: 63 rows of difficulty 3"),
    "extra_d5_row": (lambda rows: rows.append(filler("extra", 5)), "coverage: 129 rows of difficulty 5"),
    "d3_row_relabeled_d5": (lambda rows: rows[0].__setitem__("difficulty", 5), "coverage"),
}


@pytest.mark.parametrize("case", sorted(BAD_CASES))
def test_bad_rows_raise_gate_error(case):
    mutate, fragment = BAD_CASES[case]
    expect_gate(break_rows(mutate), fragment)


def test_rows_not_a_list():
    with pytest.raises(GateError):
        compare({"a": 1})
    with pytest.raises(GateError):
        compare(None)


def test_gate_lists_every_failure_and_caps_them():
    rows = make_rows()
    rows[0]["scores"]["context"][0] = float("nan")
    rows[1]["outcomes"][0]["status"] = "timeout"
    rows[2]["crops"] = ["beet", "apple", "corn"]
    fails = expect_gate(rows, "non-finite")
    assert any("status" in f for f in fails) and any("sorted and unique" in f for f in fails)
    many = make_rows()
    for r in many:
        r["outcomes"][0]["status"] = "bad"
    with pytest.raises(GateError) as info:
        compare(many)
    assert len(info.value.failures) == stats._MAX_FAILURES + 1
    assert info.value.failures[-1].startswith("... and ")


def test_valid_minimal_shapes_pass():
    """Single-crop tasks and numpy scalar numbers are legal inputs."""
    rows = pad([])
    rows[0]["scores"]["rate"] = [np.float64(0.25)]
    rows[0]["outcomes"][0]["score"] = np.float32(0.5)
    rows[0]["outcomes"][0]["profit"] = np.int64(3)
    rows[0]["difficulty"] = np.int64(3)
    out = compare(rows)
    assert json.loads(json.dumps(out)) == out
    assert out["primary"]["mean_diff"] == 0.0 and out["primary"]["verdict"] == "inconclusive"
