"""Tests for lab.state_map.parser on invented prompts and states only (no benchmark, real case, model, network or GPU)."""

from __future__ import annotations

import numpy as np
import pytest

from lab.farm_search import engine
from lab.farm_voice import actor
from lab.state_map import parser

CATALOG = "(5, 4, 12), (10, 2, 25), (20, 3, 60)"
RAW = [10, 2, 25, 9, 100, 4, 30]


def _prompt(raw=RAW, catalog=CATALOG):
    return actor.prompt_for(raw, catalog)


def _with(old, new, raw=RAW, catalog=CATALOG):
    text = _prompt(raw, catalog)
    assert old in text
    return text.replace(old, new, 1)


def _task(catalog, *, plots=4, money=100, days=10):
    crops = {
        name: {
            "id": f"id-{name}",
            "name": f"Name {name}",
            "seed_price": s,
            "maturity_days": m,
            "yield_per_harvest": y,
            "fruit_price": p,
        }
        for name, (s, m, y, p) in catalog.items()
    }
    return {
        "task_id": "invented-task",
        "initial_money": money,
        "farmland_count": plots,
        "duration_days": days,
        "available_crops": sorted(crops),
        "crop_catalog": crops,
    }


def _legal_states(rng, n):
    """Invented legal raw states: seed >= 1, gross > seed, days <= remaining, free >= 1, cash >= seed."""
    out = []
    while len(out) < n:
        seed = int(rng.integers(1, 200))
        days = int(rng.integers(1, 12))
        gross = seed + int(rng.integers(1, 400))
        remaining = days + int(rng.integers(0, 24))
        free = int(rng.integers(1, 30))
        cash = seed + int(rng.integers(0, 5000))
        pending = int(rng.integers(0, 9000))
        out.append([seed, days, gross, remaining, cash, free, pending])
    return out


def _engine_row(raw):
    seed, days, gross, remaining, cash, free, pending = raw
    row = {"seed": seed, "days": days, "gross": gross, "yield": 1, "net": gross - seed}
    return engine._features([row], remaining, free, cash, pending)[0]


# --- parse ------------------------------------------------------------------------------------------------------


def test_parse_reads_the_seven_numbers_in_order_as_float64():
    out = parser.parse(_prompt())
    assert out.dtype == np.float64 and out.shape == (7,)
    assert out.tolist() == [10.0, 2.0, 25.0, 9.0, 100.0, 4.0, 30.0]


def test_parse_inverts_prompt_for_on_random_legal_states():
    for raw in _legal_states(np.random.default_rng(1), 200):
        catalog = ", ".join(f"({a}, {b}, {c})" for a, b, c in sorted({(raw[0], raw[1], raw[2]), (3, 1, 2)}))
        np.testing.assert_array_equal(parser.parse(_prompt(raw, catalog)), np.array(raw, dtype=np.float64))


def test_parse_reads_actor_build_prompts_and_ignores_extra_option_fields():
    task = _task({"apple": (10, 2, 1, 25), "berry": (20, 3, 1, 60), "cherry": (5, 4, 2, 12)})
    forks = actor.build(task, training=True)
    assert forks
    for fork in forks:
        for opt in fork["options"]:
            np.testing.assert_array_equal(parser.parse(opt["prompt"]), np.array(opt["raw"]))
            assert np.array_equal(parser.engineer(parser.parse(opt["prompt"])), np.array(opt["features"]))


def test_parse_accepts_large_exact_integers_and_zero_pending():
    raw = [3, 2, 2**53, 2**53, 2**53, 2**53, 0]
    text = _prompt(raw, "(3, 2, 9007199254740992)")
    np.testing.assert_array_equal(parser.parse(text), np.array(raw, dtype=np.float64))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t: t + "\n",
        lambda t: "\n" + t,
        lambda t: t.replace("\n", "\r\n"),
        lambda t: t.rsplit("\n", 1)[0],  # three lines
        lambda t: t + " ",
        lambda t: t + " 1",
        lambda t: t.replace("Crop:", "crop:"),
        lambda t: t.replace("Crop: ", "Crop:  "),
        lambda t: t.replace("Situation:", "Situation :"),
        lambda t: t.replace("Question:", "Q:"),
        lambda t: t.replace("planting the largest", "planting the smallest"),
        lambda t: t.replace("Assessment:", "Assessment: 5"),
        lambda t: t.replace("Assessment:", ""),
        lambda t: t.replace("per plot at harvest.", "per plot at harvest"),
        lambda t: t.replace("matures", "ripens"),
        lambda t: t.replace("best return rate", "best net per day"),
        lambda t: t.replace("every harvest is sold at once.", "every harvest is kept."),
        lambda t: t.replace("days remain after today", "day remains after today"),
        lambda t: t.replace("\nSituation:", " Situation:"),
        lambda t: t.replace("Crop: ", "Crop: extra "),
        lambda t: t.replace("(10, 2, 25), ", ""),  # the Crop triple is no longer in the catalog
        lambda t: t.replace("(5, 4, 12), (10, 2, 25)", "(10, 2, 25), (5, 4, 12)"),  # unsorted catalog
        lambda t: t.replace("(5, 4, 12), (10, 2, 25), (20, 3, 60)", ""),
        lambda t: t.replace("(5, 4, 12)", "(5, 4)"),
        lambda t: t.replace("(5, 4, 12)", "(5,4,12)"),
        lambda t: t.replace("(5, 4, 12)", "(5, 4, 12.5)"),
        lambda t: t.replace("(5, 4, 12)", "(0, 4, 12)"),
        lambda t: t.replace("(5, 4, 12)", "(5, 0, 12)"),
        lambda t: t.replace(": (5, 4, 12)", ": (5, 4, 12),"),
    ],
)
def test_parse_rejects_malformed_text(mutate):
    with pytest.raises(ValueError):
        parser.parse(mutate(_prompt()))


@pytest.mark.parametrize(
    "old,new",
    [
        ("seed cost 10 per plot", "seed cost 010 per plot"),
        ("seed cost 10 per plot", "seed cost +10 per plot"),
        ("seed cost 10 per plot", "seed cost -10 per plot"),
        ("seed cost 10 per plot", "seed cost 10.0 per plot"),
        ("seed cost 10 per plot", "seed cost 1e1 per plot"),
        ("seed cost 10 per plot", "seed cost 1,0 per plot"),
        ("seed cost 10 per plot", "seed cost ten per plot"),
        ("seed cost 10 per plot", "seed cost  per plot"),
        ("seed cost 10 per plot", "seed cost \u0661\u0660 per plot"),  # Arabic-Indic digits
        ("seed cost 10 per plot", "seed cost \uff11\uff10 per plot"),  # full-width digits
        ("cash is 100,", "cash is 1_00,"),
        ("cash is 100,", "cash is nan,"),
        ("cash is 100,", "cash is -1,"),
        ("4 plots are free", "4.0 plots are free"),
        ("4 plots are free", "4 plot is free"),
        ("sell for 30 in total", "sell for -30 in total"),
        ("sell for 30 in total", "sell for 030 in total"),
        ("9 days remain", "9.5 days remain"),
    ],
)
def test_parse_rejects_malformed_numbers(old, new):
    with pytest.raises(ValueError):
        parser.parse(_with(old, new))


@pytest.mark.parametrize(
    "raw",
    [
        [0, 2, 25, 9, 100, 4, 30],  # seed 0
        [10, 0, 25, 9, 100, 4, 30],  # maturity 0
        [10, 2, 10, 9, 100, 4, 30],  # net 0
        [10, 2, 5, 9, 100, 4, 30],  # net < 0
        [10, 2, 25, 1, 100, 4, 30],  # cannot ripen by the last day
        [10, 3, 25, 2, 100, 4, 30],
        [10, 2, 25, 9, 9, 4, 30],  # cannot buy one seed
        [10, 2, 25, 9, 0, 4, 30],
        [10, 2, 25, 9, 100, 0, 30],  # no free plot
        [10, 2, 25, 0, 100, 4, 30],  # nothing remains
        [0, 0, 0, 0, 0, 0, 0],  # the actor's dummy no-op prompt is not an engine state
        [10, 2, 25, 9, 100, 4, 2**53 + 1],
        [10, 2, 2**53 + 1, 9, 100, 4, 30],
        [10, 2, 25, 9, 2**53 + 1, 4, 30],
    ],
)
def test_parse_rejects_illegal_values(raw):
    catalog = ", ".join(f"({a}, {b}, {c})" for a, b, c in sorted({(max(raw[0], 1), max(raw[1], 1), raw[2])}))
    with pytest.raises(ValueError):
        parser.parse(_prompt(raw, catalog))


@pytest.mark.parametrize("bad", [None, 3, b"x", ["Crop"], np.array(["x"])])
def test_parse_rejects_non_text(bad):
    with pytest.raises(TypeError):
        parser.parse(bad)


def test_parse_rejects_empty_and_whitespace():
    for text in ("", " ", "\n\n\n", "Crop:\nSituation:\nQuestion:\nAssessment:"):
        with pytest.raises(ValueError):
            parser.parse(text)


# --- engineer ---------------------------------------------------------------------------------------------------


def test_engineer_matches_engine_features_bit_for_bit_on_random_legal_states():
    for raw in _legal_states(np.random.default_rng(7), 2000):
        got = parser.engineer(np.array(raw, dtype=np.float64))
        want = _engine_row(raw)
        assert got.dtype == np.float64 and got.shape == (17,)
        assert got.tobytes() == want.tobytes(), raw


def test_engineer_matches_engine_on_edge_states():
    edges = [
        [1, 1, 2, 1, 1, 1, 0],  # smallest legal state
        [7, 3, 8, 10, 7, 24, 5],  # one affordable seed, many plots
        [7, 3, 80, 10, 10_000, 1, 123456],  # cash far above one plot
        [13, 5, 40, 11, 99, 7, 0],  # remaining not a multiple of maturity
        [2**20, 7, 2**21, 25, 2**40, 2**10, 2**40],
        [3, 2, 2**53, 2**53, 2**53, 2**53, 2**53],  # large exact integers
    ]
    for raw in edges:
        got = parser.engineer(np.array(raw, dtype=np.float64))
        assert got.tobytes() == _engine_row(raw).tobytes(), raw


def test_engineer_accepts_integer_dtype_and_gives_the_same_result():
    a = parser.engineer(np.array(RAW, dtype=np.int64))
    b = parser.engineer(np.array(RAW, dtype=np.float64))
    assert a.tobytes() == b.tobytes()


def test_engineer_does_not_modify_its_input():
    raw = np.array(RAW, dtype=np.float64)
    before = raw.copy()
    parser.engineer(raw)
    np.testing.assert_array_equal(raw, before)


def test_engineer_matches_actor_build_features_on_an_invented_task():
    task = _task({"apple": (10, 2, 1, 25), "berry": (20, 3, 1, 60), "cherry": (5, 4, 2, 12)}, plots=6, money=140)
    _, _, path = engine.rollout(task, 1)
    checked = 0
    for fork in actor.build(task, training=True):
        for opt in fork["options"]:
            want = np.array(opt["features"], dtype=np.float64)
            assert parser.engineer(parser.parse(opt["prompt"])).tobytes() == want.tobytes()
            checked += 1
    assert checked >= 2 and path


@pytest.mark.parametrize(
    "raw,exc",
    [
        (np.array([10, 2, 25.5, 9, 100, 4, 30]), ValueError),  # not rounded
        (np.array([10, 2, 25, 9, 100, 4, 30.0000001]), ValueError),
        (np.array([10, 2, 25, 9, 100, 3.9999999999, 30]), ValueError),
        (np.array([10, 2, 25, np.nan, 100, 4, 30]), ValueError),
        (np.array([10, 2, np.inf, 9, 100, 4, 30]), ValueError),
        (np.array([10, 2, 25, 9, 100, 4, -30]), ValueError),
        (np.array([10, 2, 25, 9, 100, 4, 2.0**53 + 2]), ValueError),
        (np.array([10, 2, 25, 9, 100, 4]), ValueError),
        (np.array([10, 2, 25, 9, 100, 4, 30, 0]), ValueError),
        (np.array([RAW]), ValueError),
        (np.array(5.0), ValueError),
        (np.array([10, 2, 10, 9, 100, 4, 30]), ValueError),  # net 0
        (np.array([10, 2, 25, 9, 5, 4, 30]), ValueError),  # cash < seed
        (np.array([10, 2, 25, 1, 100, 4, 30]), ValueError),  # remaining < maturity
        (np.array([10, 2, 25, 9, 100, 0, 30]), ValueError),
        (np.array(RAW, dtype=bool), TypeError),
        (np.array(RAW, dtype=object), TypeError),
        (np.array([str(x) for x in RAW]), TypeError),
        (RAW, TypeError),
        (tuple(RAW), TypeError),
        (None, TypeError),
    ],
)
def test_engineer_rejects_bad_raw(raw, exc):
    with pytest.raises(exc):
        parser.engineer(raw)


# --- transplant -------------------------------------------------------------------------------------------------


def _decision(remaining, free, cash, pending):
    rows = [[10, 2, 25], [20, 3, 60]]
    return np.stack(
        [parser.engineer(np.array([s, d, g, remaining, cash, free, pending], dtype=np.float64)) for s, d, g in rows]
    )


def test_transplant_takes_left_actions_and_right_context_as_a_copy():
    left = _decision(9, 4, 100, 30)
    right = _decision(12, 7, 250, 0)
    out = parser.transplant(left, right)
    assert out.dtype == np.float64 and out.shape == (2, 17)
    np.testing.assert_array_equal(out[:, :7], left[:, :7])
    np.testing.assert_array_equal(out[:, 7:], right[:, 7:])
    assert not np.array_equal(out[:, 7:], left[:, 7:])
    # a transplant of a decision into itself is the identity
    np.testing.assert_array_equal(parser.transplant(left, left), left)
    # the result owns its memory
    out[:] = -1.0
    assert np.all(left != -1.0) and np.all(right != -1.0)
    assert not np.shares_memory(out, left) and not np.shares_memory(out, right)


def test_transplant_allows_differing_action_columns():
    left = _decision(9, 4, 100, 30)
    right = _decision(12, 7, 250, 5)
    right[:, :7] += 0.25  # separate estimates of the same actions
    right = right[::-1].copy()  # even a different row order is the caller's concern, not checked here
    out = parser.transplant(left, right)
    np.testing.assert_array_equal(out[:, :7], left[:, :7])
    np.testing.assert_array_equal(out[:, 7:], right[:, 7:])
    assert not np.array_equal(out[:, :7], right[:, :7])


def test_transplant_leaves_inputs_unchanged():
    left, right = _decision(9, 4, 100, 30), _decision(12, 7, 250, 0)
    lc, rc = left.copy(), right.copy()
    parser.transplant(left, right)
    np.testing.assert_array_equal(left, lc)
    np.testing.assert_array_equal(right, rc)


@pytest.mark.parametrize(
    "make",
    [
        lambda a: a[:1],
        lambda a: np.vstack([a, a]),
        lambda a: a[:, :16],
        lambda a: a[0],
        lambda a: a.astype(np.float32),
        lambda a: a.astype(np.int64),
        lambda a: np.where(np.arange(34).reshape(2, 17) == 12, np.nan, a),
        lambda a: np.where(np.arange(34).reshape(2, 17) == 12, np.inf, a),
        lambda a: a.tolist(),
        lambda a: None,
    ],
)
def test_transplant_rejects_bad_shapes_dtypes_and_nonfinite(make):
    good = _decision(9, 4, 100, 30)
    bad = make(good)
    with pytest.raises((ValueError, TypeError)):
        parser.transplant(bad, good)
    with pytest.raises((ValueError, TypeError)):
        parser.transplant(good, bad)
