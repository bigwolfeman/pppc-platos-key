"""Gates and numbers of the field-view scorer, on fabricated rows only."""

import copy
import json
import math

import numpy as np
import pytest

from lab.field_views import score
from lab.field_views.score import ARMS, GateError, compare

BANK_N = {"bank2": 387, "bank3": 551}
N_WIN = {"bank2": 5, "bank3": 6}
FORMS = ("single", "legs", "lines")


def make_rows(pick_fn=None, reward_fn=None):
    """Fabricated rows with the sealed coverage.

    Default: reward [1, 0] on bank (candidate 0 right), farm reward [1.0, 0.0]; every arm picks 0.
    ``pick_fn(arm, row, i)`` returns 0/1 for a row; ``reward_fn(row, i)`` returns the bank reward pair.
    """
    rows = []
    for stream, total in BANK_N.items():
        for i in range(total):
            win = str(i % N_WIN[stream])
            rows.append(
                {
                    "id": f"{stream}-{i}",
                    "stream": stream,
                    "t": i,
                    "reward": [1, 0],
                    "baseline": 0,
                    "group": win,
                    "category": "fully_specified" if i % 4 == 3 else "hidden",
                    "form": FORMS[i % 3],
                    "pred": dict.fromkeys(ARMS, 0),
                    "distinct": True,
                }
            )
    for group in ("d3", "d5"):
        for i in range(20):
            rows.append(
                {
                    "id": f"farm-{group}-{i}",
                    "stream": "farm",
                    "t": i,
                    "reward": [1.0, 0.0],
                    "baseline": 0,
                    "group": group,
                    "category": "farm",
                    "form": "plan",
                    "pred": dict.fromkeys(ARMS, 0),
                    "distinct": True,
                    "success": [True, False],
                    "profit": [10.0, 4.0],
                }
            )
    for i, row in enumerate(rows):
        if reward_fn:
            row["reward"] = reward_fn(row, i)
        if pick_fn:
            for arm in ARMS:
                row["pred"][arm] = pick_fn(arm, row, i)
    return rows


def failures(rows):
    with pytest.raises(GateError) as exc:
        compare(rows)
    return " | ".join(exc.value.failures)


def test_clean_rows_are_json_and_deterministic():
    rows = make_rows()
    out = compare(rows)
    text = json.dumps(out, allow_nan=False)
    assert out["schema"] == score.SCHEMA
    assert out["coverage"] == {"bank2": 387, "bank3": 551, "farm_d3": 20, "farm_d5": 20}
    assert text == json.dumps(compare(copy.deepcopy(rows)), allow_nan=False)
    assert text == json.dumps(compare(list(reversed(rows))), allow_nan=False)
    assert set(out["partitions"]) == set(score.PARTITIONS)
    assert out["arms"] == list(ARMS) + ["baseline", "rival", "oracle"]


def test_all_right_native_counts():
    out = compare(make_rows())
    cell = out["partitions"]["stream"]["bank2"]
    assert cell["n"] == 387 and cell["n_distinct"] == 387 and cell["n_unequal"] == 387
    nat = cell["arms"]["native"]
    assert nat["k"] == 387 and nat["mean_reward"] == 1.0 and nat["selected_higher"] == 387
    assert nat["flips"] == 0 and nat["fixes"] == 0 and nat["breaks"] == 0
    rival = cell["arms"]["rival"]
    assert rival["k"] == 0 and rival["selected_higher"] == 0
    assert cell["arms"]["oracle"]["k"] == 387
    assert out["partitions"]["window"]["bank3|5"]["n"] == 91
    assert out["partitions"]["window"]["bank2|4"]["n"] == 77
    farm = out["partitions"]["stream"]["farm"]
    assert farm["k_kind"] == "official_success" and cell["k_kind"] == "binary_reward"
    assert farm["arms"]["native"]["k"] == 40
    assert farm["arms"]["native"]["mean_profit"] == 10.0
    assert farm["arms"]["rival"]["mean_profit"] == 4.0
    assert cell["arms"]["native"]["mean_profit"] is None


def test_partition_sizes_add_up():
    out = compare(make_rows())
    for name, cells in out["partitions"].items():
        for stream in ("bank2", "bank3", "farm"):
            total = sum(c["n"] for k, c in cells.items() if k.split("|")[0] == stream)
            assert total == {"bank2": 387, "bank3": 551, "farm": 40}[stream], name
    assert out["partitions"]["category"]["bank2|fully_specified"]["n"] == 96
    assert out["partitions"]["form"]["farm|plan"]["n"] == 40


def test_fixes_breaks_flips_and_selected_higher():
    # four_one picks the wrong candidate on rows with i % 5 == 0 (breaks vs native), nothing else differs.
    # native picks wrong on rows with i % 7 == 0; four_one is right there unless it is also broken (fix).
    def pick(arm, row, i):
        if arm == "native":
            return 1 if i % 7 == 0 else 0
        if arm == "four_one":
            return 1 if i % 5 == 0 else 0
        return 0

    rows = make_rows(pick)
    out = compare(rows)
    cell = out["partitions"]["stream"]["bank2"]
    idx = range(387)
    fix = sum(1 for i in idx if i % 7 == 0 and i % 5 != 0)
    brk = sum(1 for i in idx if i % 5 == 0 and i % 7 != 0)
    flips = sum(1 for i in idx if (i % 7 == 0) != (i % 5 == 0))
    arm = cell["arms"]["four_one"]
    assert (arm["fixes"], arm["breaks"], arm["flips"], arm["neutral"]) == (fix, brk, flips, 0)
    assert arm["k"] == 387 - sum(1 for i in idx if i % 5 == 0)
    assert arm["selected_higher"] == arm["k"]
    assert cell["arms"]["native"]["k"] == 387 - sum(1 for i in idx if i % 7 == 0)


def test_identical_actions_are_not_flips_and_tie_in_contrasts():
    def reward(row, i):
        return [1, 1] if i % 2 == 0 else [1, 0]

    def pick(arm, row, i):
        return 1 if arm == "four_one" else 0

    rows = make_rows(pick, reward)
    for i, row in enumerate(rows):
        if row["stream"] != "farm" and i % 2 == 0:
            row["distinct"] = False
    out = compare(rows)
    cell = out["partitions"]["stream"]["bank2"]
    n_distinct = sum(1 for r in rows if r["stream"] == "bank2" and r["distinct"])
    n_unequal = sum(1 for r in rows if r["stream"] == "bank2" and r["reward"][0] != r["reward"][1])
    assert cell["n_distinct"] == n_distinct == n_unequal == cell["n_unequal"]
    arm = cell["arms"]["four_one"]
    assert arm["flips"] == n_distinct and arm["breaks"] == n_distinct and arm["fixes"] == 0
    # ties: identical-action rows have equal value for both arms
    tasks = out["banking"]["hidden"]["contrasts"]["four_one_minus_native"]["tasks"]["bank2"]
    assert tasks["tie"] == sum(
        1 for r in rows if r["stream"] == "bank2" and r["category"] == "hidden" and not r["distinct"]
    )
    assert tasks["better"] == 0 and tasks["worse"] + tasks["tie"] == tasks["n"]


def test_primary_estimand_is_equal_tier_mean_of_ratio_of_sums():
    # one_one is right on hidden rows with i % 4 == 0 in bank2 and i % 3 == 0 in bank3; four_one is always right.
    def pick(arm, row, i):
        if arm != "one_one" or row["stream"] == "farm":
            return 0
        j = int(row["id"].split("-")[1])
        keep = j % 4 == 0 if row["stream"] == "bank2" else j % 3 == 0
        return 0 if keep else 1

    rows = make_rows(pick)
    out = compare(rows)
    rates = {}
    for stream, mod in (("bank2", 4), ("bank3", 3)):
        hid = [int(r["id"].split("-")[1]) for r in rows if r["stream"] == stream and r["category"] == "hidden"]
        rates[stream] = sum(1 for j in hid if j % mod == 0) / len(hid)
    arm = out["banking"]["hidden"]["arms"]["one_one"]
    assert arm["tiers"]["bank2"] == pytest.approx(rates["bank2"])
    assert arm["tiers"]["bank3"] == pytest.approx(rates["bank3"])
    assert arm["estimate"] == pytest.approx((rates["bank2"] + rates["bank3"]) / 2)
    lo, hi = arm["ci95"]
    assert 0 <= lo <= arm["estimate"] + 0.2 and arm["estimate"] - 0.2 <= hi <= 1
    prim = out["banking"]["hidden"]["contrasts"]["four_one_minus_one_one"]
    assert prim["primary"] is True
    assert not out["banking"]["fully_specified"]["contrasts"]["four_one_minus_one_one"]["primary"]
    assert prim["estimate"] == pytest.approx(1 - arm["estimate"])
    assert out["primary_contrasts"] == ["four_one_minus_one_one"]
    assert out["banking"]["fully_specified"]["contrasts"]["four_one_minus_one_one"]["estimate"] is not None
    # Fully Specified is a separate set of rows
    fs = out["banking"]["fully_specified"]["arms"]["one_one"]["tiers"]
    fs_rows = [
        int(r["id"].split("-")[1]) for r in rows if r["stream"] == "bank2" and r["category"] == "fully_specified"
    ]
    assert fs["bank2"] == pytest.approx(sum(1 for j in fs_rows if j % 4 == 0) / len(fs_rows))


def test_hidden_counts_better_worse_tie():
    out = compare(make_rows(lambda arm, row, i: 1 if arm == "one_one" else 0))
    tasks = out["banking"]["hidden"]["contrasts"]["four_one_minus_one_one"]["tasks"]
    hid2 = 387 - 96
    assert tasks["bank2"] == {"n": hid2, "better": hid2, "worse": 0, "tie": 0}
    assert tasks["all"]["n"] == tasks["bank2"]["n"] + tasks["bank3"]["n"]
    # constant effect: the interval collapses on the point estimate
    prim = out["banking"]["hidden"]["contrasts"]["four_one_minus_one_one"]
    assert prim["estimate"] == 1.0 and prim["ci95"] == [1.0, 1.0] and prim["draws_used"] == score.N_BOOT


def test_bank_bootstrap_matches_independent_loops(monkeypatch):
    monkeypatch.setattr(score, "N_BOOT", 40)

    def pick(arm, row, i):
        if arm != "one_one" or row["stream"] == "farm":
            return 0
        j = int(row["id"].split("-")[1])
        win = int(row["group"])
        return 0 if (j + win) % 3 == 0 else 1  # window-dependent success

    rows = make_rows(pick)
    out = compare(rows)
    got = out["banking"]["hidden"]["contrasts"]["four_one_minus_one_one"]
    rng = np.random.default_rng(0)
    idx = {"bank2": rng.integers(0, 5, size=(40, 5)), "bank3": rng.integers(0, 6, size=(40, 6))}
    per = {s: {} for s in idx}
    for r in rows:
        if r["stream"] in per and r["category"] == "hidden":
            n, d = per[r["stream"]].get(r["group"], (0, 0))
            right_a = 1  # four_one picks 0, reward [1, 0]
            right_b = 1 if r["pred"]["one_one"] == 0 else 0
            per[r["stream"]][r["group"]] = (n + right_a - right_b, d + 1)
    draws = []
    for b in range(40):
        rates = []
        for s in ("bank2", "bank3"):
            sel = [per[s][str(w)] for w in idx[s][b]]
            rates.append(sum(x[0] for x in sel) / sum(x[1] for x in sel))
        draws.append(sum(rates) / 2)
    want = [float(x) for x in np.percentile(draws, [2.5, 97.5])]
    assert got["ci95"] == pytest.approx(want)


def test_farm_primary_is_d5_raw_mean_with_task_bootstrap(monkeypatch):
    def reward(row, i):
        if row["stream"] != "farm":
            return [1, 0]
        return [0.5, -0.25] if row["group"] == "d5" else [2.0, 1.0]

    rows = make_rows(lambda arm, row, i: 1 if arm == "one_one" else 0, reward)
    out = compare(rows)
    d5 = out["farm"]["d5"]
    assert d5["arms"]["one_one"]["mean_reward"] == -0.25
    assert d5["arms"]["four_one"]["mean_reward"] == 0.5
    prim = d5["contrasts"]["four_one_minus_one_one"]
    assert prim["primary"] is True and out["farm"]["d3"]["contrasts"]["four_one_minus_one_one"]["primary"] is False
    assert prim["estimate"] == 0.75 and prim["ci95"] == [0.75, 0.75]
    assert prim["tasks"] == {"n": 20, "better": 20, "worse": 0, "tie": 0}
    assert prim["profit_delta"] == 6.0 and prim["success_k"] == {"a": 20, "b": 0}
    assert out["farm"]["d3"]["contrasts"]["four_one_minus_one_one"]["estimate"] == 1.0
    assert out["farm"]["d5"]["arms"]["oracle"]["mean_reward"] == 0.5


def test_farm_bootstrap_matches_independent_loops(monkeypatch):
    monkeypatch.setattr(score, "N_BOOT", 30)

    def reward(row, i):
        return [float(i % 5), 1.0] if row["stream"] == "farm" else [1, 0]

    rows = make_rows(lambda arm, row, i: 1 if arm == "swap" else 0, reward)
    out = compare(rows)
    got = out["farm"]["d5"]["contrasts"]["four_one_minus_swap"]
    tasks = sorted((r for r in rows if r["group"] == "d5"), key=lambda r: r["id"])
    diff = [r["reward"][0] - r["reward"][1] for r in tasks]
    idx = np.random.default_rng(0).integers(0, 20, size=(30, 20))
    draws = [sum(diff[j] for j in row) / 20 for row in idx]
    assert got["estimate"] == pytest.approx(sum(diff) / 20)
    assert got["ci95"] == pytest.approx([float(x) for x in np.percentile(draws, [2.5, 97.5])])


def test_every_requested_contrast_is_reported():
    out = compare(make_rows())
    want = {
        "four_one_minus_one_one", "one_four_minus_one_one", "four_four_minus_one_one",
        "four_four_minus_four_one", "exchange_minus_relist", "combined_minus_double_gain",
        "combined_minus_four_four", "combined_minus_vote", "four_one_minus_native",
        "four_one_minus_swap", "four_one_minus_baseline", "four_one_minus_lexical",
        "rank2_minus_four_one",
    }  # fmt: skip
    for block in (out["banking"]["hidden"], out["banking"]["fully_specified"], out["farm"]["d5"], out["farm"]["d3"]):
        assert set(block["contrasts"]) == want
    for name in want - set(score.PRIMARY):
        assert out["banking"]["hidden"]["contrasts"][name]["primary"] is False


def test_rival_is_the_other_fixed_strategy_not_the_other_of_native():
    # native picks 1, baseline is 0: rival = 1 - baseline = 1, the same as native's pick
    rows = make_rows(lambda arm, row, i: 1 if arm == "native" else 0)
    out = compare(rows)
    cell = out["partitions"]["stream"]["bank2"]["arms"]
    assert cell["native"]["k"] == 0 and cell["rival"]["k"] == 0
    assert cell["baseline"]["k"] == 387 and cell["baseline"]["k"] != cell["rival"]["k"]
    assert cell["rival"]["flips"] == 0 and cell["rival"]["selected_higher"] == 0
    for r in rows:
        r["baseline"] = 1
    cell = compare(rows)["partitions"]["stream"]["bank2"]["arms"]
    assert cell["baseline"]["k"] == 0 and cell["rival"]["k"] == 387


def test_baseline_and_rival_arms():
    rows = make_rows()
    for r in rows:
        if r["stream"] == "farm":
            r["baseline"] = 1
    out = compare(rows)
    farm = out["farm"]["d5"]
    assert farm["arms"]["baseline"]["mean_reward"] == 0.0
    assert farm["contrasts"]["four_one_minus_baseline"]["estimate"] == 1.0
    assert out["partitions"]["stream"]["farm"]["arms"]["baseline"]["mean_profit"] == 4.0


# gates ----------------------------------------------------------------------------------------------------


def test_gate_duplicate_id():
    rows = make_rows()
    rows[1]["id"] = rows[0]["id"]
    assert "duplicate id" in failures(rows)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_gate_nonfinite(bad):
    rows = make_rows()
    rows[-1]["reward"] = [bad, 0.0]
    assert "reward" in failures(rows)
    rows = make_rows()
    rows[-1]["profit"] = [1.0, bad]
    assert "profit" in failures(rows)


def test_gate_bank_reward_range_and_farm_may_be_negative():
    rows = make_rows()
    rows[0]["reward"] = [1.2, 0]
    assert "in [0, 1]" in failures(rows)
    rows = make_rows()
    rows[-1]["reward"] = [-3.0, 2.5]
    compare(rows)


def test_gate_privileged_or_missing_fields():
    rows = make_rows()
    rows[0]["gold"] = 0
    assert "extra ['gold']" in failures(rows)
    rows = make_rows()
    del rows[-1]["profit"]
    assert "missing ['profit']" in failures(rows)
    rows = make_rows()
    rows[0]["success"] = [True, False]
    assert "extra ['success']" in failures(rows)


def test_gate_bad_metadata():
    for field, value, text in [
        ("stream", "bank4", "bad stream"),
        ("group", "5", "bad group"),
        ("category", "farm", "bad category"),
        ("form", "plan", "bad form"),
        ("t", True, "t must be"),
        ("t", 1.5, "t must be"),
        ("baseline", 2, "baseline"),
        ("baseline", True, "baseline"),
        ("distinct", 1, "distinct must be a bool"),
    ]:
        rows = make_rows()
        rows[0][field] = value
        assert text in failures(rows), field
    rows = make_rows()
    rows[-1]["group"] = "0"
    assert "bad group" in failures(rows)
    rows = make_rows()
    rows[-1]["success"] = [1, 0]
    assert "success" in failures(rows)


def test_gate_pred_arms_and_values():
    rows = make_rows()
    del rows[0]["pred"]["lexical"]
    assert "exactly the arms" in failures(rows)
    rows = make_rows()
    rows[0]["pred"]["extra"] = 0
    assert "exactly the arms" in failures(rows)
    for bad in (2, True, 0.0, "0"):
        rows = make_rows()
        rows[0]["pred"]["native"] = bad
        assert "0 or 1" in failures(rows)


def test_gate_identical_actions_need_equal_outcomes():
    rows = make_rows()
    rows[0]["distinct"] = False  # reward [1, 0]
    assert "identical actions" in failures(rows)
    rows = make_rows()
    farm = rows[-1]
    farm.update(distinct=False, reward=[1.0, 1.0], profit=[3.0, 3.0], success=[True, False])
    assert "identical actions" in failures(rows)
    farm.update(success=[True, True])
    compare(rows)
    farm["profit"] = [3.0, 3.5]
    assert "identical actions" in failures(rows)


def test_gate_coverage_and_windows():
    rows = make_rows()
    assert "coverage ('farm', 'd5')" in failures(rows[:-1])
    assert "coverage bank2: 386" in failures([r for r in rows if r["id"] != "bank2-0"])
    rows = make_rows()
    rows.append({**copy.deepcopy(rows[0]), "id": "extra"})
    assert "coverage bank2: 388" in failures(rows)
    # no per-window balance is required: a window with no hidden rows is accepted; resamples that draw
    # no hidden row for a tier are left out and counted
    rows = make_rows()
    for r in rows:
        if r["stream"] == "bank3" and r["group"] == "2":
            r["category"] = "fully_specified"
    out = compare(rows)
    hid = out["banking"]["hidden"]["arms"]["native"]
    assert hid["estimate"] == 1.0 and hid["ci95"] == [1.0, 1.0] and hid["draws_used"] == score.N_BOOT
    # move a whole window into another one: count stays, window 4 of bank2 is missing
    rows = make_rows()
    for r in rows:
        if r["stream"] == "bank2" and r["group"] == "4":
            r["group"] = "3"
    assert "bank2 window 4 has no rows" in failures(rows)
    rows = make_rows()
    for r in rows:
        if r["stream"] == "bank2":
            r["category"] = "hidden"
    assert "bank2 has no fully_specified rows" in failures(rows)


def test_gate_failures_are_all_listed_and_nothing_partial():
    rows = make_rows()
    rows[0]["id"] = rows[1]["id"]
    rows[2]["reward"] = [math.nan, 0]
    msg = failures(rows)
    assert "duplicate id" in msg and "reward" in msg
    with pytest.raises(GateError):
        compare("not rows")
    with pytest.raises(GateError):
        compare([1, 2])


def test_numpy_scalars_are_accepted_and_output_is_python_types():
    rows = make_rows()
    rows[0]["t"] = np.int64(3)
    rows[0]["reward"] = [np.float64(1.0), np.float64(0.0)]
    rows[0]["pred"]["native"] = np.int64(0)
    json.dumps(compare(rows), allow_nan=False)
