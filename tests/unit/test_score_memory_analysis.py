"""Generated rows only: these exercise the analysis plumbing, never a scientific result."""

import copy
import json
import pathlib

import numpy as np
import pytest

from lab.score_memory import analysis
from lab.score_memory.analysis import (
    ARMS,
    PROTOCOL_EXPECTED,
    ScoreMemoryGateError,
    summarize,
    summarize_unlocked,
)

FORM_KIND = [("single", "txn"), ("single", "lim"), ("legs", "trf"), ("lines", "txn")]


def make_rows(layout, reward):
    """layout: {tier: [(category, window), ...]}; reward(tier, arm, idx, category, window) -> 0/1."""
    rows = []
    for tier, items in layout.items():
        for idx, (category, window) in enumerate(items):
            form, kind = FORM_KIND[idx % len(FORM_KIND)]
            for arm in ARMS:
                rows.append(
                    {
                        "tier": tier,
                        "arm": arm,
                        "id": f"t{tier}-{idx}",
                        "category": category,
                        "window": window,
                        "reward": reward(tier, arm, idx, category, window),
                        "form": form,
                        "kind": kind,
                    }
                )
    return rows


def tiny_layout(windows=2, per_cell=2):
    items = [(c, w) for w in range(windows) for c in analysis.CATEGORIES for _ in range(per_cell)]
    return {t: list(items) for t in analysis.TIERS}


def const(**by_arm):
    return lambda tier, arm, idx, c, w: by_arm.get(arm, 0)


def pattern(table):
    """table: {arm: callable(tier, idx, category, window) -> reward}; missing arms score 0."""
    return lambda tier, arm, idx, c, w: table[arm](tier, idx, c, w) if arm in table else 0


def fail_msg(rows, fn=summarize_unlocked):
    with pytest.raises(ScoreMemoryGateError) as e:
        fn(rows)
    return str(e.value)


# ---------------------------------------------------------------- schema and counts
def test_counts_hand_computed_and_json_ready():
    layout = {
        t: [("hidden", 0), ("hidden", 0), ("hidden", 1), ("fully_specified", 0), ("fully_specified", 1)]
        for t in analysis.TIERS
    }
    # docs: idx 0,3 right; rules: idx 0,1,2 right; others wrong
    table = {"docs": lambda t, i, c, w: int(i in (0, 3)), "rules": lambda t, i, c, w: int(i in (0, 1, 2))}
    out = summarize_unlocked(make_rows(layout, pattern(table)))
    assert json.loads(json.dumps(out)) == out
    assert out["locked"] is False and out["gates"]["protocol_sizes"] == "skipped"
    assert out["tests"]["1"] == {"all": 5, "hidden": 3, "fully_specified": 2, "windows": 2}
    docs = out["counts"]["1"]["docs"]
    assert docs["hidden"]["total"] == {"k": 1, "n": 3, "score": 1 / 3}
    assert docs["fully_specified"]["total"] == {"k": 1, "n": 2, "score": 0.5}
    assert docs["all"]["total"]["k"] == 2 and docs["all"]["total"]["n"] == 5
    assert docs["hidden"]["windows"]["0"] == {"k": 1, "n": 2, "score": 0.5}
    assert docs["hidden"]["windows"]["1"] == {"k": 0, "n": 1, "score": 0.0}
    assert out["counts"]["3"]["rules"]["hidden"]["total"]["k"] == 3
    # forms: idx 0 single/txn, 1 single/lim, 2 legs/trf, 3 lines/txn, 4 single/txn
    rules_forms = out["counts"]["2"]["rules"]["all"]["forms"]
    assert rules_forms["single"] == {"k": 2, "n": 3, "score": 2 / 3}
    assert rules_forms["legs"]["k"] == 1 and rules_forms["lines"] == {"k": 0, "n": 1, "score": 0.0}
    assert out["counts"]["2"]["rules"]["all"]["kinds"]["lim"] == {"k": 1, "n": 1, "score": 1.0}
    # window/form/category totals each partition the cell
    for t in out["counts"].values():
        for cell in t.values():
            for cat in ("all", "hidden", "fully_specified"):
                b = cell[cat]
                n = b["total"]["n"]
                assert sum(v["n"] for v in b["windows"].values()) == n
                assert sum(v["n"] for v in b["forms"].values()) == n
                assert sum(v["n"] for v in b["kinds"].values()) == n


def test_gains_losses_vs_docs_per_tier():
    layout = {
        t: [("hidden", 0), ("hidden", 0), ("hidden", 1), ("hidden", 1), ("fully_specified", 1)] for t in analysis.TIERS
    }
    table = {
        "docs": lambda t, i, c, w: int(i in (0, 1, 4)),  # right on 0,1,4
        "rules": lambda t, i, c, w: int(i in (1, 2, 3)),  # fixes 2,3; breaks 0 and 4
    }
    out = summarize_unlocked(make_rows(layout, pattern(table)))
    hid = out["vs_docs"]["1"]["rules"]["hidden"]
    assert {k: hid["total"][k] for k in ("n", "gains", "losses", "net", "both_right", "both_wrong")} == {
        "n": 4,
        "gains": 2,
        "losses": 1,
        "net": 1,
        "both_right": 1,
        "both_wrong": 0,
    }
    assert hid["total"]["rate"] == 0.25
    assert hid["windows"]["0"]["gains"] == 0 and hid["windows"]["0"]["losses"] == 1
    assert hid["windows"]["1"]["gains"] == 2 and hid["windows"]["1"]["net"] == 2
    fs = out["vs_docs"]["2"]["rules"]["fully_specified"]
    assert fs["total"]["losses"] == 1 and fs["total"]["gains"] == 0
    allc = out["vs_docs"]["3"]["rules"]["all"]["total"]
    assert allc["gains"] == 2 and allc["losses"] == 2 and allc["n"] == 5
    assert "docs" not in out["vs_docs"]["1"]
    assert set(out["vs_docs"]["1"]) == {"nearest", "rules", "recent", "failures"}


def test_all_registered_comparisons_reported_with_windows():
    out = summarize_unlocked(make_rows(tiny_layout(), const()))
    assert set(out["comparisons"]) == {s["id"] for s in analysis.COMPARISONS}
    main = out["comparisons"]["l1_hidden_rules_vs_nearest"]
    assert main["primary"] and main["tiers"] == [1] and main["draws"] == 10000
    assert set(main["by_tier"]["1"]["windows"]) == {"0", "1"}
    drift = out["comparisons"]["l23_hidden_recent_vs_rules"]
    assert drift["primary"] and set(drift["by_tier"]) == {"2", "3"}
    assert [c["id"] for c in analysis.COMPARISONS if c["primary"]] == [
        "l1_hidden_rules_vs_nearest",
        "l23_hidden_recent_vs_rules",
    ]
    json.dumps(out)


# ---------------------------------------------------------------- bootstrap
def test_interval_degenerate_when_every_window_identical():
    # each window: hidden 2 items, rules wins one that nearest loses -> rate 0.5 in every window
    table = {"rules": lambda t, i, c, w: 1 if c == "hidden" and i % 2 == 0 else 0}
    out = summarize_unlocked(make_rows(tiny_layout(windows=3), pattern(table)))
    c = out["comparisons"]["l1_hidden_rules_vs_nearest"]
    assert c["observed"] == pytest.approx(0.5)
    assert c["lower"] == pytest.approx(0.5) and c["upper"] == pytest.approx(0.5)
    assert c["verdict"] == "supported" and c["discarded_draws"] == 0


def test_verdicts_follow_protocol_rule():
    pos = summarize_unlocked(make_rows(tiny_layout(windows=4), pattern({"rules": lambda *a: 1})))
    assert pos["comparisons"]["l1_hidden_rules_vs_nearest"]["verdict"] == "supported"
    # recent worse than rules on hidden everywhere -> primary drift contradicted; FS prediction negative supported
    layout = tiny_layout(windows=4)
    table = {"rules": lambda t, i, c, w: 1, "recent": lambda t, i, c, w: int(c == "hidden") * 0}
    neg = summarize_unlocked(make_rows(layout, pattern(table)))
    assert neg["comparisons"]["l23_hidden_recent_vs_rules"]["verdict"] == "contradicted"
    assert neg["comparisons"]["l23_fully_specified_recent_vs_rules"]["verdict"] == "supported"
    assert neg["comparisons"]["l23_fully_specified_recent_vs_rules"]["upper"] < 0
    # mixed windows straddle zero
    mixed = {"rules": lambda t, i, c, w: int(w % 2 == 0), "nearest": lambda t, i, c, w: int(w % 2 == 1)}
    mid = summarize_unlocked(make_rows(layout, pattern(mixed)))
    c = mid["comparisons"]["l1_hidden_rules_vs_nearest"]
    assert c["lower"] < 0 < c["upper"] and c["verdict"] == "inconclusive"
    assert analysis._verdict(0.01, 0.2, "positive") == "supported"
    assert analysis._verdict(0.0, 0.2, "positive") == "inconclusive"
    assert analysis._verdict(-0.2, -0.01, "positive") == "contradicted"
    assert analysis._verdict(-0.2, -0.01, "negative") == "supported"
    assert analysis._verdict(0.01, 0.2, "negative") == "contradicted"


def test_bootstrap_matches_independent_seed0_resampling_and_is_deterministic():
    nets = np.array([3.0, -1.0, 2.0, 0.0])
    ns = np.array([5.0, 4.0, 6.0, 5.0])
    layout = {t: [] for t in analysis.TIERS}
    for t in analysis.TIERS:
        for w, n in enumerate(ns):
            layout[t] += [("hidden", w)] * int(n)
        layout[t].append(("fully_specified", 0))  # last, so hidden indices start at 0

    # realize net per window: first |net| items are gain (rules=1, nearest=0) or loss
    def rules(t, i, c, w):
        pos = i - sum(int(x) for x in ns[:w])
        return 0 if (nets[w] < 0 and pos < -nets[w]) else 1 if pos < max(nets[w], 0) else 0

    table = {
        "rules": rules,
        "nearest": lambda t, i, c, w: int(nets[w] < 0 and (i - sum(int(x) for x in ns[:w])) < -nets[w]),
    }
    rows = make_rows(layout, pattern(table))
    a = summarize_unlocked(rows)["comparisons"]["l1_hidden_rules_vs_nearest"]
    b = summarize_unlocked(list(reversed(rows)))["comparisons"]["l1_hidden_rules_vs_nearest"]
    assert (a["lower"], a["upper"], a["boot_mean"]) == (b["lower"], b["upper"], b["boot_mean"])
    rng = np.random.default_rng(0)
    stats = []
    for _ in range(10000):
        idx = rng.integers(0, 4, size=4)
        stats.append(nets[idx].sum() / ns[idx].sum())
    lo, hi = np.percentile(stats, [2.5, 97.5])
    assert a["observed"] == pytest.approx(nets.sum() / ns.sum())
    assert a["lower"] == pytest.approx(lo) and a["upper"] == pytest.approx(hi)


def test_two_tier_statistic_is_equal_tier_average_and_difference():
    # tier 2: 4 hidden items in one window, net +4 of 4 (rate 1); tier 3: 8 items, net +2 (rate .25)
    fs = [("fully_specified", 0)]
    layout = {1: [("hidden", 0)] * 2 + fs, 2: [("hidden", 0)] * 4 + fs, 3: [("hidden", 0)] * 8 + fs}
    table = {"rules": lambda t, i, c, w: 0, "recent": lambda t, i, c, w: 1 if t == 2 else int(i < 2)}
    out = summarize_unlocked(make_rows(layout, pattern(table)))
    c = out["comparisons"]["l23_hidden_recent_vs_rules"]
    assert c["observed"] == pytest.approx((1.0 + 0.25) / 2)  # not the pooled 6/12
    assert c["lower"] == pytest.approx(0.625) and c["upper"] == pytest.approx(0.625)  # one window per tier
    d = out["comparisons"]["l3_minus_l2_hidden_recent_vs_rules"]
    assert d["observed"] == pytest.approx(0.25 - 1.0)


def test_draws_without_eligible_cases_are_redrawn():
    # window 1 has no hidden items in tier 1: draws that pick only window 1 must be discarded
    layout = tiny_layout(windows=2)
    layout[1] = [("hidden", 0), ("hidden", 0), ("fully_specified", 1), ("fully_specified", 1)]
    out = summarize_unlocked(make_rows(layout, pattern({"rules": lambda *a: 1})))
    c = out["comparisons"]["l1_hidden_rules_vs_nearest"]
    assert c["draws"] == 10000 and c["discarded_draws"] > 1000  # expect about half
    assert c["lower"] == c["upper"] == 1.0
    assert c["by_tier"]["1"]["windows"]["1"]["n"] == 0


# ---------------------------------------------------------------- gates
def base_rows():
    return make_rows(tiny_layout(), const())


def test_valid_baseline_and_input_not_mutated():
    rows = base_rows()
    before = copy.deepcopy(rows)
    summarize_unlocked(iter(rows))  # any iterable
    summarize_unlocked(rows)
    assert rows == before


def test_missing_cell_fails():
    rows = [r for r in base_rows() if not (r["tier"] == 2 and r["arm"] == "recent")]
    assert "missing cell tier 2 arm recent" in fail_msg(rows)


def test_duplicate_id_fails():
    rows = base_rows()
    rows.append(copy.deepcopy(rows[0]))
    assert "duplicate id" in fail_msg(rows)


def test_unmatched_ids_fail():
    rows = base_rows()
    victim = next(r for r in rows if r["arm"] == "nearest" and r["tier"] == 3)
    victim["id"] = "other"
    assert "ids differ from docs" in fail_msg(rows)
    rows = [r for r in base_rows() if not (r["arm"] == "failures" and r["tier"] == 1 and r["id"] == "t1-0")]
    assert "ids differ from docs" in fail_msg(rows)


@pytest.mark.parametrize(
    "key,value", [("category", "fully_specified"), ("window", 1), ("form", "lines"), ("kind", "trf")]
)
def test_mismatched_metadata_fails(key, value):
    rows = base_rows()
    victim = next(r for r in rows if r["arm"] == "rules" and r["tier"] == 1 and r["id"] == "t1-0")
    if victim[key] == value:
        value = "single" if key == "form" else victim[key]
    victim[key] = value if victim[key] != value else victim[key]
    if victim[key] == next(r for r in rows if r["arm"] == "docs" and r["id"] == "t1-0")[key]:
        pytest.skip("fixture value coincides")
    assert "metadata" in fail_msg(rows) or "contiguous" in fail_msg(rows)


@pytest.mark.parametrize(
    "key,value",
    [
        ("reward", 2),
        ("reward", True),
        ("reward", 0.0),
        ("reward", "1"),
        ("tier", 4),
        ("tier", True),
        ("arm", "oracle"),
        ("category", "mixed"),
        ("window", -1),
        ("window", 1.0),
        ("form", "x"),
        ("kind", "y"),
        ("id", ""),
        ("id", 7),
    ],
)
def test_invalid_values_fail(key, value):
    rows = base_rows()
    rows[0][key] = value
    assert f"invalid {key}" in fail_msg(rows)


def test_extra_or_missing_keys_fail():
    rows = base_rows()
    rows[0]["outcome"] = "x"
    assert "extra ['outcome']" in fail_msg(rows)
    rows = base_rows()
    del rows[1]["form"]
    assert "missing ['form']" in fail_msg(rows)
    assert "no rows" in fail_msg([])
    assert "not a dict" in fail_msg([1])
    assert "list of dicts" in fail_msg("abc")


def test_noncontiguous_windows_fail():
    rows = base_rows()
    for r in rows:
        if r["tier"] == 1 and r["window"] == 1:
            r["window"] = 3
    assert "not contiguous" in fail_msg(rows)


def test_empty_denominator_fails():
    layout = tiny_layout()
    layout[2] = [(c, w) for c, w in layout[2] if c == "fully_specified"]
    assert "tier 2 has no hidden items" in fail_msg(make_rows(layout, const()))


def test_summarize_requires_protocol_sizes():
    assert "windows, expected 4" in fail_msg(base_rows(), summarize)


def protocol_layout(hidden1=84, fs1=94, n2=387, n3=551, w=(4, 5, 6)):
    def spread(n, windows, cats):
        return [(cats[i % len(cats)], i % windows) for i in range(n)]

    layout = {
        1: [("hidden", i % w[0]) for i in range(hidden1)] + [("fully_specified", i % w[0]) for i in range(fs1)],
        2: spread(n2, w[1], ["hidden", "fully_specified"]),
        3: spread(n3, w[2], ["hidden", "fully_specified"]),
    }
    return layout


def test_summarize_accepts_protocol_sized_generated_data_and_rejects_off_by_one():
    rng = np.random.default_rng(7)
    probs = {"docs": 0.5, "nearest": 0.55, "rules": 0.6, "recent": 0.62, "failures": 0.5}
    cache = {}

    def reward(t, arm, i, c, w):
        return cache.setdefault((t, arm, i), int(rng.random() < probs[arm]))

    out = summarize(make_rows(protocol_layout(), reward))
    assert out["locked"] is True and out["gates"]["protocol_sizes"] is True
    assert out["tests"]["1"] == {"all": 178, "hidden": 84, "fully_specified": 94, "windows": 4}
    assert out["tests"]["2"]["all"] == 387 and out["tests"]["3"]["windows"] == 6
    assert out["protocol"]["seed"] == 0 and out["protocol"]["draws"] == 10000
    json.dumps(out)
    for kwargs, expect in [
        ({"hidden1": 83}, "83 hidden tests"),
        ({"n2": 386}, "386 all tests"),
        ({"n3": 552}, "552 all tests"),
        ({"w": (4, 5, 5)}, "5 windows, expected 6"),
    ]:
        assert expect in fail_msg(make_rows(protocol_layout(**kwargs), const()), summarize)
    assert PROTOCOL_EXPECTED["tests"][1]["hidden"] == 84


def test_module_has_no_outcome_or_bench_dependencies():
    src = pathlib.Path(analysis.__file__).read_text()
    for banned in ("bench", "hive", "import requests", "import socket", "open("):
        assert banned not in src
