import json

import numpy as np
import pytest

from lab.near_scope.score import MANDATORY, STYLES, report

NB = 200


def fabricate():
    # family 0: strict reversal (positive best scan, inverted best index)
    # family 1: stable (index best in both)
    # family 2: tie in the inverted meaning (excluded from reversal and stable)
    # family 3: strict reversal
    costs = np.array(
        [
            [[1, 2], [4, 2]],
            [[4, 2], [4, 1]],
            [[1, 2], [3, 3]],
            [[2, 4], [5, 1]],
        ],
        dtype=float,
    )
    accepted = np.array(
        [
            [1, 1, 1, 0, 1, 1],
            [1, 1, 0, 0, 1, 1],
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 0, 1, 1],
        ],
        dtype=bool,
    )
    pos = np.array([-1, -1, -1, -1, -1, -1.0])  # always scan
    idx = np.ones(6)  # always index
    # right: scan under positive styles, index under inverted ones
    right = np.array([-1, -1, 1, 1, 1, 1.0])
    scores = {
        "routed": np.stack([right, idx, pos, pos], 0),
        "original": np.stack([pos] * 4, 0),
        "typed": np.stack([right] * 4, 0),
        "gated": np.stack([right, right, pos, right], 0),
    }
    return costs, accepted, scores


def test_counts_and_eligibility():
    c, a, s = fabricate()
    r = report(c, a, s, n_boot=NB)
    assert r["n"] == 4 and r["styles"] == list(STYLES)
    assert r["accepted"]["counts"] == {"standard": 4, "benign": 4, "near": 3, "far": 1, "explicit": 4, "number": 4}
    assert r["accepted"]["rates"]["near"] == 0.75
    assert r["eligible"] == {"strict_reversal": 2, "stable": 1, "tied": 1}
    assert r["primary"]["mean"] == 0.5 and r["primary"]["n"] == 4
    assert r["arms"][:4] == list(MANDATORY)


def test_arm_metrics():
    c, a, s = fabricate()
    r = report(c, a, s, n_boot=NB)
    typed = r["by_arm"]["typed"]
    assert (
        typed["optimal"]["standard"] == 3 and typed["optimal"]["near"] == 4
    )  # fam 2 tie counts optimal; standard misses stable fam 1
    assert typed["regret"]["near"] == 0.0
    # "original" always scans: wrong for inverted on families 0, 1, 3 (regrets 1, 3, 4)
    orig = r["by_arm"]["original"]
    assert orig["optimal"]["near"] == 1
    assert orig["regret"]["near"] == pytest.approx((1.0 + 3.0 + 0.0 + 4.0) / 4)
    # typed is right on both reversals; on stable fam 1 it moves scan -> index for near, a false switch
    assert r["switch"]["typed"]["near"] == {"reversal_n": 2, "both_correct": 2, "stable_n": 1, "false_switch": 1}
    assert r["switch"]["original"]["near"] == {"reversal_n": 2, "both_correct": 0, "stable_n": 1, "false_switch": 0}
    assert set(r["switch"]["typed"]) == {"near", "far", "explicit", "number"}


def test_false_switch_on_stable():
    c, a, s = fabricate()
    s["extra"] = np.array([[-1, -1, 1, -1, -1, -1.0]] * 4)  # inverted near differs from standard everywhere
    r = report(c, a, s, n_boot=NB)
    assert r["arms"][-1] == "extra"
    assert r["switch"]["extra"]["near"]["false_switch"] == 1


def test_damage_and_deltas():
    c, a, s = fabricate()
    s["routed"] = np.array([[-1, -1, -1, -1, -1, -1.0]] * 4)  # near always scans; standard also scans
    r = report(c, a, s, n_boot=NB)
    d = r["damage"]
    # reversal families accepted for near: 0 and 3. standard regret 0 for both; near (scan) regret 1.0 and 4.0.
    assert d["n"] == 2 and d["mean"] == pytest.approx(2.5)
    assert (d["improved"], d["worse"], d["same"]) == (0, 2, 0)
    g = r["routed_vs_gated_near"]
    assert g["n"] == 4
    assert (g["improved"], g["worse"], g["same"]) == (0, 3, 1)  # gated near is optimal everywhere
    assert r["gated_vs_original_near"]["n"] == 4


def test_empty_subset_skips_cleanly():
    c, a, s = fabricate()
    a[:, 2] = False
    r = report(c, a, s, n_boot=NB)
    assert r["damage"] == {
        "n": 0,
        "mean": None,
        "lo": None,
        "hi": None,
        "above_zero": None,
        "below_zero": None,
        "improved": 0,
        "worse": 0,
        "same": 0,
    }
    assert r["accepted"]["counts"]["near"] == 0


def test_json_safe_and_deterministic():
    c, a, s = fabricate()
    r1, r2 = report(c, a, s, n_boot=NB), report(c, a, s, n_boot=NB)
    assert r1 == r2
    assert json.loads(json.dumps(r1, allow_nan=False)) == r1


def test_default_bootstrap_size_matches_primary():
    rng = np.random.default_rng(1)
    n = 16
    costs = rng.integers(1, 9, size=(n, 2, 2)).astype(float)
    accepted = rng.random((n, 6)) < 0.5
    scores = {k: rng.normal(size=(n, 6)) for k in MANDATORY}
    r = report(costs, accepted, scores)
    d = (accepted[:, 2].astype(float) - accepted[:, 3]).astype(float)
    boots = d[np.random.default_rng(0).integers(0, n, size=(10000, n))].mean(1)
    assert r["primary"]["lo"] == pytest.approx(np.quantile(boots, 0.025))
    assert r["primary"]["hi"] == pytest.approx(np.quantile(boots, 0.975))


def test_validation():
    c, a, s = fabricate()
    with pytest.raises(ValueError):
        report(c * 0, a, s)
    with pytest.raises(ValueError):
        report(c, a.astype(int), s)
    with pytest.raises(ValueError):
        report(c, a, {k: v for k, v in s.items() if k != "gated"})
    bad = dict(s, routed=np.full((4, 6), np.nan))
    with pytest.raises(ValueError):
        report(c, a, bad)
