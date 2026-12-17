"""Deterministic checks for the retrospective outcome-only addressing spike (no model, no archive needed)."""

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

SPIKE = Path(__file__).resolve().parents[2] / "lab/spikes/outcome-only-address"
RES = Path(__file__).resolve().parents[2] / "lab/experiments/results"


def _load(name):
    spec = importlib.util.spec_from_file_location("oo_" + name, SPIKE / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.path.insert(0, str(SPIKE))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(SPIKE))
    return mod


L = _load("learn")


def npz(p):
    with np.load(p, allow_pickle=False) as z:
        return dict(z)


COST = npz(RES / "2026-12-16-nearby-semantic-changes/cost.npz")["observations"][:, :, :2]
SCORES = npz(RES / "2026-12-17-activation-addressing/scores.npz")


def test_score_matches_closed_report():
    """Our scorer reproduces the closed paired-route numbers for the stored frozen arms."""
    ref = json.loads((RES / "2026-12-17-activation-addressing/result.json").read_text())["arms"]
    for arm in ("switch", "always", "oracle_gate", "local", "pooled"):
        s = L.summarize((SCORES[arm] > 0).astype(np.int8), COST)
        want = ref[arm]
        for j, st in enumerate(L.STYLES):
            assert s["optimal"]["mean"][j] == want["optimal"][st]
            assert s["regret"]["mean"][j] == pytest.approx(want["regret"][st], abs=1e-12)
            if st in want["reversals"]:
                assert s["both_correct"]["mean"][j] == want["reversals"][st]["both_correct"]
                assert s["false_switch"]["mean"][j] == want["reversals"][st]["false_switch"]


def test_job_table_kinds():
    cost = np.array([[[10, 20], [30, 5]], [[7, 7], [9, 4]], [[5, 8], [8, 5]]])
    pos = np.array([[0] * 6, [0] * 6, [0] * 6], dtype=bool)
    neg = np.array([[1] * 6, [1] * 6, [0] * 6], dtype=bool)
    t = L.job_table(pos, neg, cost)
    assert t["kind"][0, 0] == 2 and t["label"][0, 0] == False
    assert t["kind"][0, 2] == 2 and t["label"][0, 2] == True
    assert (t["kind"][1, :2] == 1).all()  # branches disagree, equal ticks
    assert (t["kind"][2] == 0).all()  # branches agree, no information
    assert t["w_sign"][2].sum() == 0 and t["w_cost"][1, 0] == 0
    assert t["w_cost"][0, 0] == pytest.approx(10 / 10)
    assert t["w_cost"][0, 2] == pytest.approx(25 / 5)


def test_fit_gate_direction_weights_and_fallbacks():
    x = np.array([[0.0, 0], [0.0, 1], [4.0, 0], [4.0, 1]])
    y = np.array([False, False, True, True])
    m = L.fit_gate(x, y, np.ones(4))
    assert m["mode"] == "dir"
    assert L.apply_gate(m, np.array([[3.9, 0.3], [0.1, 0.3]])).tolist() == [True, False]
    zero = L.fit_gate(x, y, np.array([1.0, 1, 0, 0]))
    assert zero["mode"] == "const" and zero["const"] is False
    only = L.fit_gate(x, y, np.array([0.0, 0, 1, 1]))
    assert only["mode"] == "const" and only["const"] is True
    none = L.fit_gate(x, y, np.zeros(4))
    assert none["mode"] == "none" and not L.apply_gate(none, x).any()
    heavy = L.fit_gate(x, y, np.array([1.0, 1, 1, 100]))  # weights move the class mean
    assert heavy["delta"][1] > m["delta"][1]
    with pytest.raises(ValueError):
        L.fit_gate(x, y, -np.ones(4))


def test_split_checks_and_subsets():
    a, b = L.halves("halves")
    assert sorted(np.r_[a, b]) == list(range(16)) and not set(a) & set(b)
    a, b = L.halves("parity")
    assert sorted(np.r_[a, b]) == list(range(16)) and not set(a) & set(b)
    rng = np.random.default_rng(1)
    std, near, pairs = L.practice_jobs(rng, np.arange(8), 4, "paired")
    assert (std == near).all() and pairs == 4
    std, near, pairs = L.practice_jobs(rng, np.arange(8), 4, "disjoint")
    assert not set(std) & set(near) and pairs == 0 and len(set(std) | set(near)) == 8
    with pytest.raises(ValueError):
        L.practice_jobs(rng, np.arange(8), 8, "disjoint")
    with pytest.raises(AssertionError):
        L.check_split([0, 1], [1, 2], [0], [1])
    with pytest.raises(AssertionError):
        L.check_split([0, 1], [2, 3], [2], [0])


def synthetic(n=64, d=24, seed=0):
    """Two clusters by true sign; positive branch wins on sign 0, negative branch on sign 1, plus noise."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6, d)) * 0.3
    x[:, :, 0] += np.where(L.SIGN, 3.0, -3.0)[None]
    cost = rng.integers(100, 200, (n, 2, 2))
    pos = np.zeros((n, 6), bool)
    neg = np.ones((n, 6), bool)
    # world 0 prefers plan 0 (positive branch), world 1 prefers plan 1 (negative branch)
    cost[:, 0, 1] += 300
    cost[:, 1, 0] += 300
    return x, cost, pos, neg


def test_crossfit_learns_sign_from_outcomes_and_never_sees_test_costs():
    x, cost, pos, neg = synthetic()
    tab = L.job_table(pos, neg, cost)
    frozen = np.zeros((len(x), 6), bool)
    plans, info = L.crossfit(x, tab, pos, neg, frozen, scheme="halves", variant="paired", k=4, draw=0, seed=0)
    # outcome-only labels recover the sign on every style, including unseen ones
    assert (plans["gate_sign"] == L.SIGN[None].astype(int)).all()
    assert (plans["gate_cost"] == L.SIGN[None].astype(int)).all()
    assert (plans["oracle_sign"] == plans["best_branch"])[:, :5].all()  # synthetic number column has no true sign
    assert info["paired_families"] == 4 * info["folds"] and info["folds"] == 8
    # changing costs of the second half of each block cannot change what direction 0 predicts there
    cost2 = cost.copy()
    for s in range(len(x) // 16):
        cost2[16 * s + 8 : 16 * s + 16] = cost2[16 * s + 8 : 16 * s + 16][:, ::-1]
    tab2 = L.job_table(pos, neg, cost2)
    again, _ = L.crossfit(x, tab2, pos, neg, frozen, scheme="halves", variant="paired", k=4, draw=0, seed=0)
    test_rows = np.concatenate([np.arange(16 * s + 8, 16 * s + 16) for s in range(len(x) // 16)])
    # test-half plans come from practice-half training only; those rows' own costs were altered, practice's were not
    # (fits for direction 0 use first-half rows), so plans on the second halves are unchanged
    for m in ("gate_sign", "gate_cost", "direct_sign", "direct_cost", "best_const", "random"):
        assert (plans[m][test_rows] == again[m][test_rows]).all(), m
    # reproducible
    third, _ = L.crossfit(x, tab, pos, neg, frozen, scheme="halves", variant="paired", k=4, draw=0, seed=0)
    assert all((plans[m] == third[m]).all() for m in L.METHODS)


def test_zero_information_jobs_do_not_train():
    x, cost, pos, _ = synthetic()
    tab = L.job_table(pos, pos, cost)  # branches always agree: no job carries a label
    assert (tab["kind"] == 0).all() and tab["w_sign"].sum() == 0 and tab["w_cost"].sum() == 0
    plans, info = L.crossfit(
        x, tab, pos, pos, np.zeros((len(x), 6), bool), scheme="halves", variant="paired", k=2, draw=0, seed=0
    )
    assert info["fallback"]["gate_sign"] == info["folds"]
    assert (plans["gate_sign"] == 0).all()


def test_contrast_intervals_are_paired_and_signed():
    fam, blk = L.boot_indices(64, 4, n_boot=200)
    d = np.full(64, -0.1)
    r = L.paired_interval(d, fam, blk)
    assert r["mean"] == pytest.approx(-0.1) and r["gain"] == 64 and r["regress"] == 0 and r["ci"][1] < 0


def test_stored_result_replays_from_compact_choices():
    result = SPIKE / "result.json"
    if not result.exists():
        pytest.skip("results not yet recorded")
    res = json.loads(result.read_text())
    ch = npz(SPIKE / "choices.npz")
    cell = res["grids"]["halves"]["paired"]["8"]["summary"]
    assert set(ch) == set(L.METHODS)
    for m, plan in ch.items():
        s = L.summarize(plan.astype(np.int8), COST)
        for key in ("optimal", "regret", "both_correct", "false_switch"):
            assert s[key]["mean"] == pytest.approx(cell[m][key]["mean"], abs=1e-12), (m, key)
    # frozen controls match the closed report
    assert res["parity"] == {k: True for k in res["parity"]}
    # claims in the stored result about composition
    comp = res["composition"]
    assert all(sum(comp[st][k] for k in L.KIND) == 512 for st in L.STYLES)


@pytest.mark.skipif(not os.environ.get("OUTCOME_ONLY_ARCHIVE"), reason="needs read-only archive states")
def test_archive_rerun_matches_stored_result():
    run = _load("run")
    x, _ = run.archive_states(os.environ["OUTCOME_ONLY_ARCHIVE"])
    bank, scores, routes, cost = run.tracked()
    pos, neg, frozen, _ = run.frozen_parity(x, bank, scores, routes)
    tab = L.job_table(pos, neg, cost)
    plans, _ = L.crossfit(x, tab, pos, neg, frozen, scheme="halves", variant="paired", k=8, draw=0, seed=0)
    ch = npz(SPIKE / "choices.npz")
    assert all((plans[m].astype(bool) == ch[m]).all() for m in L.METHODS)
