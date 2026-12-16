"""Simulator, ledger verifier, generators and split discipline for the matched-world study."""

import numpy as np
import pytest

from lab.neural_worlds import features, run, world as W


def job_batch(d, q, v, D, preds):
    n = len(d)
    return W.Batch(tuple(d), tuple(tuple(x) for x in q), tuple(v), tuple(D), tuple(tuple(p) for p in preds), "fixture")


WORLD = W.World((1.0, 2.0, 3.0), (3, 3, 3), 1.0)


def test_single_job_hand_calculation():
    b = job_batch([2], [(1, 0, 0)], [10], [5], [()])
    p, led = W.simulate(b, WORLD, W.PUBLIC)
    assert led == [(0, 0, 2)]
    assert p == pytest.approx(10 - 1.0 * 1 * 2)


def test_capacity_serializes_jobs_and_dependency_orders_them():
    # two jobs each need all 3 cpu units: they must run one after another
    b = job_batch([2, 2], [(3, 0, 0), (3, 0, 0)], [10, 10], [2, 4], [(), ()])
    _, led = W.simulate(b, WORLD, W.PUBLIC)
    assert sorted(led) == [(0, 0, 2), (1, 2, 4)]
    # dependency forces job 1 after 0 even when capacity would allow overlap
    c = job_batch([2, 1], [(1, 0, 0), (1, 0, 0)], [5, 5], [2, 3], [(), (0,)])
    _, led = W.simulate(c, WORLD, W.PUBLIC)
    assert dict((j, (s, f)) for j, s, f in led) == {0: (0, 2), 1: (2, 3)}


def test_backfilling_starts_small_job_while_large_job_waits():
    b = job_batch([3, 1, 1], [(2, 0, 0), (3, 0, 0), (1, 0, 0)], [9, 9, 9], [3, 6, 9], [(), (), ()])
    _, led = W.simulate(b, WORLD, W.PUBLIC)
    start = {j: s for j, s, _ in led}
    assert start[0] == 0 and start[1] == 3 and start[2] == 0  # small low-priority job backfills at t=0


def test_late_revenue_decays_linearly_to_zero_over_window():
    b = job_batch([4], [(1, 0, 0)], [30], [2], [()])  # finishes 2 late: 1 - 2/3 of value
    p, _ = W.simulate(b, WORLD, W.PUBLIC)
    assert p == pytest.approx(30 * (1 - 2 / 3) - 4.0)
    w = W.World(WORLD.p, WORLD.c, 2.0)  # looser deadline scale 2.0 -> deadline 4, on time
    assert W.simulate(b, w, W.PUBLIC)[0] == pytest.approx(30 - 4.0)


def test_hidden_mechanics_change_only_what_the_posted_rules_omit():
    b = job_batch([2], [(0, 0, 3)], [40], [10], [()])
    pub, _ = W.simulate(b, WORLD, W.PUBLIC)
    true, led = W.simulate(b, WORLD, W.TRUE)
    assert led == [(0, 0, 3)]  # ceil(1.5 * 2)
    assert pub == pytest.approx(40 - 3.0 * 3 * 2)
    assert true == pytest.approx(40 - 3.0 * 1.15 * 3 * 3)
    # a job below the io-demand threshold is unaffected by the overrun
    c = job_batch([2], [(1, 0, 2)], [20], [10], [()])
    assert W.simulate(c, WORLD, W.TRUE)[1] == [(0, 0, 2)]


def test_ledger_verifier_rejects_infeasible_schedules_and_matches_executor():
    b = job_batch([2, 2], [(3, 0, 0), (3, 0, 0)], [10, 10], [2, 4], [(), ()])
    with pytest.raises(AssertionError, match="capacity"):
        W.verify_ledger(b, WORLD, [(0, 0, 2), (1, 0, 2)], W.PUBLIC)
    c = job_batch([2, 1], [(1, 0, 0), (1, 0, 0)], [5, 5], [2, 3], [(), (0,)])
    with pytest.raises(AssertionError, match="dependency"):
        W.verify_ledger(c, WORLD, [(0, 0, 2), (1, 0, 1)], W.PUBLIC)
    with pytest.raises(AssertionError, match="duration"):
        W.verify_ledger(c, WORLD, [(0, 0, 3), (1, 3, 4)], W.PUBLIC)


@pytest.mark.parametrize("hidden", [W.PUBLIC, W.TRUE])
def test_independent_ledger_recomputes_profit_on_generated_quads(hidden):
    for i in range(40):
        q = W.make_quad(1234, i, W.PRACTICE_FAMILIES + W.FRESH_FAMILIES)
        for b in (q.A, q.B):
            for w in (q.w, q.w_matched, q.w_random):
                p, led = W.simulate(b, w, hidden)
                assert W.verify_ledger(b, w, led, hidden) == pytest.approx(p)


def test_intervention_changes_exactly_one_constraint():
    for i in range(100):
        q = W.make_quad(55, i, W.PRACTICE_FAMILIES)
        diff = [n for n in ("p", "c", "tau") for a, b in zip(np.atleast_1d(getattr(q.w, n)), np.atleast_1d(getattr(q.w_matched, n))) if a != b]
        assert len(diff) == 1
        assert q.kind[0] in {"price", "cap", "deadline"}


def test_quads_are_reproducible_and_golden():
    a, b = W.make_quad(9, 3, W.PRACTICE_FAMILIES), W.make_quad(9, 3, W.PRACTICE_FAMILIES)
    assert a == b
    assert (a.A.ident(), a.B.ident()) == GOLDEN_IDS


GOLDEN_IDS = ("48d68989ba54fb45", "7336f21275d7c09e")  # frozen from the first implementation; guards generator drift


def test_golden_profit_regression():
    q = W.make_quad(9, 3, W.PRACTICE_FAMILIES)
    assert W.profit(q.A, q.w, W.TRUE) == pytest.approx(GOLDEN_PROFIT, abs=1e-9)


GOLDEN_PROFIT = -41.69474315681322  # frozen regression value (after the dev-gate amendment)


def test_families_are_role_disjoint():
    assert not set(W.PRACTICE_FAMILIES) & set(W.FRESH_FAMILIES)
    for i in range(30):
        q = W.make_quad(7, i, W.FRESH_FAMILIES)
        assert q.A.family in W.FRESH_FAMILIES and q.B.family in W.FRESH_FAMILIES and q.A.family != q.B.family


def test_features_are_raw_descriptors_only():
    q = W.make_quad(3, 1, W.PRACTICE_FAMILIES)
    jm = features.job_matrix(q.A)
    assert jm.shape == (W.N_JOBS, features.JOB_DIM)
    assert np.allclose(jm[:, 0], np.array(q.A.d) / 4.0) and np.allclose(jm[:, 4], np.array(q.A.v) / 30.0)
    assert features.world_vector(q.w).shape == (features.WORLD_DIM,)
    # feature tensors do not depend on hidden parameters
    assert np.array_equal(features.job_matrix(q.A), features.job_matrix(q.A))


def test_splits_have_disjoint_identities_and_config_declares_them():
    cfg = run.load_cfg(["splits.practice=[72000000,60]", "splits.test_fresh=[74000000,60]", "splits.test_in=[73000000,60]"])
    a = run.build("practice", W.PRACTICE_FAMILIES, cfg)
    b = run.build("test_in", W.PRACTICE_FAMILIES, cfg)
    c = run.build("test_fresh", W.FRESH_FAMILIES, cfg)
    assert run.disjoint(a, b, c)
    assert not run.disjoint(a, a[:3])  # the checker really detects reuse


def test_classification_and_grading_on_constructed_outcomes():
    Y = np.zeros((4, 2, 2))
    Y[0] = [[2, 0], [0, 1]]  # A wins in w, B wins in w2: reversal
    Y[1] = [[2, 3], [0, 1]]  # A wins both: stable
    Y[2] = [[1, 1], [1, 0]]  # tie in w
    Y[3] = [[0, 2], [1, 0]]  # B wins w, A wins w2: reversal
    cls = run.classify(Y)
    assert list(cls) == ["reversal", "stable", "tied", "reversal"]
    P = np.zeros_like(Y)
    P[:, 0, :] = 1.0  # always choose A
    g = run.grade(P, Y)
    assert list(g["both"]) == [0, 1, 0, 0]  # constant choice never gets a reversal pair right
    oracle = run.grade(Y.copy(), Y)
    assert list(oracle["both"][cls == "reversal"]) == [1, 1] and oracle["regret"].max() == 0


def test_split_json_matches_config_and_families():
    import json
    from pathlib import Path

    sp = json.loads((Path(run.HERE) / "split.json").read_text())
    cfg = run.load_cfg([])
    assert {k: [v["role_seed"], v["quads"]] for k, v in sp["splits"].items()} == {k: list(v) for k, v in cfg.splits.items()}
    assert tuple(sp["families"]["practice"]) == W.PRACTICE_FAMILIES and tuple(sp["families"]["fresh"]) == W.FRESH_FAMILIES
