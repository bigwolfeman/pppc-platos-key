"""Synthetic checks: the dual active agent equals the primal close-call agent. No real data: Gaussian features only."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from lab.active_voice.dual import ARMS, MEMBERS, Agent
from lab.close_call.policy import Agent as Primal
from lab.committee.policy import Committee
from lab.stream_voice.memory import Reader

D = 6
RTOL = 1e-8


def _history(events=24, d=D, seed=7):
    """(pair, rewards, event, verified). Mixes ties, repeated pairs, zero differences, unverified events."""
    rng = np.random.default_rng(seed)
    out = []
    base = (rng.normal(size=(2, d)) * 3 + 50, np.array([300.0, 120.0]))
    for e in range(events):
        pair, rew, ok = rng.normal(size=(2, d)) * 3 + 50, rng.normal(size=2) * 100, bool(e % 5 != 3)
        kind = e % 6
        if kind == 1:
            rew = np.array([rew[0], rew[0]])  # tie: target zero, row still counts
        elif kind == 2:
            pair, rew = base[0].copy(), base[1].copy()  # repeated identical event
        elif kind == 4:
            pair = np.vstack([pair[0], pair[0]])  # zero difference, nonzero target
        out.append((pair, rew, 2 * e + 1, ok))  # gaps in event ids
    return out


def _diffs(seed, d=D):
    x = np.random.default_rng(seed).normal(size=(8, d))
    x[2] = 0.0  # a zero vector
    x[5] = x[1] * 2.0  # a parallel pair
    return x


def _pair(arm, seed=11, d=D, history=None):
    a, p = Agent(arm, seed, dim=d), Primal(arm, seed, dim=d)
    for pair, rew, e, ok in history or _history(d=d):
        assert a.teach(pair, rew, e, verified=ok) == p.teach(pair, rew, e, verified=ok)
    return a, p


def test_arms_defaults_and_bad_construction():
    assert ARMS == ("uniform", "vote", "close", "normalized", "short", "geometry")
    a = Agent("close", 3)
    assert a.dim == 17 and a.count == 0 and isinstance(a.reader(), Reader)
    for bad in (("rival", 3, 5), ("", 3, 5), (None, 3, 5), ("close", -1, 5), ("close", True, 5), ("close", 3, 0)):
        with pytest.raises(ValueError):
            Agent(*bad)


@pytest.mark.parametrize("arm", ARMS)
def test_reader_equals_primal_after_every_event(arm):
    a, p = Agent(arm, 11, dim=D), Primal(arm, 11, dim=D)
    assert not a.reader().w.any() and a.reader().count == 0  # zero startup
    for pair, rew, e, ok in _history():
        a.teach(pair, rew, e, verified=ok)
        p.teach(pair, rew, e, verified=ok)
        assert a.count == p.count and a.reader().count == p.reader().count
        assert a.reader().encoder == p.reader().encoder
        np.testing.assert_allclose(a.reader().w, p.reader().w, rtol=RTOL, atol=1e-12)


def test_bootstrap_weights_equal_committee_after_every_event():
    a, c = Agent("vote", 11, dim=D), Committee(11, dim=D)
    assert a.weights().shape == (MEMBERS, D) and not a.weights().any()
    seen = set()
    for pair, rew, e, ok in _history():
        a.teach(pair, rew, e, verified=ok)
        c.teach(pair, rew, e, verified=ok)
        np.testing.assert_allclose(a.weights(), c.weights(), rtol=RTOL, atol=1e-12)
        seen.update(map(int, a._reps[: a.count].ravel()))
    assert {0, 1, 2} <= seen  # the Poisson stream gave zero, single and repeated copies
    assert a._reps.shape[1] == c.members


@pytest.mark.parametrize("arm", ARMS)
def test_selection_equals_primal_at_every_prefix(arm):
    """Prefix-only: choose before any update, then after each update, with the same event ids as the primal."""
    a, p = Agent(arm, 11, dim=D), Primal(arm, 11, dim=D)
    hist = _history()
    for i in range(len(hist) + 1):
        e = (hist[i][2] - 1) if i < len(hist) else 99  # an event id after the last taught one
        d = _diffs(i)
        assert a.choose(d, e) == p.choose(d, e), (arm, i)
        if i < len(hist):
            pair, rew, ev, ok = hist[i]
            a.teach(pair, rew, ev, verified=ok)
            p.teach(pair, rew, ev, verified=ok)


@pytest.mark.parametrize("arm", ARMS)
def test_selection_equals_primal_with_many_random_menus(arm):
    a, p = _pair(arm)
    for s in range(40):
        d = _diffs(100 + s)
        assert a.choose(d, 100 + s) == p.choose(d, 100 + s)


def test_choose_never_mutates_and_ignores_future_events():
    for arm in ARMS:
        a, p = _pair(arm)
        w, n = a.reader().w.copy(), a.count
        before = None if arm != "vote" else a.weights()
        for s in range(5):
            assert a.choose(_diffs(s), 80 + s) == a.choose(_diffs(s), 80 + s)
        assert np.array_equal(w, a.reader().w) and a.count == n
        if before is not None:
            assert np.array_equal(before, a.weights())
        pick = a.choose(_diffs(1), 90)
        a.teach(*_history()[0][:2], 95, verified=True)  # a later update cannot change the earlier decision
        assert pick == p.choose(_diffs(1), 90)


def test_zero_startup_and_no_normative_difference_score_zero():
    d = _diffs(3)
    for arm in ("close", "normalized", "vote", "geometry"):
        a, p = Agent(arm, 4, dim=D), Primal(arm, 4, dim=D)
        assert a.choose(d, 0) == p.choose(d, 0)
        assert not a.reader().w.any()
        # only zero differences, with labels: no energy, so still zero weights and no division by zero
        for e in range(3):
            pair = np.ones((2, D))
            a.teach(pair, [0.0, 500.0], e, verified=True)
            p.teach(pair, [0.0, 500.0], e, verified=True)
        assert not a.reader().w.any() and not p.reader().w.any()
        assert a.choose(d, 10) == p.choose(d, 10)
        assert a.count == 3
    # all ties: targets are zero, so zero weights from nonzero rows
    a, p = Agent("close", 4, dim=D), Primal("close", 4, dim=D)
    for e in range(4):
        pair = np.random.default_rng(e).normal(size=(2, D))
        a.teach(pair, [7.0, 7.0], e, verified=True)
        p.teach(pair, [7.0, 7.0], e, verified=True)
    assert not a.reader().w.any() and not p.reader().w.any()
    n = Agent("normalized", 4, dim=2)
    assert n.choose(np.zeros((8, 2)), 1) == int(
        np.random.default_rng(np.random.SeedSequence([4, 1, 3])).permutation(8)[0]
    )
    g = Agent("geometry", 4, dim=2)
    g.teach([[0.0, 0.0], [1.0, 0.0]], [0.0, 1.0], 0, verified=True)
    z = np.zeros((8, 2))
    z[4] = [0.0, 1.0]
    assert g.choose(z, 5) == 4  # the nonzero direction has leverage, a zero vector has none


def test_repeated_events_equal_duplicate_rows():
    """Three identical events give the same reader as the primal and as one event repeated by hand."""
    pair, rew = np.random.default_rng(1).normal(size=(2, D)), [10.0, 40.0]
    a, p = Agent("close", 2, dim=D), Primal("close", 2, dim=D)
    for e in range(3):
        a.teach(pair, rew, e, verified=True)
        p.teach(pair, rew, e, verified=True)
    np.testing.assert_allclose(a.reader().w, p.reader().w, rtol=RTOL)
    assert a.count == 3
    # Weighted copies: vote member with k copies equals k duplicate rows.
    v = Agent("vote", 2, dim=D)
    for e in range(4):
        v.teach(np.random.default_rng(e).normal(size=(2, D)), [e, 3.0], e, verified=True)
    v._reps[:4, 0] = [2, 0, 3, 1]
    rows = [v._rows[i] for i, k in enumerate([2, 0, 3, 1]) for _ in range(k)]
    tgt = [v._target[i] for i, k in enumerate([2, 0, 3, 1]) for _ in range(k)]
    x = np.array(rows)
    s = (x**2).sum() / len(x)
    ref = np.linalg.solve(x.T @ x + s * np.eye(D), x.T @ np.array(tgt))
    np.testing.assert_allclose(v.weights()[0], ref, rtol=RTOL)


def test_member_regularization_uses_its_own_trace_and_count():
    a = Agent("vote", 5, dim=D)
    for pair, rew, e, ok in _history(10):
        a.teach(pair, rew, e, verified=True)
    k = a._reps[: a.count, 0].astype(float)
    x, t = a._rows[: a.count], a._target[: a.count]
    s_member = (k * (x**2).sum(1)).sum() / k.sum()
    s_all = (x**2).sum() / len(x)
    assert not np.isclose(s_member, s_all)
    ref = np.linalg.solve((x * k[:, None]).T @ x + s_member * np.eye(D), (x * k[:, None]).T @ t)
    np.testing.assert_allclose(a.weights()[0], ref, rtol=RTOL)


def test_geometry_woodbury_equals_primal_inverse():
    a, _ = _pair("geometry")
    q = []
    for pair, _r, _e, ok in _history():
        if ok:
            v = pair[1] - pair[0]
            n = np.linalg.norm(v)
            q.append(v / n if n > 0 else np.zeros(D))
    g = np.eye(D) + np.array(q).T @ np.array(q)
    d = _diffs(9)
    qc = np.array([v / np.linalg.norm(v) if np.linalg.norm(v) > 0 else np.zeros(D) for v in d])
    want = np.einsum("pi,ip->p", qc, np.linalg.solve(g, qc.T))
    got = a._geometry_score(d, np.linalg.norm(d, axis=1))
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)
    assert got[2] == 0.0


def test_reader_is_detached():
    a = Agent("close", 1, dim=D)
    pair, rew, e, _ = _history()[0]
    a.teach(pair, rew, e, verified=True)
    r = a.reader()
    w = r.w.copy()
    assert not r.w.flags.writeable and r.count == 1
    a.teach(pair * 2, [1.0, 900.0], 50, verified=True)
    assert np.array_equal(r.w, w) and a.reader().count == 2
    assert not hasattr(r, "_rows") and not hasattr(r, "_gram")


def test_weights_only_for_vote():
    for arm in ARMS:
        a = Agent(arm, 0, dim=D)
        if arm == "vote":
            assert a.weights().shape == (MEMBERS, D)
        else:
            with pytest.raises(ValueError):
                a.weights()


def test_wide_dim_builds_no_dim_by_dim_matrix():
    d = 4096
    rng = np.random.default_rng(0)
    for arm in ("vote", "geometry", "close"):
        a = Agent(arm, 1, dim=d)
        tracemalloc.start()
        for e in range(6):
            a.teach(rng.normal(size=(2, d)), rng.normal(size=2) * 100, e, verified=True)
            a.choose(rng.normal(size=(8, d)), 100 + e)
            a.reader()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < 8 * d * d // 8, (arm, peak)  # a single d x d float64 matrix would be 8 * d * d bytes


def test_growth_past_initial_capacity():
    hist = _history(40)
    a, p = _pair("vote", history=hist)
    assert a.count > 16
    np.testing.assert_allclose(a.reader().w, p.reader().w, rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(a.weights(), p._committee.weights(), rtol=RTOL, atol=1e-12)


def test_teach_validation_is_all_or_nothing():
    pair, rew = np.random.default_rng(0).normal(size=(2, D)), np.array([1.0, 2.0])
    for arm in ARMS:
        a = Agent(arm, 3, dim=D)
        for e in range(3):
            a.teach(pair * (e + 1), rew, e, verified=True)
        w, n = a.reader().w.copy(), a.count
        big = np.full((2, D), 1e200)
        big[0] = -1e200  # difference overflows to inf
        bad = [
            (pair[:1], rew, 5),
            (pair, rew[:1], 5),
            (np.full((2, D), np.nan), rew, 5),
            (np.full((2, D), np.inf), rew, 5),
            (pair, [np.nan, 1.0], 5),
            (pair, [1e308, -1e308], 5),  # reward gap overflows
            (big, rew, 5),
            ("x", rew, 5),
            (pair, rew, 2),  # duplicate event
            (pair, rew, 1),  # going back
            (pair, rew, -1),
            (pair, rew, True),
            (pair, rew, 5.0),
            (np.zeros((2, D + 1)), rew, 5),
        ]
        for pr, rw, ev in bad:
            with pytest.raises(ValueError):
                a.teach(pr, rw, ev, verified=True)
        for v in (1, "yes", None):
            with pytest.raises(TypeError):
                a.teach(pair, rew, 5, verified=v)
        assert np.array_equal(w, a.reader().w) and a.count == n
        assert a.teach(pair, rew, 5, verified=True) == 1  # event 5 was never used up by a failed call


def test_unverified_records_event_only():
    a = Agent("vote", 3, dim=D)
    pair, rew = np.random.default_rng(0).normal(size=(2, D)), [1.0, 2.0]
    assert a.teach(pair, rew, 4, verified=False) == 0 and a.count == 0 and not a.weights().any()
    with pytest.raises(ValueError):
        a.teach(pair, rew, 4, verified=False)  # duplicate event, even for an unverified one
    with pytest.raises(ValueError):
        a.choose(_diffs(0), 4)
    assert 0 <= a.choose(_diffs(0), 5) < 8


def test_choose_validation():
    for arm in ARMS:
        a = Agent(arm, 3, dim=D)
        a.teach(np.random.default_rng(0).normal(size=(2, D)), [0.0, 1.0], 3, verified=True)
        for bad in (np.zeros((7, D)), np.zeros((8, D + 1)), np.full((8, D), np.nan), np.full((8, D), np.inf), "x"):
            with pytest.raises(ValueError):
                a.choose(bad, 10)
        for e in (3, 0, -1, True, 2.0):
            with pytest.raises(ValueError):
                a.choose(_diffs(0), e)
        assert 0 <= a.choose(_diffs(0), 4) < 8
