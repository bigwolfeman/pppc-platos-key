"""Synthetic checks for the close-call acquisition policy. No real data: random Gaussian features only."""

from __future__ import annotations

import numpy as np
import pytest

from lab.close_call import policy
from lab.close_call.policy import ARMS, Agent
from lab.committee.policy import Committee
from lab.stream_voice.memory import GapMemory, Reader

D = 5


def _history(events=10, d=D, seed=100):
    rng = np.random.default_rng(seed)
    return [(rng.normal(size=(2, d)), rng.normal(size=2) * 100, e, bool(e % 4)) for e in range(events)]


def _trained(arm, seed=30, d=D, history=None):
    a = Agent(arm, seed, dim=d)
    for pair, rew, e, ok in history or _history(d=d):
        a.teach(pair, rew, e, verified=ok)
    return a


def _diffs(seed=1, d=D):
    return np.random.default_rng(seed).normal(size=(8, d))


def test_arms_and_defaults():
    assert ARMS == ("uniform", "vote", "close", "normalized", "short", "geometry")
    a = Agent("close", 24)
    assert a.dim == 17 and a.count == 0 and isinstance(a.reader(), Reader)
    for bad in ("rival", "", None):
        with pytest.raises(ValueError):
            Agent(bad, 24)
    with pytest.raises(ValueError):
        Agent("close", -1)
    with pytest.raises(ValueError):
        Agent("close", True)


def test_same_training_update_for_every_arm():
    hist = _history()
    ref = GapMemory(D, "committee-policy-1")
    for pair, rew, _e, ok in hist:
        ref.observe(pair, rew, verified=ok)
    for arm in ARMS:
        a = _trained(arm, history=hist)
        assert a.count == sum(ok for *_, ok in hist)
        assert np.array_equal(a.reader().w, ref.reader().w), arm
        assert a.reader().count == a.count


def test_vote_equivalence_with_committee():
    hist = _history()
    a = _trained("vote", seed=30, history=hist)
    c = Committee(30, dim=D)
    for pair, rew, e, ok in hist:
        c.teach(pair, rew, e, verified=ok)
    assert np.array_equal(a._committee.weights(), c.weights())
    assert np.array_equal(a.reader().w, c.reader().w)
    for s in range(6):
        d = _diffs(s)
        e = 50 + s
        # one menu: the anchor (zero row) plus the 8 rivals. Committee's "rival" arm maximizes the same vote.
        _, r, info = c.choose([np.vstack([np.zeros(D), d])], [0], e, "rival")
        gaps = d @ c.weights().T
        p = ((gaps > 0).sum(1) + 0.5 * (gaps == 0).sum(1)) / 9
        vote = np.minimum(p, 1 - p)
        pick = a.choose(d, e)
        assert vote[pick] == vote.max() == pytest.approx(info["vote"]) == vote[r - 1]
        # ties go to the first of the shared permutation, not to the committee's own tie order
        perm = np.random.default_rng(np.random.SeedSequence([30, e, 3])).permutation(8)
        assert pick == int(next(i for i in perm if vote[i] >= vote.max() - 1e-10))


def test_close_uses_reader_magnitude_not_vote():
    a = _trained("close")
    w = a.reader().w
    for s in range(5):
        d = _diffs(s)
        assert a.choose(d, 40 + s) == int(np.argmin(np.abs(d @ w)))
    # Voters split 5/4 on any pair with d[0] != 0 (vote 4/9, whatever the size) and see a zero gap on d = e1
    # (vote 1/2). The reader w = (1, 1, 0...) sees |gap| 1 on e1 and 0.01 on the tiny pair.
    split = np.array([[1.0, 0, 0, 0, 0]] * 5 + [[-1.0, 0, 0, 0, 0]] * 4)
    v, c = _trained("vote"), _trained("close")
    v._committee.weights = lambda: split
    c.reader = lambda: Reader([1.0, 1.0, 0, 0, 0], "committee-policy-1", 1)
    d = np.zeros((8, D))
    d[:, 0] = 5.0
    d[2] = [0.0, 1.0, 0, 0, 0]
    d[6] = [0.01, 0.0, 0, 0, 0]
    assert v.choose(d, 99) == 2
    assert c.choose(d, 99) == 6


def test_normalized_divides_by_length_and_zero_vector_is_zero():
    n = Agent("normalized", 31, dim=2)
    n.reader = lambda: Reader([1.0, 0.0], "committee-policy-1", 1)
    c = Agent("close", 31, dim=2)
    c.reader = n.reader
    d = np.array([[1.0, 100.0], [0.5, 0.0], [2.0, 0.0], [3.0, 0.0]] + [[9.0, 0.0]] * 4)
    assert c.choose(d, 0) == 1  # |gap| 0.5 is smallest
    assert n.choose(d, 0) == 0  # 1/100.005 is smallest relative to length
    z = d.copy()
    z[2] = 0.0
    assert n.choose(z, 0) == 2  # zero vector: score zero, the best possible
    zero = np.zeros((8, 2))
    assert n.choose(zero, 1) == int(np.random.default_rng(np.random.SeedSequence([31, 1, 3])).permutation(8)[0])


def test_short_and_geometry_rules():
    s = Agent("short", 5, dim=2)
    d = np.array([[3.0, 4.0]] * 3 + [[0.3, 0.4], [1.0, 0.0]] + [[6.0, 8.0]] * 3)
    assert s.choose(d, 0) == 3
    g = Agent("geometry", 5, dim=2)
    for e in range(4):  # push mass along axis 0, so axis 1 has the most leverage left
        g.teach(np.array([[0.0, 0.0], [2.0 + e, 0.0]]), [0.0, 1.0], e, verified=True)
    d = np.array([[7.0, 0.0], [0.0, 0.1], [3.0, 3.0]] + [[5.0, 0.0]] * 5)
    assert g.choose(d, 10) == 1
    q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0] / np.sqrt(2)])
    gram = np.eye(2) + 4 * np.outer([1, 0], [1, 0])
    lev = np.einsum("pi,ip->p", q, np.linalg.solve(gram, q.T))
    assert lev.argmax() == 1 and lev[1] == pytest.approx(1.0)
    # zero vector counts as zero leverage and loses
    z = np.zeros((8, 2))
    z[4] = [1.0, 0.0]
    assert Agent("geometry", 5, dim=2).choose(z, 0) == 4


def test_ties_follow_shared_permutation_and_uniform_is_first():
    d = np.ones((8, 3))
    d[2] += 1e-12  # still within the tolerance of the others
    for arm in ARMS:
        a = Agent(arm, 26, dim=3)
        for e in range(6):
            perm = np.random.default_rng(np.random.SeedSequence([26, e, 3])).permutation(8)
            assert a.choose(d, e) == int(perm[0]), arm  # every score ties
    # Outside the tolerance the optimum alone wins, wherever it sits in the permutation.
    d2 = np.ones((8, 3))
    d2[5] *= 0.5
    assert Agent("short", 26, dim=3).choose(d2, 0) == 5
    perm = np.random.default_rng(np.random.SeedSequence([26, 0, 3])).permutation(8)
    assert Agent("uniform", 26, dim=3).choose(d2, 0) == int(perm[0])


def test_cost_isolation():
    def boom(*_a, **_k):
        raise AssertionError("must not be called")

    d = _diffs()
    for arm in ARMS:
        a = _trained(arm)
        assert (a._committee is not None) == (arm == "vote")
        assert (a._mem is not None) == (arm != "vote")
    orig = policy.Committee
    policy.Committee = boom
    try:
        for arm in ARMS:
            if arm != "vote":
                _trained(arm).choose(d, 99)  # no committee for any other arm
    finally:
        policy.Committee = orig
    for arm in ("uniform", "short", "geometry"):
        a = _trained(arm)
        a.reader = boom
        a._mem.reader = boom
        assert 0 <= a.choose(d, 99) < 8
    for arm in ("close", "normalized"):
        a = _trained(arm)
        asked = []
        real = a.reader
        a.reader = lambda real=real, asked=asked: asked.append(1) or real()
        a.choose(d, 99)
        assert len(asked) == 1


def test_choose_is_pure_and_deterministic():
    for arm in ARMS:
        a, b = _trained(arm), _trained(arm)
        d = _diffs(3)
        before = a.reader().w.copy()
        assert a.choose(d, 60) == b.choose(d, 60) == a.choose(d, 60)
        assert np.array_equal(before, a.reader().w) and a.count == b.count


def test_each_agent_learns_from_its_own_pair():
    pair_a, pair_b = np.random.default_rng(1).normal(size=(2, 2, D))
    a, b = Agent("close", 24, dim=D), Agent("short", 24, dim=D)
    a.teach(pair_a, [0.0, 1.0], 0, verified=True)
    b.teach(pair_b, [1.0, 0.0], 0, verified=True)
    ma, mb = GapMemory(D, "committee-policy-1"), GapMemory(D, "committee-policy-1")
    ma.observe(pair_a, [0.0, 1.0], verified=True)
    mb.observe(pair_b, [1.0, 0.0], verified=True)
    assert np.array_equal(a.reader().w, ma.reader().w) and np.array_equal(b.reader().w, mb.reader().w)
    assert not np.array_equal(a.reader().w, b.reader().w)


def test_unverified_teaches_nothing_but_uses_up_the_event():
    pair = np.random.default_rng(2).normal(size=(2, D))
    for arm in ARMS:
        a = Agent(arm, 24, dim=D)
        assert a.teach(pair, [0.0, 1.0], 0, verified=False) == 0
        assert a.count == 0 and not a.reader().w.any()
        with pytest.raises(ValueError):
            a.teach(pair, [0.0, 1.0], 0, verified=True)
        assert a.teach(pair, [0.0, 1.0], 1, verified=True) == 1 and a.count == 1


def test_validation_leaves_state_unchanged():
    pair, rew = np.random.default_rng(3).normal(size=(2, D)), [0.0, 1.0]
    for arm in ARMS:
        a = Agent(arm, 24, dim=D)
        a.teach(pair, rew, 5, verified=True)
        w, n = a.reader().w.copy(), a.count
        bad = [
            (pair[:1], rew, 6),
            (pair, [1.0], 6),
            (np.full((2, D), np.nan), rew, 6),
            (pair, [0.0, np.inf], 6),
            (np.zeros((2, D + 1)), rew, 6),
            ("x", rew, 6),
            (pair, rew, 5),  # duplicate event
            (pair, rew, 4),  # going back
            (pair, rew, -1),
            (pair, rew, True),
            (pair, rew, 6.0),
        ]
        for p, r, e in bad:
            with pytest.raises(ValueError):
                a.teach(p, r, e, verified=True)
        for v in (1, "yes", None):
            with pytest.raises(TypeError):
                a.teach(pair, rew, 6, verified=v)
        assert np.array_equal(w, a.reader().w) and a.count == n
        assert a.teach(pair, rew, 6, verified=True) == 1  # event 6 was never used up by a failed call


def test_choose_validation():
    for arm in ARMS:
        a = _trained(arm, history=_history(4))  # last taught event is 3
        for bad in (np.zeros((7, D)), np.zeros((8, D + 1)), np.full((8, D), np.nan), np.full((8, D), np.inf), "x"):
            with pytest.raises(ValueError):
                a.choose(bad, 10)
        for e in (3, 0, -1, True, 2.0):
            with pytest.raises(ValueError):
                a.choose(_diffs(), e)
        assert 0 <= a.choose(_diffs(), 4) < 8
