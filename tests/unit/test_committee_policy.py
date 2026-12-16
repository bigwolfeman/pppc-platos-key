"""Synthetic checks for the committee acquisition policy. No real data: random Gaussian features only."""

from __future__ import annotations

import json

import numpy as np
import pytest

from lab.committee.policy import ARMS, Committee
from lab.stream_voice.memory import GapMemory, Reader

D = 5


def _menus(rng, n_tasks=8, d=D):
    menus = [rng.normal(size=(int(rng.integers(2, 5)), d)) for _ in range(n_tasks)]
    anchors = [int(rng.integers(len(m))) for m in menus]
    return menus, anchors


def _trained(seed=3, events=12, d=D):
    rng = np.random.default_rng(100)
    c = Committee(seed, dim=d)
    history = []
    for e in range(events):
        pair, rew = rng.normal(size=(2, d)), rng.normal(size=2) * 100
        c.teach(pair, rew, e, verified=bool(e % 4))
        history.append((pair, rew, e, bool(e % 4)))
    return c, history


def _fixed(c, w):
    c.weights = lambda: np.asarray(w, dtype=float)  # synthetic voters for the selection rules


def test_same_state_same_everything():
    a, hist = _trained()
    b = Committee(3, dim=D)
    for pair, rew, e, ok in hist:
        b.teach(pair, rew, e, verified=ok)
    assert np.array_equal(a.weights(), b.weights())
    assert a.count == b.count == sum(ok for *_, ok in hist)
    menus, anchors = _menus(np.random.default_rng(1))
    for arm in ARMS:
        assert a.choose(menus, anchors, 50, arm) == b.choose(menus, anchors, 50, arm)
    before = a.weights().copy()
    a.choose(menus, anchors, 51, "joint")
    assert np.array_equal(before, a.weights())  # choose never mutates


def test_info_is_json_and_matches_selected_pair():
    c, _ = _trained()
    menus, anchors = _menus(np.random.default_rng(2))
    for arm in ARMS:
        t, r, info = c.choose(menus, anchors, 40, arm)
        assert set(info) == {"vote", "spread", "leverage", "candidates"}
        json.dumps(info)
        assert info["candidates"] == 8 and r != anchors[t] and 0 <= r < len(menus[t])
        gaps = c.weights() @ (menus[t][r] - menus[t][anchors[t]])
        p = ((gaps > 0).sum() + 0.5 * (gaps == 0).sum()) / 9
        assert info["vote"] == pytest.approx(min(p, 1 - p))
        assert info["spread"] == pytest.approx(np.std(gaps))
        assert 0 < info["leverage"] <= 1 + 1e-12  # unit q, G >= I


def test_untrained_state_and_single_menu():
    c = Committee(0, dim=D)
    menus, anchors = _menus(np.random.default_rng(4), n_tasks=1)
    t, _r, info = c.choose(menus, anchors, 0, "uniform")
    assert t == 0 and info == {"vote": 0.5, "spread": 0.0, "leverage": pytest.approx(1.0), "candidates": 1}
    assert c.weights().shape == (9, D) and not c.weights().any()


def test_population_spread_vs_vote():
    # Pair 0: all members agree on sign, wide spread -> vote 0. Pair 1: split 5/4, tiny spread -> vote 4/9.
    c = Committee(0, dim=2)
    _fixed(c, [[10, 0]] * 5 + [[1, 0]] * 4)
    menus = [np.array([[0.0, 0.0], [1.0, 0.0]])]
    _, _, info = c.choose(menus, [0], 0, "joint")
    gaps = np.array([10.0] * 5 + [1.0] * 4)
    assert info["vote"] == 0.0 and info["spread"] == pytest.approx(gaps.std(ddof=0))
    assert info["spread"] != pytest.approx(gaps.std(ddof=1))
    _fixed(c, [[1e-3, 0]] * 5 + [[-1e-3, 0]] * 4)
    _, _, info = c.choose(menus, [0], 1, "joint")
    assert info["vote"] == pytest.approx(4 / 9) and info["spread"] < 2e-3
    _fixed(c, [[0, 1]] * 9)  # exact zeros: half a vote each
    _, _, info = c.choose(menus, [0], 2, "joint")
    assert info["vote"] == 0.5 and info["spread"] == 0.0
    _fixed(c, [[1, 0]] * 4 + [[0, 1]] * 3 + [[-1, 0]] * 2)  # 4 pos, 3 zero, 2 neg -> p = 5.5/9
    _, _, info = c.choose(menus, [0], 3, "joint")
    assert info["vote"] == pytest.approx(3.5 / 9)


def test_arms_pick_their_maximum():
    rng = np.random.default_rng(7)
    c, _ = _trained(events=20)
    menus, anchors = _menus(rng)
    infos = {}
    for arm in ARMS:
        t, r, info = c.choose(menus, anchors, 90, arm)
        infos[arm] = (t, r, info)
    # Brute-force the full pair table.
    w = c.weights()
    table = []
    for t, m in enumerate(menus):
        for k in range(len(m)):
            if k != anchors[t]:
                d = m[k] - m[anchors[t]]
                g = w @ d
                p = ((g > 0).sum() + 0.5 * (g == 0).sum()) / 9
                table.append((t, k, min(p, 1 - p), g.std()))
    assert infos["joint"][2]["vote"] == pytest.approx(max(v for *_, v, _ in table))
    assert infos["spread"][2]["spread"] == pytest.approx(max(s for *_, s in table))
    assert infos["task"][2]["vote"] <= infos["joint"][2]["vote"] + 1e-12
    assert infos["rival"][2]["vote"] <= infos["joint"][2]["vote"] + 1e-12
    assert infos["geometry"][2]["leverage"] >= infos["uniform"][2]["leverage"] - 1e-12


def test_fair_uniform_and_factorial():
    menus_rng = np.random.default_rng(8)
    c, _ = _trained(events=6)
    other = Committee(3, dim=D)  # untrained: different state, same seed
    counts = np.zeros(8)
    for e in range(100, 900):
        menus, anchors = _menus(menus_rng)
        tu, ru, _ = c.choose(menus, anchors, e, "uniform")
        assert (tu, ru) == other.choose(menus, anchors, e, "uniform")[:2]  # independent of learned state
        assert tu == c.choose(menus, anchors, e, "rival")[0]  # factorial: same task draw for uniform and rival
        task_draw = int(np.random.default_rng(np.random.SeedSequence([3, e, 2])).integers(8))
        assert tu == task_draw
        pairs = [(t, k) for t, m in enumerate(menus) for k in range(len(m)) if k != anchors[t]]
        perm = np.random.default_rng(np.random.SeedSequence([3, e, 0])).permutation(len(pairs))
        first = next(pairs[i] for i in perm if pairs[i][0] == task_draw)
        assert (tu, ru) == first  # first eligible for the task in the shared permutation
        counts[tu] += 1
    assert counts.min() > 50 and counts.max() < 150  # about 100 each


def test_task_arm_uses_one_nominee_per_task():
    c, _ = _trained(events=20)
    menus, anchors = _menus(np.random.default_rng(9))
    for e in range(200, 230):
        t, r, _ = c.choose(menus, anchors, e, "task")
        pairs = [(i, k) for i, m in enumerate(menus) for k in range(len(m)) if k != anchors[i]]
        perm = np.random.default_rng(np.random.SeedSequence([3, e, 0])).permutation(len(pairs))
        nominee = {}
        for i in perm:
            nominee.setdefault(pairs[i][0], pairs[i])
        assert (t, r) in nominee.values()
        assert nominee[t] == (t, r)


def test_ties_resolve_by_shared_permutation():
    c = Committee(5, dim=2)
    _fixed(c, [[1, 0]] * 9)  # every vote 0, spread 0, equal leverage by symmetry of the menu
    menus = [np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])] * 8
    anchors = [0] * 8
    pairs = [(t, k) for t in range(8) for k in (1, 2, 3)]
    for e in range(10):
        perm = np.random.default_rng(np.random.SeedSequence([5, e, 0])).permutation(len(pairs))
        want = pairs[perm[0]]
        for arm in ("joint", "spread", "geometry"):
            assert c.choose(menus, anchors, e, arm)[:2] == want


def test_shift_invariance_and_event_dependence():
    c, _ = _trained(events=15)
    menus, anchors = _menus(np.random.default_rng(10))
    shifted = [m + 1000.0 for m in menus]
    for arm in ARMS:
        a = c.choose(menus, anchors, 70, arm)
        b = c.choose(shifted, anchors, 70, arm)
        assert a[:2] == b[:2]
        assert {k: pytest.approx(v, rel=1e-6, abs=1e-9) for k, v in a[2].items()} == b[2]
    picks = {c.choose(menus, anchors, e, "uniform")[:2] for e in range(60, 100)}
    assert len(picks) > 1


def test_prefix_determinism_and_arm_independence():
    rng = np.random.default_rng(11)
    events = [(rng.normal(size=(2, D)), rng.normal(size=2), e, e % 5 != 2) for e in range(10)]
    short, longer = Committee(9, dim=D), Committee(9, dim=D)
    menus, anchors = _menus(rng)
    for i, (p, r, e, ok) in enumerate(events):
        longer.teach(p, r, e, verified=ok)
        if i < 6:
            short.teach(p, r, e, verified=ok)
        for arm in ARMS:  # choosing between teaches never changes later state
            longer.choose(menus, anchors, e + 1, arm)
    replay = Committee(9, dim=D)
    for p, r, e, ok in events[:6]:
        replay.teach(p, r, e, verified=ok)
    assert np.array_equal(short.weights(), replay.weights())
    # Poisson repetitions use the documented (seed, event) stream, identical for every arm and committee.
    # Member 0 equals a hand-built memory with the documented repetitions.
    hand = GapMemory(D, "committee-policy-1")
    for p, r, e, ok in events:
        k = int(np.random.default_rng(np.random.SeedSequence([9, e, 1])).poisson(1, 9)[0])
        if ok and k:
            hand.observe_batch([(p, r)] * k, verified=True)
    assert np.array_equal(longer.weights()[0], hand.weights())


def test_role_integrity():
    c, _ = _trained(events=10)
    rd = c.reader()
    assert isinstance(rd, Reader) and rd.count == c.count and rd.dim == D
    full = GapMemory(D, "committee-policy-1")
    rng = np.random.default_rng(100)
    for e in range(10):
        pair, rew = rng.normal(size=(2, D)), rng.normal(size=2) * 100
        if e % 4:
            full.observe_batch([(pair, rew)], verified=True)
    assert np.array_equal(rd.w, full.weights())  # all data, one copy each
    assert not any(np.array_equal(rd.w, w) for w in c.weights())  # not an ensemble member
    assert not np.array_equal(rd.w, c.weights().mean(0))
    frozen = rd.w.copy()
    c.teach(rng.normal(size=(2, D)), np.array([0.0, 500.0]), 10, verified=True)
    assert np.array_equal(rd.w, frozen) and rd.count == 7  # detached
    assert c.reader().count == 8
    w = c.weights()
    w[:] = 0
    assert c.weights().any()  # weights() hands out copies


def test_unverified_is_no_update_but_uses_the_event():
    c = Committee(1, dim=D)
    pair, rew = np.random.default_rng(0).normal(size=(2, D)), np.array([1.0, 2.0])
    assert c.teach(pair, rew, 0, verified=False) == 0
    assert c.count == 0 and not c.weights().any() and c.reader().count == 0
    with pytest.raises(ValueError):
        c.teach(pair, rew, 0, verified=True)  # one opportunity, one update at most
    assert c.teach(pair, rew, 1, verified=True) == 1 and c.count == 1


def test_fail_closed():
    c = Committee(1, dim=D)
    pair, rew = np.random.default_rng(0).normal(size=(2, D)), np.array([1.0, 2.0])
    c.teach(pair, rew, 5, verified=True)
    snap, count = c.weights().copy(), c.count
    bad = [
        (pair, rew, 5),  # duplicate
        (pair, rew, 4),  # nonchronological
        (pair, rew, -1),
        (pair, rew, True),
        (pair, rew, 6.0),
        (pair[:1], rew, 6),
        (pair, rew[:1], 6),
        (pair[:, :-1], rew, 6),
        (np.where(np.eye(2, D) > 0, np.nan, pair), rew, 6),
        (pair, np.array([1.0, np.inf]), 6),
        (pair, ["a", "b"], 6),
    ]
    for p, r, e in bad:
        with pytest.raises((ValueError, TypeError)):
            c.teach(p, r, e, verified=True)
    with pytest.raises(TypeError):
        c.teach(pair, rew, 6, verified=1)
    assert np.array_equal(snap, c.weights()) and c.count == count
    assert c.teach(pair, rew, 6, verified=True) == 1  # a failed call consumed nothing

    menus, anchors = _menus(np.random.default_rng(12))
    for args in [
        (menus[:3], anchors[:3], 10, "joint"),
        (menus, anchors[:7], 10, "joint"),
        (menus, anchors, 10, "nope"),
        (menus, anchors, 6, "joint"),  # not after the last taught event
        (menus, anchors, -1, "joint"),
        (menus, [len(m) for m in menus], 10, "joint"),
        ([m[:1] for m in menus], [0] * 8, 10, "joint"),
        ([m[:, :-1] for m in menus], anchors, 10, "joint"),
        ([], [], 10, "joint"),
    ]:
        with pytest.raises(ValueError):
            c.choose(*args)
    with pytest.raises(ValueError):
        Committee(-1)
    with pytest.raises(ValueError):
        Committee(0, members=0)
