"""Synthetic scalar-reference tests for scoped evidence retirement (no worlds, no rollouts)."""

import numpy as np
import pytest

from lab.scoped_retirement.run import choose, step

N_SCOPES = 12
GLOBAL_DECAY = 0.5 ** (1 / 64)  # half-life 64 arrivals
LOCAL_DECAY = 0.5 ** (1 / (64 / 12))  # half-life 64/12 same-scope arrivals
CUMULATIVE, GLOBAL, LOCAL = 0, 1, 2


# ----------------------------------------------------------------------------------------------
# Scalar references: plain Python loops over one process, one clock, one scope, one signal.
# ----------------------------------------------------------------------------------------------
def ref_step(ev, scope, order, action, reward):
    """ev[clock][scope][signal] nested lists of floats, updated in place."""
    signal = [j for j in range(3) if order[j] == action]
    assert len(signal) == 1
    signal = signal[0]
    for s in range(N_SCOPES):  # global clock: every scope ages on every row
        for j in range(3):
            ev[GLOBAL][s][j] *= GLOBAL_DECAY
    for j in range(3):  # local clock: only the observed scope ages
        ev[LOCAL][scope][j] *= LOCAL_DECAY
    for clock in range(3):  # all clocks credit the observed signal only
        ev[clock][scope][signal] += 1.0 if reward else -1.0


def ref_pick(row, hurdle):
    best = 0
    for j in (1, 2):  # strict > keeps the smaller index on ties
        if row[j] > row[best]:
            best = j
    if hurdle and row[best] - row[0] < 2:
        return 0
    return best


def ref_choose(ev):
    out = [[0] * N_SCOPES]
    for hurdle in (True, False):
        for clock in range(3):
            out.append([ref_pick(ev[clock][s], hurdle) for s in range(N_SCOPES)])
    return out


def blank():
    return [[[0.0] * 3 for _ in range(N_SCOPES)] for _ in range(3)]


def to_ref(arr):
    return arr.tolist()


def random_log(rng, n, steps):
    scopes = rng.integers(N_SCOPES, size=(steps, n))
    orders = rng.random((steps, n, 3)).argsort(-1)
    actions = rng.integers(3, size=(steps, n))
    rewards = rng.random((steps, n)) < 0.5
    return scopes, orders, actions, rewards


# ----------------------------------------------------------------------------------------------
# step
# ----------------------------------------------------------------------------------------------
def test_step_mutates_in_place_and_credits_only_observed_scope_and_signal():
    ev = np.zeros((1, 3, N_SCOPES, 3))
    alias = ev
    step(ev, np.array([4]), np.array([[0, 1, 2]]), np.array([2]), np.array([True]))
    assert ev is alias
    expected = np.zeros_like(ev)
    expected[0, :, 4, 2] = 1.0
    np.testing.assert_array_equal(ev, expected)


def test_step_failure_subtracts_one_on_every_clock():
    ev = np.zeros((1, 3, N_SCOPES, 3))
    step(ev, np.array([0]), np.array([[0, 1, 2]]), np.array([1]), np.array([False]))
    expected = np.zeros_like(ev)
    expected[0, :, 0, 1] = -1.0
    np.testing.assert_array_equal(ev, expected)


@pytest.mark.parametrize(
    "order, action, signal",
    [
        ([1, 2, 0], 1, 0),  # order[0]==1; the inverse reading order[action] would give 2
        ([1, 2, 0], 2, 1),  # inverse reading gives 0
        ([1, 2, 0], 0, 2),  # inverse reading gives 1
        ([2, 0, 1], 2, 0),
        ([2, 0, 1], 0, 1),
        ([2, 0, 1], 1, 2),
        ([0, 2, 1], 2, 1),  # self-inverse transposition
        ([2, 1, 0], 0, 2),
    ],
)
def test_order_maps_signal_to_action(order, action, signal):
    ev = np.zeros((1, 3, N_SCOPES, 3))
    step(ev, np.array([7]), np.array([order]), np.array([action]), np.array([True]))
    got = np.argwhere(ev != 0)
    assert sorted(set(got[:, 1])) == [0, 1, 2]
    assert set(got[:, 3]) == {signal}
    assert set(got[:, 2]) == {7}
    np.testing.assert_array_equal(ev[0, :, 7, signal], [1.0, 1.0, 1.0])
    assert ev.sum() == 3.0


def test_same_action_follows_different_signal_when_permutation_changes():
    """The logged action token alone must not identify the signal."""
    ev = np.zeros((1, 3, N_SCOPES, 3))
    orders = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 1, 2], [2, 0, 1]]
    seen = []
    for order in orders:
        before = ev[0, CUMULATIVE, 3].copy()
        step(ev, np.array([3]), np.array([order]), np.array([1]), np.array([True]))
        delta = ev[0, CUMULATIVE, 3] - before
        seen.append(int(delta.argmax()))
    assert seen == [1, 0, 2, 1, 2]


def test_global_decay_ages_all_scopes_but_cumulative_and_local_do_not():
    ev = np.zeros((1, 3, N_SCOPES, 3))
    ev[0, :, 0, 0] = 8.0
    order = np.array([[0, 1, 2]])
    for _ in range(64):  # observe other scope with reward and signal 2 repeatedly
        step(ev, np.array([1]), order, np.array([2]), np.array([True]))
    assert ev[0, CUMULATIVE, 0, 0] == 8.0
    assert ev[0, LOCAL, 0, 0] == 8.0  # scope 0 never observed: no local aging
    assert ev[0, GLOBAL, 0, 0] == pytest.approx(4.0, rel=1e-12)  # one global half-life


def test_local_decay_depends_on_scope_own_arrivals_only():
    ev = np.zeros((1, 3, N_SCOPES, 3))
    ev[0, :, 0, 0] = 8.0
    order = np.array([[0, 1, 2]])
    step(ev, np.array([0]), order, np.array([1]), np.array([True]))  # signal 1 gets +1
    assert ev[0, LOCAL, 0, 0] == pytest.approx(8.0 * LOCAL_DECAY, rel=1e-12)
    assert ev[0, GLOBAL, 0, 0] == pytest.approx(8.0 * GLOBAL_DECAY, rel=1e-12)
    assert ev[0, CUMULATIVE, 0, 0] == 8.0
    assert ev[0, LOCAL, 0, 1] == 1.0
    # decay applied before the new observation is added, so the new row is undecayed
    assert ev[0, GLOBAL, 0, 1] == 1.0


def test_equal_activity_makes_local_and_global_decay_match():
    """With uniform round-robin over 12 scopes the two clocks have equal time constants."""
    ev = np.zeros((1, 3, N_SCOPES, 3))
    ev[0, :, :, 0] = 16.0
    order = np.array([[0, 1, 2]])
    for t in range(12 * 16):  # every scope observed 16 times, 192 arrivals; update signal 1
        step(ev, np.array([t % 12]), order, np.array([1]), np.array([True]))
    # scope 0's signal-0 mass: global decays 192 arrivals, local decays 16 own arrivals
    assert ev[0, GLOBAL, 0, 0] == pytest.approx(16.0 * 0.5**3, rel=1e-12)
    assert ev[0, LOCAL, 0, 0] == pytest.approx(16.0 * LOCAL_DECAY**16, rel=1e-12)
    assert ev[0, GLOBAL, 0, 0] == pytest.approx(ev[0, LOCAL, 0, 0], rel=1e-12)


def test_processes_are_independent_even_with_shared_scope_ids():
    rng = np.random.default_rng(1)
    n, steps = 5, 40
    scopes, orders, actions, rewards = random_log(rng, n, steps)
    scopes[:, :] = scopes[:, :1]  # identical scope in every process
    joint = np.zeros((n, 3, N_SCOPES, 3))
    for t in range(steps):
        step(joint, scopes[t], orders[t], actions[t], rewards[t])
    for p in range(n):
        alone = np.zeros((1, 3, N_SCOPES, 3))
        for t in range(steps):
            step(alone, scopes[t, p : p + 1], orders[t, p : p + 1], actions[t, p : p + 1], rewards[t, p : p + 1])
        np.testing.assert_allclose(joint[p], alone[0], rtol=1e-12, atol=1e-12)


def test_step_matches_scalar_reference_over_long_random_log():
    rng = np.random.default_rng(2)
    n, steps = 6, 300
    scopes, orders, actions, rewards = random_log(rng, n, steps)
    ev = np.zeros((n, 3, N_SCOPES, 3))
    ref = [blank() for _ in range(n)]
    for t in range(steps):
        step(ev, scopes[t], orders[t], actions[t], rewards[t])
        for p in range(n):
            ref_step(ref[p], int(scopes[t, p]), orders[t, p].tolist(), int(actions[t, p]), bool(rewards[t, p]))
        if t % 50 == 49 or t == steps - 1:
            np.testing.assert_allclose(ev, np.array(ref), rtol=1e-10, atol=1e-10)


def test_integer_reward_zero_one_equals_boolean():
    rng = np.random.default_rng(3)
    scopes, orders, actions, rewards = random_log(rng, 4, 30)
    a = np.zeros((4, 3, N_SCOPES, 3))
    b = np.zeros_like(a)
    for t in range(30):
        step(a, scopes[t], orders[t], actions[t], rewards[t])
        step(b, scopes[t], orders[t], actions[t], rewards[t].astype(int))
    np.testing.assert_array_equal(a, b)


# ----------------------------------------------------------------------------------------------
# choose
# ----------------------------------------------------------------------------------------------
def make_evidence(rows):
    """rows: dict {(clock, scope): [e0, e1, e2]} -> (1,3,12,3) evidence."""
    ev = np.zeros((1, 3, N_SCOPES, 3))
    for (clock, scope), vals in rows.items():
        ev[0, clock, scope] = vals
    return ev


def test_choose_shape_dtype_and_policy_order():
    ev = np.zeros((2, 3, N_SCOPES, 3))
    # scope 0 has a distinct winner per clock, each clearing the hurdle
    ev[:, CUMULATIVE, 0] = [0, 5, 0]
    ev[:, GLOBAL, 0] = [0, 0, 5]
    ev[:, LOCAL, 0] = [-5, -5, 0]  # winner 2, gain 5 vs default -5
    out = choose(ev)
    assert out.shape == (2, 7, N_SCOPES)
    assert np.issubdtype(out.dtype, np.integer)
    # default, cumulative, global, local, cumulative0, global0, local0
    assert out[0, :, 0].tolist() == [0, 1, 2, 2, 1, 2, 2]
    assert (out[:, 0] == 0).all()
    assert (out[:, :, 1:] == 0).all()  # all-zero evidence picks default everywhere


@pytest.mark.parametrize(
    "vals, hurdle_pick, zero_pick",
    [
        ([0, 1, 0], 0, 1),  # gain 1 < 2
        ([0, 2, 0], 1, 1),  # gain exactly 2 passes (at least two)
        ([0, 1.9999999, 0], 0, 1),
        ([0, 0, 2], 2, 2),
        ([3, 4, 4], 0, 1),  # gain 1; tie among non-defaults goes to smaller index
        ([0, 3, 3], 1, 1),  # tie: smaller index first even when hurdle passed
        ([0, 3, 3.0000001], 2, 2),
        ([1, 1, 1], 0, 0),  # all tied: default
        ([2, 2, 0], 0, 0),  # default ties with leader: smaller index (default)
        ([0, 2, 2], 1, 1),
        ([3, 5, 4], 1, 1),  # gain over default is 2, not over runner-up
        ([3, 4.5, 4], 0, 1),
        ([-3, -1, -2], 1, 1),  # negative evidence: -1 beats default -3 by exactly 2
        ([-3, -1.5, -2], 0, 1),
        ([-1, -5, -5], 0, 0),
        ([5, 6, 8], 2, 2),  # gain 3
        ([5, 6, 6.5], 0, 2),
    ],
)
def test_choose_hurdle_and_tie_cases_on_every_clock(vals, hurdle_pick, zero_pick):
    for clock in range(3):
        ev = make_evidence({(clock, 5): vals})
        out = choose(ev)[0]
        for k in range(3):
            if k == clock:
                assert out[1 + k, 5] == hurdle_pick
                assert out[4 + k, 5] == zero_pick
            else:
                assert out[1 + k, 5] == 0
                assert out[4 + k, 5] == 0


def test_choose_does_not_mutate_evidence():
    rng = np.random.default_rng(4)
    ev = rng.integers(-4, 5, size=(3, 3, N_SCOPES, 3)).astype(float)
    snapshot = ev.copy()
    choose(ev)
    np.testing.assert_array_equal(ev, snapshot)


def test_choose_matches_scalar_reference_on_integer_grid_with_many_ties():
    rng = np.random.default_rng(5)
    ev = rng.integers(-3, 4, size=(40, 3, N_SCOPES, 3)).astype(float)  # ties and gains of exactly 2
    got = choose(ev)
    for p in range(ev.shape[0]):
        assert got[p].tolist() == ref_choose(to_ref(ev[p]))


def test_choose_matches_scalar_reference_on_half_integer_grid():
    rng = np.random.default_rng(6)
    ev = rng.integers(-8, 9, size=(40, 3, N_SCOPES, 3)) / 2.0
    got = choose(ev)
    for p in range(ev.shape[0]):
        assert got[p].tolist() == ref_choose(to_ref(ev[p]))


def test_end_to_end_step_then_choose_matches_reference_with_changing_permutations():
    rng = np.random.default_rng(7)
    n, steps = 8, 250
    scopes, orders, actions, rewards = random_log(rng, n, steps)
    ev = np.zeros((n, 3, N_SCOPES, 3))
    ref = [blank() for _ in range(n)]
    for t in range(steps):
        step(ev, scopes[t], orders[t], actions[t], rewards[t])
        for p in range(n):
            ref_step(ref[p], int(scopes[t, p]), orders[t, p].tolist(), int(actions[t, p]), bool(rewards[t, p]))
        if (t + 1) % 25:
            continue
        np.testing.assert_allclose(ev, np.array(ref), rtol=1e-10, atol=1e-10)
        got = choose(ev)  # reference picks are taken from the implementation's evidence: no float flips
        for p in range(n):
            assert got[p].tolist() == ref_choose(to_ref(ev[p]))


def test_decay_moves_winner_only_on_clocks_that_forget():
    """A scope with old positive evidence then a long stretch elsewhere: only global retires it."""
    ev = np.zeros((1, 3, N_SCOPES, 3))
    ev[0, :, 0, 1] = 3.0  # old evidence for signal 1 in scope 0 on every clock
    order = np.array([[0, 1, 2]])
    for _ in range(64 * 3):  # three global half-lives of work in scope 1 only
        step(ev, np.array([1]), order, np.array([0]), np.array([True]))
    out = choose(ev)[0]
    assert ev[0, GLOBAL, 0, 1] == pytest.approx(3.0 / 8, rel=1e-12)
    assert out[1, 0] == 1  # cumulative retains
    assert out[3, 0] == 1  # local retains (scope 0 saw no arrivals)
    assert out[2, 0] == 0  # global fell below the hurdle: back to default
    assert out[5, 0] == 1  # without hurdle, global still prefers signal 1
