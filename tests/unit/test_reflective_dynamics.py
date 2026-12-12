"""Synthetic-fixture tests for lab.reflective_replay.dynamics (seeds are not registered ones)."""

import numpy as np

from lab.reflective_replay import dynamics as d


def rng(seed=3):
    return np.random.default_rng(np.random.SeedSequence([987, seed]))


def test_phi_predict_shapes_and_values():
    f = d.phi([2.0, 3.0], [5.0, 7.0])
    assert f.shape == (2, 4) and f.dtype == np.float64
    assert np.allclose(f[0], [1, 2, 5, 10])
    s = np.array([[0.5, -0.2, 0.25, 0.1, 0.0]])
    out = d.predict(d.NOMINAL, s)
    x = d.NOMINAL[0] @ d.phi(0.5, -0.2)[0]
    y = d.NOMINAL[1] @ d.phi(0.25, 0.1)[0]
    z = d.NOMINAL[2] @ d.phi(x, y)[0]
    assert out.shape == (1, 3) and np.allclose(out[0], [x, y, z])


def test_make_world_structure():
    truth, priors, inj, wake, prop = d.make_world(rng())
    assert truth.shape == (3, 4) and priors.shape == (2, 3, 4)
    assert inj.shape == (2,) and inj[0] != inj[1] and set(inj) <= {0, 1, 2}
    assert wake.shape == (64, 8) and prop.shape == (512, 5)
    for a in (truth, priors, wake, prop):
        assert np.isfinite(a).all() and a.dtype == np.float64
    for k, m in enumerate(inj):
        diff = priors[k] - d.NOMINAL
        assert np.count_nonzero(diff) == 1
        assert np.isclose(abs(diff[d.OFFSET_COEF[m]]), d.OFFSET)
    assert np.isin(wake[:, 2], d.COMMANDS).all() and np.isin(prop[:, 2], d.COMMANDS).all()
    assert np.abs(wake[:, [0, 1, 3, 4]]).max() <= 1


def test_companions_change_exactly_one_input_and_no_noops():
    for seed in range(20):
        _, _, _, _, prop = d.make_world(rng(seed))
        changed = (prop[:256] != prop[256:]).sum(axis=1)
        assert (changed == 1).all()
        assert len({tuple(r) for r in prop}) == 512


def test_world_deterministic_and_disjoint():
    a = d.make_world(rng(5))
    b = d.make_world(rng(5))
    for u, v in zip(a, b, strict=True):
        assert np.array_equal(u, v)
    _, _, _, wake, prop = a
    assert not {tuple(r) for r in wake[:, :5]} & {tuple(r) for r in prop}


def test_wake_follows_truth_up_to_process_noise():
    truth, _, _, wake, _ = d.make_world(rng(8))
    pred = d.predict(truth, wake[:, :5])
    assert np.abs(wake[:, 5] - pred[:, 0]).max() < 6 * d.PROCESS_NOISE
    assert np.abs(wake[:, 6] - pred[:, 1]).max() < 6 * d.PROCESS_NOISE


def test_fresh_test_varies_only_command():
    sc = d.fresh_test(rng())
    assert sc.shape == (128, 9, 5) and np.isfinite(sc).all()
    assert np.array_equal(sc[:, :, 2], np.tile(d.COMMANDS, (128, 1)))
    for c in (0, 1, 3, 4):
        assert (sc[:, :, c] == sc[:, :1, c]).all()
    _, _, _, wake, _ = d.make_world(rng())
    assert not {tuple(r[:2]) for r in sc[:, 0]} & {tuple(r[:2]) for r in wake[:, :2]}


def test_fit_recovers_and_penalty_limits():
    r = rng(11)
    truth = d.NOMINAL + r.normal(0, 0.1, (3, 4))
    s = np.stack([d._draw_column(r, c, 400) for c in range(5)], axis=1)
    x, y, z = d.predict(truth, s).T
    # use measured contact inputs: z must come from measured x, y (noise-free here)
    rec = np.column_stack([s, x, y, z])
    assert np.allclose(d.fit(d.NOMINAL, rec, 1e-9), truth, atol=1e-6)
    assert np.allclose(d.fit(d.NOMINAL, rec, 1e12), d.NOMINAL, atol=1e-6)


def test_fit_uses_measured_inputs_for_contact():
    s = np.array([[0.3, 0.1, 0.5, 0.2, 0.0]] * 5 + [[-0.4, 0.5, -0.5, 0.0, 0.1]] * 5)
    x, y = d.predict(d.NOMINAL, s)[:, :2].T
    xm, ym = x + 0.2, y - 0.1  # measured values differ from forecasts
    z = d.NOMINAL[2] @ d.phi(xm, ym).T
    rec = np.column_stack([s, xm, ym, z])
    # contact residual is zero against measured inputs; x/y modules are not
    out = d.fit(d.NOMINAL, rec, 1.0)
    assert np.array_equal(out[2], d.NOMINAL[2]) or np.allclose(out[2], d.NOMINAL[2], atol=1e-12)
    assert not np.allclose(out[0], d.NOMINAL[0])


def _confounded_pair():
    """Truth and a learner whose x and y errors cancel when u == v (w = p = 0)."""
    truth = np.zeros((3, 4))
    truth[0, 1] = 1.0
    truth[1, 1] = 1.0
    truth[2, 1] = 0.5
    truth[2, 2] = 0.5
    learner = truth.copy()
    learner[0, 1] += 0.4  # incoming motion overestimated
    learner[1, 1] -= 0.4  # own-command effect underestimated
    return truth, learner


def test_compensating_errors_hidden_by_confounded_action_break_under_do_u():
    truth, learner = _confounded_pair()
    v = np.linspace(-1, 1, 9)
    zeros = np.zeros_like(v)
    confounded = np.column_stack([v, zeros, v, zeros, zeros])  # u tied to v
    z_t, z_l = d.predict(truth, confounded)[:, 2], d.predict(learner, confounded)[:, 2]
    assert np.allclose(z_t, z_l, atol=1e-12)  # endpoint exactly right, internals wrong
    assert not np.allclose(d.predict(truth, confounded)[:, :2], d.predict(learner, confounded)[:, :2])
    do_u = np.column_stack([zeros + 0.5, zeros, v, zeros, zeros])  # intervene on u only
    err = d.predict(learner, do_u)[:, 2] - d.predict(truth, do_u)[:, 2]
    assert np.abs(err).max() > 0.15
    # with measured inputs the contact module is right; the x and y modules carry the errors
    rec = np.column_stack([confounded, d.predict(truth, confounded)])
    refit = d.fit(learner, rec, 1e-9)
    assert np.allclose(refit[2], learner[2], atol=1e-8)
    assert not np.allclose(refit[0], learner[0], atol=1e-3)
    assert not np.allclose(refit[1], learner[1], atol=1e-3)


def test_fitting_own_forecasts_is_a_no_op():
    r = rng(21)
    prior = d.NOMINAL.copy()
    prior[1, 1] += 0.35
    s = np.stack([d._draw_column(r, c, 40) for c in range(5)], axis=1)
    rec = np.column_stack([s, d.predict(prior, s)])
    assert np.allclose(d.fit(prior, rec, 2.0), prior, atol=1e-12)
    assert np.allclose(d.fit(prior, rec, 1e-6), prior, atol=1e-8)
