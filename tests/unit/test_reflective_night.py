import json

import numpy as np
import pytest

from lab.reflective_replay import dynamics, night

NOM = night.NOMINAL


def make(seed=0, offsets=((0, 1, 0.35), (2, 2, -0.35))):
    """Synthetic fixture built here, not from the simulator module; the night code never sees `truth`."""
    rng = np.random.default_rng(seed)
    truth = NOM + rng.normal(0, 0.03, (3, 4))
    priors = np.repeat(NOM[None], 2, axis=0)
    for k, (row, col, d) in enumerate(offsets):
        priors[k, row, col] += d
    cmd = np.linspace(-1, 1, 9)

    def states(n):
        s = rng.uniform(-1, 1, (n, 5))
        s[:, 2] = rng.choice(cmd, n)
        return s

    s = states(64)
    x = dynamics.phi(s[:, 0], s[:, 1]) @ truth[0] + rng.normal(0, 0.04, 64)
    y = dynamics.phi(s[:, 2], s[:, 3]) @ truth[1] + rng.normal(0, 0.04, 64)
    z = dynamics.phi(x, y) @ truth[2] + rng.normal(0, 0.04, 64)
    wake = np.column_stack([s, x, y, z])
    base = states(256)
    comp = base.copy()
    cols = rng.integers(0, 5, 256)
    comp[np.arange(256), cols] = np.where(cols == 2, -base[:, 2] - 0.1, -base[np.arange(256), cols] - 0.013)
    return priors, wake, np.vstack([base, comp])


def with_goal(props, goal):
    """Constant goal on every row; companions that varied the goal vary w instead, keeping one change per pair."""
    out = props.copy()
    moved = out[256:, 4] != out[:256, 4]
    out[256:][moved, 4] = out[:256][moved, 4]
    out[256:][moved, 1] = out[:256][moved, 1] + 0.1
    out[:, 4] = goal
    return out


def run(seed=0, rng_seed=1, **kw):
    priors, wake, props = make(seed, **kw)
    return priors, wake, props, night.rehearse(priors, wake, props, np.random.default_rng(rng_seed))


def test_api_keys_shapes_and_json():
    _, _, _, (models, info) = run()
    assert tuple(models) == night.MODELS
    assert all(m.shape == (2, 3, 4) and np.isfinite(m).all() for m in models.values())
    json.dumps(info)
    assert set(info["indices"]) == set(night.ARMS) and len(night.ARMS) == 10
    assert len(info["diagnosed"]) == 2 and all(d in (0, 1, 2) for d in info["diagnosed"])
    assert all(np.shape(v) == (2, 8) for v in info["indices"].values())


def test_budget_and_no_duplicate_choices():
    _, _, _, (_, info) = run()
    for arm, rows in info["indices"].items():
        for row in rows:
            assert len(set(row)) == 8, arm
            limit = 64 if info["index_space"][arm] == "wake" else 512
            assert 0 <= min(row) and max(row) < limit
    for arm in ("contrast", "boundary"):
        for row in info["indices"][arm]:
            pairs = {i % 256 for i in row}
            assert len(pairs) == 4 and sorted(row[::2]) == [i % 256 for i in row[::2]] or len(pairs) == 4


def test_deterministic_and_independent_selection_shared():
    a = run()[3]
    b = run()[3]
    assert a[1] == b[1]
    for k in night.MODELS:
        np.testing.assert_array_equal(a[0][k], b[0][k])
    idx = a[1]["indices"]
    for arm in ("positive", "observed", "random", "contrast", "boundary"):
        assert idx[arm][0] == idx[arm][1]
    assert idx["partner"] == [idx["own"][1], idx["own"][0]]
    assert idx["self_confirm"] == idx["own"]


def test_learner_independent_choices_do_not_depend_on_priors():
    priors, wake, props = make()
    other = priors + 0.05 * np.arange(24).reshape(2, 3, 4)
    a = night.rehearse(priors, wake, props, np.random.default_rng(3))[1]["indices"]
    b = night.rehearse(other, wake, props, np.random.default_rng(3))[1]["indices"]
    for arm in ("positive", "observed", "random", "contrast", "boundary"):
        assert a[arm] == b[arm]


def test_self_confirmation_preserves_start_and_base_is_prior():
    priors, _, _, (models, _) = run()
    np.testing.assert_allclose(models["self_confirm"], priors, atol=1e-10)
    np.testing.assert_array_equal(models["base"], priors)
    assert not np.allclose(models["own"], priors)


def test_reconstruction_and_full_use_the_waking_log():
    priors, wake, _, (models, _) = run()
    recon = dynamics.fit(NOM, wake, 1.0)
    np.testing.assert_allclose(models["reconstruction"], np.stack([recon, recon]))
    np.testing.assert_allclose(models["full"][1], dynamics.fit(priors[1], wake, 2.0))


def test_signed_split_half_diagnostic_localizes_and_sign_matters():
    _, _, _, (_, info) = run(offsets=((0, 1, 0.35), (2, 2, -0.35)))
    assert info["diagnosed"] == [0, 2]
    bias = np.array(info["local_bias"])
    assert bias[0].argmax() == 0 and bias[1].argmax() == 2


def test_paired_exchange_equivariance():
    priors, wake, props = make()
    m, i = night.rehearse(priors, wake, props, np.random.default_rng(4))
    ms, is_ = night.rehearse(priors[::-1], wake, props, np.random.default_rng(4))
    for arm in ("own", "endpoint", "adversarial", "partner", "self_confirm"):
        assert is_["indices"][arm] == i["indices"][arm][::-1]
        np.testing.assert_allclose(ms[arm], m[arm][::-1], atol=1e-12)
    assert is_["diagnosed"] == i["diagnosed"][::-1]


def test_ties_are_stable_by_index():
    assert night._order([1, 2, 2, 0, 2]).tolist() == [1, 2, 4, 0, 3]
    priors, wake, props = make()
    props = with_goal(props, 0.0)  # identical goals add exact ties in margins; selection must stay valid and repeatable
    a = night.rehearse(priors, wake, props, np.random.default_rng(0))[1]["indices"]
    b = night.rehearse(priors, wake, props, np.random.default_rng(0))[1]["indices"]
    assert a == b


def test_positive_shortage_cycles_and_reports():
    priors, wake, props = make()
    wake = wake.copy()
    wake[:, 7] = wake[:, 4] + 1.0  # nothing succeeds
    wake[[3, 9], 7] = wake[[3, 9], 4]
    m, info = night.rehearse(priors, wake, props, np.random.default_rng(0))
    assert info["n_wake_success"] == 2 and info["shortage"]["positive"] == 6
    assert set(info["indices"]["positive"][0]) == {3, 9}
    assert np.isfinite(m["positive"]).all()


def test_no_successful_waking_row_fails_loud():
    priors, wake, props = make()
    wake = wake.copy()
    wake[:, 7] = wake[:, 4] + 1.0
    with pytest.raises(ValueError, match="no successful"):
        night.rehearse(priors, wake, props, np.random.default_rng(0))


def test_pair_shortages_are_filled_not_dropped():
    priors, wake, props = make()
    props = with_goal(props, 99.0)  # every reconstructed forecast misses: no crossing pair exists
    _, info = night.rehearse(priors, wake, props, np.random.default_rng(0))
    assert info["shortage"]["contrast_pairs"] == info["shortage"]["boundary_pairs"] == 4
    assert all(len(set(r)) == 8 for r in info["indices"]["contrast"] + info["indices"]["boundary"])
    assert info["shortage"]["adversarial"] == [8, 8]  # learner predicts no success; filled by disagreement


def test_boundary_takes_smallest_changes_among_crossings():
    priors, wake, props = make()
    _, info = night.rehearse(priors, wake, props, np.random.default_rng(0))
    if info["shortage"]["boundary_pairs"]:
        pytest.skip("fixture has too few crossings")
    change = np.abs(props[256:] - props[:256]).sum(axis=1)
    got = sorted(change[np.array(info["indices"]["boundary"][0][::2])])
    recon = dynamics.fit(NOM, wake, 1.0)
    ok = np.abs(dynamics.predict(recon, props)[:, 2] - props[:, 4]) <= dynamics.TOL
    cross = np.flatnonzero(ok[:256] != ok[256:])
    assert got == sorted(np.sort(change[cross])[:4])


def test_invalid_inputs_fail_loud():
    priors, wake, props = make()
    g = np.random.default_rng(0)
    with pytest.raises(ValueError):
        night.rehearse(priors[:1], wake, props, g)
    with pytest.raises(ValueError):
        night.rehearse(priors, wake[:63], props, g)
    with pytest.raises(ValueError):
        night.rehearse(priors, wake, props[:511], g)
    bad = wake.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        night.rehearse(priors, bad, props, g)
    noop = props.copy()
    noop[256] = noop[0]
    with pytest.raises(ValueError, match="exactly one"):
        night.rehearse(priors, wake, noop, g)
    with pytest.raises(TypeError):
        night.rehearse(priors, wake, props, 0)
