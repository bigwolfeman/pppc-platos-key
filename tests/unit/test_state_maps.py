import json

import numpy as np
import pytest

from lab.state_map import maps

LAM = 0.01


def _data(n=40, dim=6, seed=0, noise=0.05):
    g = np.random.default_rng(seed)
    x = g.normal(size=(2 * n, dim)) * np.linspace(0.5, 2, dim) + 3.0
    w = g.normal(size=(dim, 17))
    y = (x - 3.0) @ w * np.linspace(1, 50, 17) + 7.0 + noise * g.normal(size=(2 * n, 17))
    return x, y


def _ridge_ref(a, b):
    """Reference: primal normal equations, independent of the module's primal/dual switch."""
    lam = LAM * np.sum(a**2) / len(a)
    return np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ b)


@pytest.mark.parametrize("n,dim", [(40, 6), (4, 30)])  # primal and dual branches
def test_learned_is_centered_ridge_with_free_intercept(n, dim):
    x, y = _data(n, dim)
    w = maps.fit(x, y)
    xc, yc = x - x.mean(0), y - y.mean(0)
    ref = xc @ _ridge_ref(xc, yc) + y.mean(0)
    assert np.allclose(maps.apply(w, x)["learned"], ref, rtol=1e-8, atol=1e-8)
    # equivalent to a ridge on [1, x] whose intercept is not penalized
    lam = LAM * np.sum(xc**2) / len(xc)
    a = np.hstack([np.ones((len(x), 1)), x])
    pen = lam * np.diag([0.0] + [1.0] * dim)
    sol = np.linalg.pinv(a.T @ a + pen) @ a.T @ y
    assert np.allclose(maps.apply(w, x)["learned"], a @ sol, rtol=1e-6, atol=1e-6)
    assert all(v.dtype == np.float64 for v in w.values())


def test_sham_permutes_target_pairs_and_keeps_pair_order():
    x, y = _data()
    n = len(x) // 2
    xc, yc = x - x.mean(0), y - y.mean(0)
    perm = np.random.default_rng(0).permutation(n)
    ys = yc.reshape(n, 2, 17)[perm].reshape(-1, 17)
    assert np.array_equal(ys[0::2], yc[0::2][perm]) and np.array_equal(ys[1::2], yc[1::2][perm])
    got = maps.apply(maps.fit(x, y), x)["sham"]
    assert np.allclose(got, xc @ _ridge_ref(xc, ys) + y.mean(0), atol=1e-8)
    assert not np.allclose(got, maps.apply(maps.fit(x, y), x)["learned"])


def test_contrast_is_ridge_on_differences_without_intercept():
    x, y = _data()
    xc, yc = x - x.mean(0), y - y.mean(0)
    d, t = xc[0::2] - xc[1::2], yc[0::2] - yc[1::2]
    got = maps.apply(maps.fit(x, y), x)["contrast"]
    assert np.allclose(got, xc @ _ridge_ref(d, t) + y.mean(0), atol=1e-8)
    # difference ridge: pair difference of predictions is the map applied to the difference
    assert np.allclose(got[0::2] - got[1::2], d @ _ridge_ref(d, t), atol=1e-8)
    # the difference matrix, not the row matrix, sets lambda
    assert not np.allclose(
        _ridge_ref(d, t), np.linalg.solve(xc.T @ xc + LAM * np.sum(xc**2) / len(xc) * np.eye(6), d.T @ t)
    )


def test_random_map_is_seeded_projection_and_ignores_targets():
    x, y = _data()
    a, b = maps.fit(x, y), maps.fit(x, y[::-1] * 3 + 1)
    assert np.array_equal(a["random"], b["random"])
    dim = x.shape[1]
    g = np.random.default_rng(0).standard_normal((dim, 17)) / np.sqrt(dim)
    assert np.allclose(maps.apply(a, x)["random"], (x - x.mean(0)) @ g)
    assert maps.apply(a, x)["random"].shape == (len(x), 17)


def test_apply_shapes_keys_and_strict_row_isolation():
    x, y = _data()
    w = maps.fit(x, y)
    held = np.random.default_rng(5).normal(size=(9, 6)) + 3.0
    full = maps.apply(w, held)
    assert tuple(full) == maps.KEYS and all(v.shape == (9, 17) for v in full.values())
    for rows in (slice(0, 1), slice(2, 5), slice(8, 9)):
        part = maps.apply(w, held[rows])
        assert all(
            np.allclose(part[k], full[k][rows], rtol=1e-12, atol=1e-12) for k in maps.KEYS
        )  # BLAS is not bitwise
    # changing other rows (or training data afterwards) cannot move a row's prediction
    other = held.copy()
    other[1:] += 100.0
    assert all(np.allclose(maps.apply(w, other)[k][0], full[k][0], rtol=1e-12, atol=1e-12) for k in maps.KEYS)
    x[:] = 0.0
    assert all(np.array_equal(maps.apply(w, held)[k], full[k]) for k in maps.KEYS)


def test_weights_hold_no_examples_and_survive_npz(tmp_path):
    x, y = _data(n=50, dim=6)
    w = maps.fit(x, y)
    assert all(v.size <= 6 * 17 for v in w.values())  # nothing grows with the number of training rows
    np.savez(tmp_path / "w.npz", **w)
    loaded = dict(np.load(tmp_path / "w.npz"))
    assert all(np.array_equal(maps.apply(loaded, x)[k], maps.apply(w, x)[k]) for k in maps.KEYS)


def test_no_target_leak_into_heldout_predictions():
    g = np.random.default_rng(1)
    xt, xh = g.normal(size=(400, 5)), g.normal(size=(400, 5))
    truth = np.zeros((5, 17))
    truth[:, :3] = g.normal(size=(5, 3))
    yt, yh = xt @ truth, xh @ truth
    w = maps.fit(xt, yt)
    p = maps.apply(w, xh)
    # held-out targets never enter apply: the signal is recovered and the shuffled-pair sham is not
    d_learn = maps.diagnostics(yh, p["learned"], [2] * 200)
    assert d_learn["groups"]["action"]["r2"] > 0.99
    assert maps.diagnostics(yh, p["sham"], [2] * 200)["groups"]["action"]["r2"] < 0.2
    # pure noise targets give no held-out skill: the map does not memorize labels
    noise = maps.fit(xt, g.normal(size=(400, 17)))
    r2 = maps.diagnostics(g.normal(size=(400, 17)), maps.apply(noise, xh)["learned"], [2] * 200)["r2"]
    assert max(r2) < 0.1
    # fit is deterministic and y of held-out rows is not an input to apply
    assert all(np.array_equal(w[k], maps.fit(xt, yt)[k]) for k in w)
    with pytest.raises(TypeError):
        maps.apply(w, xh, yh)


def test_constant_fields():
    x, y = _data()
    y[:, 4] = 2.5  # constant everywhere
    y[:, 5] = np.repeat(np.arange(len(y) // 2), 2) * 1.0  # constant within each pair, varying across
    w = maps.fit(x, y)
    p = maps.apply(w, x)
    assert all(np.allclose(p[k][:, 4], 2.5) for k in ("learned", "sham", "contrast"))
    d = maps.diagnostics(y, p["learned"], [2] * (len(y) // 2))
    assert d["mae"][4] < 1e-12 and d["r2"][4] is None and d["within_menu_r2"][4] is None
    assert d["within_menu_r2"][5] is None and d["r2"][5] is not None
    assert d["within_menu_r2"][0] is not None
    # constant-in-menu fields keep a real within-menu RMSE: the spread of predictions across options
    lab = np.repeat(np.arange(len(y) // 2), 2)
    spur = p["learned"][:, 5] - np.array([p["learned"][lab == i, 5].mean() for i in lab])
    assert d["within_menu_rmse"][5] > 0 and np.isclose(d["within_menu_rmse"][5], np.sqrt((spur**2).mean()))
    assert np.isclose(d["within_menu_rmse"][4], 0.0, atol=1e-9)  # exactly constant prediction here
    # a constant target with menu-varying predictions is not scored as zero error
    q = np.zeros((4, 17))
    q[:, 8] = [0.0, 2.0, 1.0, 1.0]
    c0 = maps.diagnostics(np.zeros((4, 17)), q, [2, 2])
    assert c0["within_menu_r2"][8] is None and np.isclose(c0["within_menu_rmse"][8], np.sqrt((1 + 1) / 4 * 1))
    assert np.isclose(c0["groups"]["state"]["within_menu_rmse"], np.sqrt(0.5 / 4))
    # a whole constant group still reports, with None where there is no variance
    c = maps.diagnostics(np.ones((4, 17)), np.zeros((4, 17)), [4])
    assert c["mae"] == [1.0] * 17 and c["r2"] == [None] * 17
    assert c["groups"]["state"] == {
        "fields": [7, 8, 9, 16],
        "r2": None,
        "within_menu_r2": None,
        "within_menu_rmse": 0.0,
        "sst_share": None,
    }


def test_diagnostics_values_groups_and_json():
    g = np.random.default_rng(3)
    y = g.normal(size=(7, 17)) * np.arange(1, 18) + 5
    pred = y + g.normal(size=y.shape)
    sizes = [3, 2, 2]
    d = maps.diagnostics(y, pred, sizes)
    assert json.loads(json.dumps(d, allow_nan=False)) == d
    assert np.allclose(d["mae"], np.abs(y - pred).mean(0))
    assert np.allclose(d["r2"], 1 - ((y - pred) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0))
    lab = np.repeat(np.arange(3), sizes)
    mc = np.array([y[lab == i].mean(0) for i in lab]), np.array([pred[lab == i].mean(0) for i in lab])
    ref = 1 - (((y - mc[0]) - (pred - mc[1])) ** 2).sum(0) / ((y - mc[0]) ** 2).sum(0)
    assert np.allclose(d["within_menu_r2"], ref)
    assert np.allclose(d["within_menu_rmse"], np.sqrt((((y - mc[0]) - (pred - mc[1])) ** 2).mean(0)))
    assert maps.ACTION + maps.STATE + maps.INTERACTION == (*range(7), 7, 8, 9, 16, *range(10, 16))
    for name, idx in (("action", range(7)), ("state", (7, 8, 9, 16)), ("interaction", range(10, 16))):
        i = list(idx)
        gr = d["groups"][name]
        assert gr["fields"] == i
        assert np.isclose(gr["r2"], 1 - ((y - pred)[:, i] ** 2).sum() / ((y - y.mean(0))[:, i] ** 2).sum())
        assert np.isclose(
            gr["within_menu_r2"], 1 - (((y - mc[0]) - (pred - mc[1]))[:, i] ** 2).sum() / ((y - mc[0])[:, i] ** 2).sum()
        )
    assert np.isclose(sum(v["sst_share"] for v in d["groups"].values()), 1.0)
    assert maps.diagnostics(y, y, sizes)["r2"] == [1.0] * 17


@pytest.mark.parametrize("sizes", [[3, 3], [0, 7], [7.0], [True, 6], [-1, 8]])
def test_diagnostics_rejects_bad_groups(sizes):
    with pytest.raises(ValueError):
        maps.diagnostics(np.zeros((7, 17)), np.zeros((7, 17)), sizes)


def test_fit_fails_loud_on_bad_input():
    x, y = _data()
    for bx, by in (
        (x[:-1], y[:-1]),
        (x, y[:, :16]),
        (x[:-2], y),
        (np.zeros_like(x), y),
        (x * np.nan, y),
        (x, y * np.inf),
    ):
        with pytest.raises(ValueError):
            maps.fit(bx, by)
    with pytest.raises(ValueError):
        maps.apply(maps.fit(x, y), x[:, :5])
