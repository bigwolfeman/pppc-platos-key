import numpy as np

from lab.blind_bridge import run


def test_exclusion_before_fit():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(9, 32, 20))
    w = {"bias": np.ones(4), "mean": np.zeros(20), "basis": rng.normal(size=(20, 4))}
    tr = np.ones((9, 5, 4))
    first = run.fit(x, w, tr)
    x[4] *= 100
    second = run.fit(x, w, tr)
    np.testing.assert_array_equal(first["global"][2], second["global"][2])
    assert np.max(abs(first["global"][-1] - second["global"][-1])) > 0.001
    allowed = [i for i in range(9) if i != 4]
    assert 4 not in run.near(x[4], second, allowed)


def test_affine():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(50, 4))
    y = rng.normal(size=(50, 2))
    w = run.ridge(x, y)
    a = x - x.mean(0)
    ref = np.linalg.solve(a.T @ a + np.eye(4) * 0.01 * np.sum(a * a) / 50, a.T @ (y - y.mean(0)))
    np.testing.assert_allclose(w[:-1], ref, atol=1.0e-10)
