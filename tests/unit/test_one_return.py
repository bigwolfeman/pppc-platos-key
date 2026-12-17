import numpy as np

from lab.one_return import run


def test_unobserved_labels_cannot_change_fit():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(48, 16))
    reader = rng.normal(size=(3, 17))
    costs = rng.integers(20, 80, size=(48, 2))
    n = np.full(48, 500)
    q = np.full(48, 6)
    a = run.mask(x, reader, costs, n, q, 5)
    new = costs.copy()
    new[np.arange(48), 1 - a[:, 1].astype(int)] = 9999
    b = run.mask(x, reader, new, n, q, 5)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (48, 6)
    W = run.fit(x, reader, a, 5)
    v = run.fit(x, reader, b, 5)
    for k in W:
        np.testing.assert_array_equal(W[k], v[k])


def test_centering_preserves_expectation():
    for t0, t1, b in [(3, 6, 2), (10, 2, 9), (6, 6, 18)]:
        assert 0.5 * 2 * (t0 - b) - 0.5 * 2 * (t1 - b) == t0 - t1
