import numpy as np

from lab.attempt_order import run


def test_no_target_access_before_charge():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(20, 7))
    t = rng.integers(0, 4, len(x))
    queries = []

    def ask(i, j):
        queries.append((i, j))
        return t[i] == j

    v = run.acquire(x, 0, True, ask)
    ix, labels, ts = run.decode(v, 0)
    np.testing.assert_array_equal(labels, t[ix])
    assert len(set(queries)) == len(queries) == ts[-1]
    t[ix[5:]] = (t[ix[5:]] + 1) % 4
    np.testing.assert_array_equal(run.acquire(x, 0, True, ask)[:5], v[:5])


def test_budget_isolation():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(32, 10))
    t = rng.integers(0, 4, len(x))
    a = run.acquire(x, 0, True, lambda i, j: t[i] == j)
    b = a.copy()
    b[-1] = [4, -1, -1]
    coef, count = run.fit(x, np.stack([a, b]))
    assert count[0, 0] <= 8
    np.testing.assert_allclose(coef[0, 0], coef[1, 0])
    assert count[0, -1] == len(x)
