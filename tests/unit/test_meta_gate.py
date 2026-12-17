import numpy as np

from lab.meta_gate import run


def test_old_fit_jobs_hidden_from_utility():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(48, 36))
    w = rng.normal(size=(1, 6, 37))
    y = rng.integers(2, 20, size=(48, 2))
    log = [{"uniform.16": {"indices": list(range(16))}}]
    a, _ = run.fit(x, y, w, log, True)
    y[:16] = [99, 1]
    b, _ = run.fit(x, y, w, log, True)
    for k in ("value", "shuffled", "accept"):
        np.testing.assert_array_equal(a[k], b[k])


def test_no_support_prevents_override():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(48, 36))
    w = rng.normal(size=(1, 6, 37))
    w[0, 4, :] = 0
    w[0, 4, -1] = -5
    y = rng.integers(2, 20, size=(48, 2))
    t, _ = run.fit(x, y, w, [{"uniform.16": {"indices": list(range(16))}}], True)
    z = run.predict(x, w, t)
    for k in ("validation", "domain", "refit", "value", "shuffled"):
        np.testing.assert_array_equal(z[k], z["old"])
