import numpy as np

from lab.scoped_retirement.replacement import smoke, update


def test_probability_space_reference():
    rng = np.random.default_rng(874567)
    logp = np.full((1, 12, 2, 3), -np.log(3.0))
    active = np.zeros((1, 12), int)
    p = np.full((12, 2, 3), 1 / 3)
    keep = [0] * 12
    for _ in range(400):
        i = rng.integers(12)
        o = rng.permutation(3)
        a = rng.integers(3)
        success = bool(rng.integers(2))
        update(logp, active, np.array([i]), o[None], np.array([a]), np.array([success]))
        for j, h in enumerate((0, 1 / 64)):
            p[i, j] = (1 - h) * p[i, j] + h / 3
            for k in range(3):
                p[i, j, k] *= 0.85 if ((o[k] == a) == success) else 0.15
            p[i, j] /= sum(p[i, j])
        best = int(p[i, 1].argmax())
        if p[i, 1, best] >= 4 * p[i, 1, keep[i]]:
            keep[i] = best
        np.testing.assert_allclose(np.exp(logp[0]), p, rtol=1e-11)
        np.testing.assert_array_equal(active[0], keep)


def test_regression_controls():
    smoke()
