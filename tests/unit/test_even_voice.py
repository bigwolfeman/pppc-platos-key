import numpy as np
import pytest

from lab.even_voice import run


@pytest.mark.parametrize("kind", list(run.ARMS))
def test_compilation(kind):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(16, 128))
    y = rng.normal(size=8)
    q = rng.normal(size=(4, 128))
    w = run.fit(x, y, kind)

    def kernel(a, b):
        if kind != "raw":
            a, b = run.unit(a - x.mean(0)), run.unit(b - x.mean(0))
        gram = a @ b.T
        c, d = run.ARMS[kind]
        return gram * c + gram**2 * d

    inc = np.kron(np.eye(8), [[-1.0, 1.0]])
    gram = inc @ kernel(x, x) @ inc.T
    exact = kernel(q, x) @ inc.T @ np.linalg.solve(gram + np.eye(8) * gram.trace() / 8, y)
    np.testing.assert_allclose(run.score(w, q), exact, atol=1e-10)
    if kind == "even":
        np.testing.assert_allclose(run.score(w, q), run.score(w, 2 * w["center"] - q), atol=1e-10)
