import runpy
from pathlib import Path

import numpy as np
import pytest

mod = runpy.run_path(str(Path(__file__).resolve().parents[2] / "lab/spikes/matched-bit-refit/fit.py"))


def test_reconstruct_only_paid_columns():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(32, 9))
    y = rng.normal(size=(7, 9))
    a = rng.integers(0, 4, len(x))
    t = rng.integers(0, 4, len(x))
    other = np.where(t == a, t, (t + 1 + (a == ((t + 1) % 4))) % 4)
    assert np.any(t != other)
    out = []
    for truth in (t, other):
        out.append(mod["partial"](x @ x.T, y @ x.T, a, (truth == a).astype(int)))
    for k in out[0]:
        np.testing.assert_array_equal(out[0][k], out[1][k])
    s = mod["targets"](a, (t == a).astype(int))
    m = s.mean(0)
    np.testing.assert_allclose(
        out[0]["uniform"], y @ np.linalg.solve(x.T @ x + 0.1 * np.eye(9), x.T @ (s - m)) + m, atol=1.0e-10
    )


def test_no_positive_and_bad_actions():
    z = mod["partial"](np.eye(4), np.eye(4), np.arange(4), np.zeros(4))
    np.testing.assert_array_equal(z["positive"], np.full((4, 4), 0.25))
    with pytest.raises(ValueError):
        mod["targets"](np.arange(5), np.zeros(5))
