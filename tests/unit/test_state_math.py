import numpy as np

from lab.state_math import run


def test_arithmetic_when_exact():
    a = np.array([[10.0, 4, 25], [20, 6, 60], [50, 6, 100]])
    state = np.array([13, 780, 24, 120])
    fields = np.stack([run.parser.engineer(np.r_[row, state]) for row in a])
    x, rec = run.engineer(a, fields)
    np.testing.assert_array_equal(rec, state)
    for arm in ("common", "pointwise", "common_direct"):
        np.testing.assert_allclose(x[arm], fields)
    np.testing.assert_allclose(x["legal_floor"][0], run.parser.engineer(np.r_[a[0], [6, 50, 1, 0]]))


def test_no_illegal_projection():
    a = np.array([[40.0, 4, 90], [10, 6, 15]])
    z = np.full((2, 17), -2.0)
    _, state = run.engineer(a, z)
    np.testing.assert_array_equal(state, [6, 40, 1, 0])


def test_constant_fields_cancel():
    a = np.array([[40.0, 4, 90], [10, 6, 15]])
    z = np.random.default_rng(0).normal(size=(2, 17))
    r, _ = run.engineer(a, z)
    for k in ["common_direct", "common", "legal_floor"]:
        np.testing.assert_allclose(r[k][0, run.STATE], r[k][1, run.STATE])
    assert not np.allclose(r["pointwise"][0, run.STATE], r["pointwise"][1, run.STATE])
