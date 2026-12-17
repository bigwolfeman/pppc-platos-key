import numpy as np

from lab.paired_route.run import deploy, fit, predict


def test_known_branch_no_extra_rows():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(16, 6, 12))
    w = {
        "mean": np.zeros(12),
        "basis": rng.normal(size=(12, 4)),
        "bias": np.zeros(4),
        "s_translated": 1.0,
        "m_translated": np.zeros(4),
    }
    r = {"translated.contrast": rng.normal(size=(1, 5))}
    t = fit(x, w, r)
    q = rng.normal(size=x.shape)
    a, b = predict(q, t, w, r)
    for i, j in np.ndindex(16, 6):
        gate, score = deploy(q[i, j], t["models"][0])
        assert gate == b["switch"][i, j]
        np.testing.assert_allclose(score, a["switch"][i, j], atol=1e-9)


def test_only_pair_and_reference_supervise():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(16, 6, 12))
    w = {
        "mean": np.zeros(12),
        "basis": rng.normal(size=(12, 4)),
        "bias": np.zeros(4),
        "s_translated": 1.0,
        "m_translated": np.zeros(4),
    }
    r = {"translated.contrast": rng.normal(size=(1, 5))}
    a = fit(x, w, r)
    x[:, [1, 3, 4]] *= 555
    b = fit(x, w, r)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
