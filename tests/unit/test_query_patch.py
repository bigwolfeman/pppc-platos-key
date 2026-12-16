import numpy as np
import torch

from lab.query_patch import patch


def test_minimal_write():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(24, 15))
    y = (x[:, 7] > 0).astype(float)
    m = rng.normal(size=24)
    w, (first, last, g, _) = patch.solve(x, y, m)
    assert g < 1.0e-6 and last < first
    np.testing.assert_allclose(x.T @ (1 / (1 + np.exp(-x @ w - m)) - y) + 0.1 * w, 0, atol=1.0e-6)


def test_restore_and_replay():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(128, 128))
    f = rng.normal(size=(128, 4))
    h = torch.from_numpy(rng.normal(size=x.shape)).bfloat16()
    head = torch.from_numpy(rng.normal(size=(2, 128)) / 5).bfloat16()
    m = (h.float() @ (head.float()[1] - head.float()[0])).double().numpy()
    y = (x[-24:, 0] > 0).astype(float)
    w, _ = patch.train(x, f, m, y, 104)
    s, d, e = patch.replay(x, f, m, h, head, w)
    assert e < 1.0e-6
    np.testing.assert_array_equal(s["native"], m)
    assert not np.array_equal(s["raw"], m)
    np.testing.assert_allclose(s["standalone"], d["standalone"], atol=1.0e-5)
