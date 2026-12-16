import numpy as np
import torch

from lab.delayed_rule import run


def test_opposite_instruction_identical_history_and_candidates():
    t = run.make(7, 4, 6)
    h, m, a, b, d = t
    np.testing.assert_array_equal(run.target(t)[::2], -run.target(t)[1::2])
    assert torch.equal(h[::2, :, 1:], h[1::2, :, 1:])
    assert torch.equal(a[::2], a[1::2])
    assert torch.equal(b[::2], b[1::2])
    assert torch.equal(m.sum(1), torch.tensor(d + 1))
    assert not a[:, 0].any()


def test_paired_counterfactual():
    data = run.make(3, 4, 12)
    w = run.model.init(2)
    s = run.predict({"trained_hidden/0": w}, data)
    np.testing.assert_allclose(s["exchange/0"][::2], s["trained_hidden/0"][1::2])
    np.testing.assert_allclose(s["reset/0"][::2], s["reset/0"][1::2])
