import numpy as np

from lab.deadline_sparse.method import mask, predict, targets, train


def test_hidden_outcomes_cannot_change_observations():
    rng = np.random.default_rng(1)
    y = np.eye(4, dtype=np.int8)[rng.integers(0, 4, 96)]
    for key in ["complete", "breadth", "economical"]:
        for b in (24, 48, 96, 192, 384):
            v = mask(y, key, b, 4)
            hidden = y.copy()
            hidden[v == -1] = 0
            np.testing.assert_array_equal(mask(hidden, key, b, 4), v)
            assert (v != -1).sum() <= b
            if b == 384:
                np.testing.assert_allclose(targets(v)[1], y)


def test_three_rejections_imply_answer():
    valid, t = targets(np.array([[0, 0, -1, 0], [0, -1, 0, -1], [-1, -1, -1, -1]]))
    np.testing.assert_array_equal(valid, [True, True, False])
    np.testing.assert_array_equal(t[:2], [[0, 0, 1, 0], [0, 0.5, 0, 0.5]])


def test_empty_log():
    a = np.eye(4)
    v = np.full((1, 4, 4), -1)
    alpha, b = train(a, v, False)
    np.testing.assert_allclose(predict(a, a, alpha, b), 0.25)
