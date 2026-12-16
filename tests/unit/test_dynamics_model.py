import numpy as np
import torch

from lab.latent_dynamics import model


def _data(n=24, t=4, seed=0):
    g = np.random.default_rng(seed)
    hist = [g.normal(size=(int(g.integers(0, t + 1)), model.DIM)) for _ in range(n)]
    h, m = model.pad(hist)
    a, r = torch.tensor(g.normal(size=(n, model.DIM))), torch.tensor(g.normal(size=(n, model.DIM)))
    y = torch.tensor(g.normal(size=n))
    return h, m, a, r, y


def test_init_matched_across_arms_and_seeds_differ():
    a, b, c = model.init(0), model.init(0), model.init(1)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not torch.equal(a["W"], c["W"])
    assert a["m"].shape == (32, 2) and a["n"].shape == (32, 2)


def test_frozen_parameters_do_not_move():
    h, m, a, r, y = _data()
    p0 = model.init(0)
    for arm, (names, _) in model.ARMS.items():
        p, losses = model.train(p0, arm, h, m, a, r, y, steps=20)
        for k in p0:
            if k == "c":
                continue  # the output bias cancels in a paired gap, so it gets no gradient
            assert torch.equal(p[k], p0[k]) == (k not in names), (arm, k)
        assert losses[-1] < losses[0]


def test_reset_equals_empty_history_and_memoryless():
    h, m, a, r, y = _data()
    p = model.init(0)
    reset = model.score(p, h, m, a, True, reset=True)
    empty = model.score(p, torch.zeros(len(a), 1, model.DIM, dtype=torch.float64), torch.zeros(len(a), 1, dtype=torch.float64), a, True)
    mlp = model.score(p, h, m, a, recurrent=False)
    assert torch.allclose(reset, empty) and torch.allclose(reset, mlp)
    assert not torch.allclose(model.score(p, h, m, a, True), reset)


def test_history_is_causal_and_padding_inert():
    g = np.random.default_rng(1)
    p = model.init(0)
    hist = g.normal(size=(3, model.DIM))
    cand = torch.tensor(g.normal(size=(1, model.DIM)))
    h1, m1 = model.pad([hist])
    h2, m2 = model.pad([hist, np.zeros((7, model.DIM))])
    assert torch.allclose(model.score(p, h1, m1, cand, True), model.score(p, h2[:1], m2[:1], cand, True))


def test_rank_two_connectivity_and_bootstrap():
    p = model.init(0)
    assert np.linalg.matrix_rank((p["m"] @ p["n"].T).numpy()) == 2
    d = np.r_[np.ones(50), np.ones(50) * 2]
    out = model.bootstrap(d, None, 500)
    assert out["excludes_zero"] and out["lo"] > 1
    assert not model.bootstrap(d, d, 200)["excludes_zero"]
