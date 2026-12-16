"""Objectives, closed-form linear controls, neural training mechanics, statistics and comparators."""

import numpy as np
import pytest
import torch

from lab.neural_worlds import features, objectives, readers, run, stats, world as W

CFG = run.load_cfg([])


def tiny(n=40, seed=5, families=W.PRACTICE_FAMILIES):
    quads = [W.make_quad(seed, i, families) for i in range(n)]
    ws = run.worlds_of(quads, "match")
    Y = run.oracle_cells(quads, ws)
    J, Wv = features.cell_tensors(quads, ws)
    return quads, ws, Y, J, Wv


def test_ordinary_equals_mean_plus_centered_terms():
    rng = np.random.default_rng(0)
    f, y = rng.normal(size=(30, 2, 2)), rng.normal(size=(30, 2, 2))
    fm, fc = objectives.decomposition(f)
    ym, yc = objectives.decomposition(y)
    ordinary = objectives.loss(f, y, "ordinary", np)
    # exact identity: mean over cells of squared error = mean of (mean error)^2 + mean of (centered error)^2
    assert ordinary == pytest.approx(np.mean((fm - ym) ** 2) + np.mean((fc - yc) ** 2), rel=1e-9)


def test_dod_term_ignores_additive_errors_and_sees_interaction_errors():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(50, 2, 2))
    action_shift = np.array([3.0, -2.0])[None, :, None]
    world_shift = np.array([1.5, -4.0])[None, None, :]
    f_add = y + action_shift + world_shift
    assert np.allclose(objectives.interaction(f_add), objectives.interaction(y))
    f_int = y.copy()
    f_int[:, 0, 0] += 2.0
    assert objectives.loss(f_int, y, "mean_dod", np) > objectives.loss(f_int, y, "ordinary", np)
    # the shuffled control pairs unrelated quads: its interaction target is not the true interaction
    assert not np.allclose(objectives.interaction(y, objectives.partner_roll(50)), objectives.interaction(y))


@pytest.mark.parametrize("kind", ["main", "bilinear"])
@pytest.mark.parametrize("objective", ["ordinary", "mean_dod", "shuffled_dod"])
def test_linear_closed_form_is_stationary(kind, objective):
    _, _, Y, J, Wv = tiny()
    alpha = 1e-3
    m = readers.fit_linear(kind, J, Wv, Y, objective, alpha)

    def obj(beta):
        Jf, Wf = readers._grid(J, Wv)
        X = ((features.pooled(Jf, Wf, kind) - m.xmean) / m.xstd)
        f = (X @ beta + m.intercept).reshape(-1, 2, 2)
        return objectives.loss(f, Y, objective, np) + alpha * np.sum(beta**2)

    base = obj(m.beta)
    rng = np.random.default_rng(0)
    for _ in range(6):
        d = rng.normal(size=m.beta.shape) * 1e-3
        assert obj(m.beta + d) >= base - 1e-12


def test_linear_dod_changes_the_solution_and_cubic_has_expected_width():
    _, _, Y, J, Wv = tiny()
    a = readers.fit_linear("bilinear", J, Wv, Y, "ordinary", 1e-3)
    b = readers.fit_linear("bilinear", J, Wv, Y, "mean_dod", 1e-3)
    assert not np.allclose(a.beta, b.beta)
    assert features.pooled(J[:, 0], Wv[:, 0], "cubic").shape[1] == 815


def test_neural_loss_falls_and_restart_and_reload_are_exact(tmp_path):
    _, _, Y, J, Wv = tiny(30)
    full = readers.fit_neural(J, Wv, Y, "mean_dod", 2, 60, 3e-3)
    h = [x[1] for x in full.history]
    assert h[-1] < 0.7 * h[0]
    ck = str(tmp_path / "c.pt")
    readers.fit_neural(J, Wv, Y, "mean_dod", 2, 60, 3e-3, ckpt=ck, stop_at=30)
    res = readers.fit_neural(J, Wv, Y, "mean_dod", 2, 60, 3e-3, ckpt=ck, resume=True)
    for a, b in zip(full.net.parameters(), res.net.parameters()):
        assert torch.allclose(a, b, atol=1e-7)
    path = str(tmp_path / "r.pt")
    readers.save_reader(full, path)
    back = readers.load_reader(path)
    Jf, Wf = readers._grid(J, Wv)
    assert np.allclose(full.predict(Jf, Wf), back.predict(Jf, Wf), atol=1e-9)


def test_matched_initialization_is_identical_across_arms():
    a, b = readers.NeuralReader(3), readers.NeuralReader(3)
    assert all(torch.equal(x, y) for x, y in zip(a.net.parameters(), b.net.parameters()))
    c = readers.NeuralReader(4)
    assert not all(torch.equal(x, y) for x, y in zip(a.net.parameters(), c.net.parameters()))


def test_prediction_is_per_cell_and_blind_reader_ignores_the_world():
    quads, ws, Y, J, Wv = tiny(20)
    r = readers.fit_neural(J, Wv, Y, "ordinary", 0, 20, 3e-3)
    p = run.grid_predict(r, quads, ws)
    perm = np.random.default_rng(0).permutation(len(quads))
    p2 = run.grid_predict(r, [quads[i] for i in perm], [ws[i] for i in perm])
    assert np.allclose(p[perm], p2, atol=1e-6)
    # replacing the paired world never changes the prediction in the first world
    p3 = run.grid_predict(r, quads, [(a, a) for a, _ in ws])
    assert np.allclose(p[:, :, 0], p3[:, :, 0], atol=1e-6)
    blind = readers.fit_neural(J, Wv, Y, "ordinary", 0, 20, 3e-3, blind=True)
    pb = run.grid_predict(blind, quads, ws)
    assert np.allclose(pb[:, :, 0], run.grid_predict(blind, quads, [(b, a) for a, b in ws])[:, :, 1], atol=1e-6)
    cls = run.classify(Y)
    assert run.rate(run.grade(pb, Y)["both"], cls == "reversal") == 0.0  # a world-blind reader cannot reverse


def test_comparators_positive_and_negative_controls():
    quads, ws, Y, _, _ = tiny(60)
    cls = run.classify(Y)
    oracle = run.grade(run.comparator_predict(readers.Oracle(), quads, ws), Y)
    assert oracle["both"][cls == "reversal"].all() and oracle["regret"].max() == 0
    for c in (readers.MaxValue(), readers.MinResourceTime()):
        g = run.grade(run.comparator_predict(c, quads, ws), Y)
        assert g["both"][cls == "reversal"].sum() == 0  # fixed routines ignore the world
    pub = run.grade(run.comparator_predict(readers.PublicSimulator(), quads, ws), Y)
    assert pub["regret"].mean() >= 0


def test_structural_fit_moves_toward_the_hidden_mechanics():
    quads, ws, Y, _, _ = tiny(30, seed=11)
    cells = [(q.A if a == 0 else q.B, ws[i][k], Y[i, a, k]) for i, q in enumerate(quads) for a in (0, 1) for k in (0, 1)]
    public_mse = readers.StructuralFit._mse(W.PUBLIC, cells)
    fit = readers.StructuralFit(cells, rounds=1)
    assert fit.fit_mse < 0.7 * public_mse
    # constructed overrun-only world: kappa is recovered
    only = W.Hidden((0.0, 0.0, 0.0), 1.5, 3)
    cells2 = [(b, w, W.profit(b, w, only)) for b, w, _ in cells]
    f2 = readers.StructuralFit(cells2, rounds=3)
    assert f2.fit_mse < 0.1 * readers.StructuralFit._mse(W.PUBLIC, cells2) and f2.hidden.kappa > 1.0


def test_bootstrap_interval_on_known_differences():
    r = stats.paired([1, 1, 1, 0, 1, 1], [0, 0, 0, 0, 0, 0], draws=2000)
    assert r["mean_diff"] == pytest.approx(5 / 6) and r["better"] == 5 and r["tied"] == 1 and r["lo"] > 0
    z = stats.paired(np.zeros(10), np.zeros(10), draws=500)
    assert z["lo"] == z["hi"] == 0.0


def test_config_loads_and_override_works():
    assert CFG.wandb.mode == "disabled" and int(CFG.inits) >= 3
    assert int(run.load_cfg(["inits=7"]).inits) == 7
    assert set(CFG.alpha) == set(run.LINEAR_KINDS)


def test_architecture_variants_and_dod_weight():
    quads, ws, Y, J, Wv = tiny(20)
    cls = run.classify(Y)
    params = {}
    for arch in ("interaction", "late_fusion", "additive"):
        r = readers.fit_neural(J, Wv, Y, "mean_dod", 0, 20, 3e-3, arch=arch, lam=16.0)
        params[arch] = sum(x.numel() for x in r.net.parameters())
        h = [x[1] for x in r.history]
        assert h[-1] < h[0]
    assert params["interaction"] > params["additive"] > 0 and len({*params.values()}) == 3
    # an additive batch-plus-world model cannot reverse: same decision in both worlds
    r = readers.fit_neural(J, Wv, Y, "mean_dod", 0, 20, 3e-3, arch="additive")
    assert run.rate(run.grade(run.grid_predict(r, quads, ws), Y)["both"], cls == "reversal") == 0.0
    # lam changes the loss; lam=0 equals ordinary
    f = np.random.default_rng(0).normal(size=(10, 2, 2))
    y = np.random.default_rng(1).normal(size=(10, 2, 2))
    assert objectives.loss(f, y, "mean_dod", np, lam=0.0) == pytest.approx(objectives.loss(f, y, "ordinary", np))
    assert objectives.loss(f, y, "mean_dod", np, lam=16.0) > objectives.loss(f, y, "mean_dod", np, lam=4.0)
