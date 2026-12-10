import torch

from platokey import align


def _planted(n=2000, ds=32, dt=32, scale=2.5, seed=0, isotropic=False):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, ds, generator=g) * (1.0 if isotropic else torch.linspace(0.5, 3, ds))
    Q, _ = torch.linalg.qr(torch.randn(max(ds, dt), min(ds, dt), generator=g))
    R = Q if ds >= dt else Q.T
    Y = 4.0 + scale * (X - X.mean(0)) @ R
    return X, Y, R


def test_rotation_recovers_planted_map():
    X, Y, R = _planted()
    m = align.fit_rotation(X, Y, scale="lstsq")
    assert torch.allclose(m.W, R, atol=1e-4)
    assert abs(m.scale - 2.5) < 1e-3
    assert align.map_quality(m, X, Y)["r2"] > 0.9999


def test_spread_scale_equals_lstsq_when_map_is_exact():
    X, Y, _ = _planted()
    assert abs(align.fit_rotation(X, Y, scale="spread").scale - align.fit_rotation(X, Y, scale="lstsq").scale) < 1e-3


def test_semi_orthogonal_across_widths():
    # Across widths the true map is a projection. Procrustes returns the polar factor of C R (C = sample
    # covariance), which equals R only when C is exactly isotropic, so it is close but not exact. Ridge is exact.
    # Real model pairs are anisotropic: one reason ridge can beat rotation when widths differ (27B -> 9B).
    X, Y, _ = _planted(ds=48, dt=32, isotropic=True)
    m = align.fit_rotation(X, Y, scale="lstsq")
    assert m.W.shape == (48, 32)
    assert torch.allclose(m.W.T @ m.W, torch.eye(32), atol=1e-4)
    assert align.map_quality(m, X, Y)["r2"] > 0.8
    assert align.map_quality(align.fit_ridge(X, Y, alpha=1e-3), X, Y)["r2"] > 0.999
    # "spread" is not least squares under a projection: it keeps the receiver's total spread instead (by design)
    s = align.fit_rotation(X, Y, scale="spread")
    assert abs(s.scale * (X - X.mean(0)).norm() / (Y - Y.mean(0)).norm() - 1) < 1e-6


def test_controls_are_bad():
    X, Y, _ = _planted()
    for m in (align.random_rotation(X, Y, seed=3), align.shuffled_rotation(X, Y, seed=3)):
        assert align.map_quality(m, X, Y)["r2"] < 0.2


def test_ridge_norm_match_and_quality():
    X, Y, _ = _planted()
    m = align.fit_ridge(X, Y, alpha=10.0)
    assert align.map_quality(m, X, Y)["r2"] > 0.999
    out = m(X) - Y.mean(0)
    assert abs(out.norm(dim=1).mean() / (Y - Y.mean(0)).norm(dim=1).mean() - 1) < 1e-3


def test_compose_matches_two_step_and_roundtrip(tmp_path):
    X, Y, _ = _planted(ds=32, dt=32)
    _, Z, _ = _planted(ds=32, dt=32, seed=5)
    Z = Z[: X.shape[0]]
    ab, bc = align.fit_rotation(X, Y), align.fit_ridge(Y, Z)
    ac = ab.then(bc)
    assert torch.allclose(ac(X), bc(ab(X)), atol=1e-3)
    p = tmp_path / "m.pt"
    ac.save(p)
    assert torch.allclose(align.LinearMap.load(p)(X), ac(X))


def test_pca_dims_full_rank_matches_plain():
    X, Y, _ = _planted(ds=16, dt=16)
    a, b = align.fit_rotation(X, Y), align.fit_rotation(X, Y, pca_dims=16)
    assert torch.allclose(a(X), b(X), atol=1e-3)
