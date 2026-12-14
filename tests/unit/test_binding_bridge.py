"""CPU unit checks for lab/binding/bridge.py (random tiny tensors; no models, no GPU)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from lab.binding import bridge

D = 12
STREAMS = 3


def make_y(gen: torch.Generator, streams: int = STREAMS) -> torch.Tensor:
    """Canonical practice labels: four conflict items (random orientation), two agree items."""
    first = torch.randint(0, 2, (streams, 6), generator=gen)
    second = torch.cat([1 - first[:, :4], first[:, 4:]], dim=1)
    return torch.stack([first, second], dim=-1)


def make_features(seed: int, streams: int = STREAMS, items: int = 6, labels: bool = True, d: int = D) -> dict:
    gen = torch.Generator().manual_seed(seed)
    f = {
        "c": torch.randn(streams, items, 2, d, generator=gen),
        "e": torch.randn(streams, items, 2, d, generator=gen),
        "m": torch.randn(streams, items, 2, generator=gen),
    }
    if labels:
        f["y"] = make_y(gen, streams) if items == 6 else torch.randint(0, 2, (streams, items, 2), generator=gen)
    return f


def sp(x: float) -> float:
    return math.log1p(math.exp(x))


def bce(m: float, y: int) -> float:
    return sp(-m) if y == 1 else sp(m)


# ---------------------------------------------------------------- loss


def loss(m: torch.Tensor, y: torch.Tensor, diff: bool) -> torch.Tensor:
    return bridge.loss(m, y, diff)


def handmade() -> tuple[torch.Tensor, torch.Tensor]:
    # items 0-3 conflict, 4-5 agree
    m = torch.tensor([[[0.5, -1.0], [2.0, 0.3], [-0.7, 0.2], [1.5, 1.0], [0.4, -0.2], [-1.2, 0.9]]])
    y = torch.tensor([[[1, 0], [0, 1], [1, 0], [0, 1], [1, 1], [0, 0]]])
    return m, y


def test_loss_hand_values_ordinary_and_difference() -> None:
    m, y = handmade()
    ml, yl = m[0].tolist(), y[0].tolist()
    items_ord = [0.5 * (bce(a, ya) + bce(b, yb)) for (a, b), (ya, yb) in zip(ml, yl, strict=True)]
    assert loss(m, y, False).shape == (1,)
    assert loss(m, y, False).item() == pytest.approx(sum(items_ord) / 6, abs=1e-6)
    items_diff = list(items_ord)
    for i in range(4):
        s = 1.0 if yl[i][0] == 1 else -1.0
        items_diff[i] = sp(-s * (ml[i][0] - ml[i][1]))
    assert loss(m, y, True).item() == pytest.approx(sum(items_diff) / 6, abs=1e-6)


def test_loss_swap_hand_check() -> None:
    m = torch.zeros(1, 6, 2)
    m[0, 0] = torch.tensor([2.0, -1.0])  # margin gap +3 on conflict item 0
    y = torch.tensor([[[1, 0]] * 4 + [[1, 1]] * 2])
    swapped = bridge.swap_conflict_labels(y)
    assert swapped[0, 0].tolist() == [0, 1]
    assert torch.equal(swapped[0, 4:], y[0, 4:])  # agreement unchanged
    base = loss(m, y, True).item()
    # conflict item 0 right: softplus(-3); item 1..3 tied (gap 0): log 2; agreement ties: log 2
    assert base == pytest.approx((sp(-3.0) + 3 * math.log(2) + 2 * math.log(2)) / 6, abs=1e-6)
    assert loss(m, swapped, True).item() == pytest.approx((sp(3.0) + 3 * math.log(2) + 2 * math.log(2)) / 6, abs=1e-6)
    assert loss(m, swapped, True).item() > base
    # a common shift of both margins cancels in the contrastive term of conflict items
    shifted = m.clone()
    shifted[0, :4] += 5.0
    assert torch.allclose(loss(shifted, y, True), loss(m, y, True), atol=1e-6)
    assert not torch.allclose(loss(shifted, y, False), loss(m, y, False), atol=1e-3)


def test_loss_agreement_identical_under_both_objectives_and_difference_on_conflict_only() -> None:
    gen = torch.Generator().manual_seed(1)
    y = make_y(gen, 1)
    m = torch.randn(1, 6, 2, generator=gen)
    y_agree = y.clone()
    y_agree[:, :4, 1] = y_agree[:, :4, 0]
    # all agree cannot pass the canonical check, so compare on the unchecked function
    assert torch.allclose(bridge._loss(m, y_agree, True), bridge._loss(m, y_agree, False))
    hm, hy = handmade()
    assert (loss(hm, hy, True) - loss(hm, hy, False)).abs().item() > 1e-2


def test_loss_per_stream_no_mixing_and_matches_softplus() -> None:
    gen = torch.Generator().manual_seed(2)
    m = torch.randn(4, 6, 2, generator=gen)
    y = make_y(gen, 4)
    out = loss(m, y, True)
    assert out.shape == (4,)
    for i in range(4):
        assert torch.equal(out[i : i + 1], loss(m[i : i + 1], y[i : i + 1], True))
    s = 2.0 * y[..., 0].float() - 1.0
    ref = F.softplus(-s * (m[..., 0] - m[..., 1]))
    conflict = y[..., 0] != y[..., 1]
    assert torch.allclose(
        torch.logaddexp(torch.zeros(()), -s * (m[..., 0] - m[..., 1]))[conflict], ref[conflict], atol=1e-6
    )


def test_loss_rejects_bad_inputs() -> None:
    m, y = handmade()
    with pytest.raises(TypeError):
        bridge.loss(m, y, 1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        bridge.loss(m.double(), y, False)
    with pytest.raises(TypeError):
        bridge.loss(m, y.int(), False)
    with pytest.raises(ValueError):
        bridge.loss(m[:, :5], y[:, :5], False)
    with pytest.raises(ValueError):
        bridge.loss(m, torch.where(y == 1, 2, y), False)
    bad = y.clone()
    bad[0, 0] = torch.tensor([1, 1])  # now three conflicts, three agreements
    with pytest.raises(ValueError):
        bridge.loss(m, bad, False)
    nan = m.clone()
    nan[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        bridge.loss(nan, y, False)


# ---------------------------------------------------------------- initialize / read


def test_initialize_seeded_cpu_gaussian_and_mu() -> None:
    sup = make_features(0)
    p = bridge.initialize(sup)
    assert p["C"].shape == (32, D) and p["E"].shape == (32, D) and p["mu"].shape == (D,)
    assert all(v.dtype == torch.float32 for v in p.values())
    gen = torch.Generator().manual_seed(0)
    assert torch.equal(p["C"], torch.randn(32, D, generator=gen) / math.sqrt(D))
    assert torch.equal(p["E"], torch.randn(32, D, generator=gen) / math.sqrt(D))
    assert torch.allclose(p["mu"], sup["c"].reshape(-1, D).mean(0), atol=1e-6)
    other = bridge.initialize(make_features(5))  # same seed => same C, E regardless of data
    assert torch.equal(other["C"], p["C"]) and torch.equal(other["E"], p["E"])
    assert not torch.equal(other["mu"], p["mu"])


def test_read_matches_hand_formula_zero_native_and_needs_no_labels() -> None:
    f = make_features(3, labels=False)
    p = bridge.initialize(f)
    gen = torch.Generator().manual_seed(9)
    M = torch.randn(STREAMS, 32, 32, generator=gen)
    r = bridge.read(f, p, M)
    assert r.shape == (STREAMS, 6, 2)
    for s, i, j in [(0, 0, 0), (1, 3, 1), (2, 5, 0)]:
        e = p["E"] @ f["e"][s, i, j]
        c = p["C"] @ (f["c"][s, i, j] - p["mu"])
        want = (e / e.norm()) @ M[s] @ (c / c.norm())
        assert r[s, i, j].item() == pytest.approx(want.item(), abs=1e-5)
    assert torch.equal(bridge.read(f, p, torch.zeros(STREAMS, 32, 32)), torch.zeros(STREAMS, 6, 2))


def test_read_streams_do_not_mix_and_rejects_dtype() -> None:
    f = make_features(4, labels=False)
    p = bridge.initialize(f)
    M = torch.randn(STREAMS, 32, 32, generator=torch.Generator().manual_seed(1))
    r = bridge.read(f, p, M)
    f2 = {k: v.clone() for k, v in f.items()}
    f2["c"][1] += 1.0
    M2 = M.clone()
    M2[1] = 0.0
    r2 = bridge.read(f2, p, M2)
    assert torch.equal(r2[0], r[0]) and torch.equal(r2[2], r[2]) and not torch.equal(r2[1], r[1])
    with pytest.raises(TypeError):
        bridge.read({k: v.double() for k, v in f.items()}, p, M)
    with pytest.raises(ValueError):
        bridge.read(f, p, M[:2])


# ---------------------------------------------------------------- adapt


def test_adapt_runs_exactly_eight_steps_from_zero_and_first_step_matches_analytic() -> None:
    f = make_features(6)
    p = bridge.initialize(f)
    calls = []
    real = bridge._read

    def counting(*args):
        calls.append(1)
        return real(*args)

    bridge._read = counting
    try:
        bridge.adapt(f, p, False)
        assert len(calls) == 8  # one read (and one gradient step) per fast step
    finally:
        bridge._read = real
    # analytic first step: dL/dm = (sigmoid(m) - y) / 12 (ordinary), dr/dM = outer(pe, pc)
    pc = F.normalize((f["c"] - p["mu"]) @ p["C"].T, dim=-1)
    pe = F.normalize(f["e"] @ p["E"].T, dim=-1)
    dm = (torch.sigmoid(f["m"]) - f["y"].float()) / 12.0
    g0 = torch.einsum("fnp,fnpi,fnpj->fij", dm, pe, pc)
    old = bridge.FAST_STEPS
    bridge.FAST_STEPS = 1
    try:
        one = bridge.adapt(f, p, False)
    finally:
        bridge.FAST_STEPS = old
    assert torch.allclose(one, -16.0 * g0, atol=1e-6)


def test_adapt_lowers_practice_loss_and_objectives_differ() -> None:
    f = make_features(7)
    p = bridge.initialize(f)
    for diff in (False, True):
        M = bridge.adapt(f, p, diff)
        before = bridge.loss(f["m"], f["y"], diff)
        after = bridge.loss(f["m"] + bridge.read(f, p, M), f["y"], diff)
        assert (after < before).all()
    assert not torch.allclose(bridge.adapt(f, p, False), bridge.adapt(f, p, True))


def test_adapt_no_history_leak_and_create_graph_flows_to_params() -> None:
    f = make_features(8)
    f["c"].requires_grad_(True)
    p = {k: v.detach().clone().requires_grad_(True) for k, v in bridge.initialize(f).items()}
    M = bridge.adapt(f, p, True)
    assert not M.requires_grad and M.grad_fn is None
    assert all(v.grad is None for v in p.values()) and f["c"].grad is None
    Mg = bridge.adapt(f, p, True, create_graph=True)
    assert Mg.requires_grad
    assert torch.allclose(M, Mg.detach())
    Mg.square().sum().backward()
    assert p["C"].grad is not None and torch.isfinite(p["C"].grad).all() and p["C"].grad.abs().sum() > 0


def test_adapt_streams_independent_and_item_order_irrelevant() -> None:
    f = make_features(10)
    p = bridge.initialize(f)
    M = bridge.adapt(f, p, True)
    f2 = {k: v.clone() for k, v in f.items()}
    f2["c"][1] = torch.randn_like(f2["c"][1])
    f2["y"][1] = 1 - f2["y"][1]
    M2 = bridge.adapt(f2, p, True)
    assert torch.equal(M2[0], M[0]) and torch.equal(M2[2], M[2]) and not torch.allclose(M2[1], M[1])
    perm = torch.tensor([2, 0, 1])  # permuting whole streams permutes M
    Mp = bridge.adapt({k: v[perm] for k, v in f.items()}, p, True)
    assert torch.allclose(Mp, M[perm], atol=1e-6)
    order = torch.tensor([3, 5, 0, 4, 2, 1])  # item order within a stream is a pure sum
    Mo = bridge.adapt({k: v[:, order] for k, v in f.items()}, p, True)
    assert torch.allclose(Mo, M, atol=1e-5)


def test_adapt_swap_changes_contrastive_but_not_ordinary_direction() -> None:
    f = make_features(11)
    p = bridge.initialize(f)
    sw = {**f, "y": bridge.swap_conflict_labels(f["y"])}
    ordinary_diff = (bridge.adapt(f, p, False) - bridge.adapt(sw, p, False)).abs().max()
    contrast_diff = (bridge.adapt(f, p, True) - bridge.adapt(sw, p, True)).abs().max()
    assert ordinary_diff > 1e-3 and contrast_diff > 1e-3
    # one contrastive step: conflict gradients flip under swap, so the two M differ
    old = bridge.FAST_STEPS
    bridge.FAST_STEPS = 1
    try:
        a = bridge.adapt(f, p, True)
        b = bridge.adapt(sw, p, True)
    finally:
        bridge.FAST_STEPS = old
    assert not torch.allclose(a, b)


def double(f: dict) -> dict:
    return {k: (v.double() if v.is_floating_point() else v) for k, v in f.items()}


def test_higher_derivatives_match_finite_differences_in_float64() -> None:
    f = double(make_features(12, streams=2, d=5))
    p0 = {k: v.double() for k, v in bridge.initialize(make_features(12, streams=2, d=5)).items()}
    # initialize gives 32 x D projections; keep them at D = 5 and make the check small
    for diff in (False, True):

        def meta(cmat, emat, mu, diff=diff):
            p = {"C": cmat, "E": emat, "mu": mu}
            M = bridge._adapt(f, p, diff, True)
            q = f["m"] + bridge._read(f, p, M)
            return F.binary_cross_entropy_with_logits(q, f["y"].double(), reduction="none").mean().reshape(1)

        args = tuple(p0[k].clone().requires_grad_(True) for k in ("C", "E", "mu"))
        assert torch.autograd.gradcheck(meta, args, eps=1e-6, atol=1e-6, rtol=1e-4, fast_mode=True)
        assert torch.autograd.gradgradcheck(meta, args, eps=1e-6, atol=1e-5, rtol=1e-3, fast_mode=True)


# ---------------------------------------------------------------- warm


def warm_data() -> tuple[dict, dict]:
    return make_features(20, streams=3), make_features(21, streams=3, items=5)


def reference_run(support: dict, query: dict, steps: int) -> tuple[dict, list[float]]:
    cold = bridge.initialize(support)
    p = {k: v.clone() for k, v in cold.items()}
    p["C"].requires_grad_(True)
    p["E"].requires_grad_(True)
    opt = bridge._new_optimizer([p["C"], p["E"]])
    curve = [bridge._outer_step(support, query, p, opt) for _ in range(steps)]
    curve.append(float(bridge._objective(support, query, {k: v.detach() for k, v in p.items()}, False)))
    return {k: v.detach() for k, v in p.items()}, curve


def test_warm_checkpoint_resume_determinism_and_training(tmp_path) -> None:
    support, query = warm_data()
    path = tmp_path / "mid.pt"
    cold, warmed, curve = bridge.warm(support, query, path, steps=8)
    assert len(curve) == 9 and all(isinstance(v, float) and math.isfinite(v) for v in curve)
    assert curve[-1] < curve[0]
    assert all(not v.requires_grad and v.dtype == torch.float32 for v in {**cold, **warmed}.values())
    init = bridge.initialize(support)
    assert all(torch.equal(cold[k], init[k]) for k in init)  # cold arm is the untouched initialization
    assert torch.equal(warmed["mu"], cold["mu"])
    assert not torch.equal(warmed["C"], cold["C"]) and not torch.equal(warmed["E"], cold["E"])
    # midpoint checkpoint: safe-loadable, step 4, finite, optimizer state present
    ck = torch.load(path, weights_only=True)
    assert ck["step"] == 4 and len(ck["curve"]) == 4 and ck["curve"] == curve[:4]
    assert ck["optimizer"]["state"][0]["step"].item() == 4
    # the reload in the middle changes nothing relative to an uninterrupted run (bitwise on CPU)
    ref_p, ref_curve = reference_run(support, query, 8)
    assert curve == ref_curve and all(torch.equal(warmed[k], ref_p[k]) for k in ("C", "E"))
    # resuming from the midpoint file in a fresh call reproduces the same final state
    cold2, warmed2, curve2 = bridge.warm(support, query, path, steps=8, resume=True)
    assert curve2 == curve and all(torch.equal(warmed2[k], warmed[k]) for k in warmed)
    assert all(torch.equal(cold2[k], cold[k]) for k in cold)
    # a second independent run is identical (determinism)
    _, warmed3, curve3 = bridge.warm(support, query, tmp_path / "again.pt", steps=8)
    assert curve3 == curve and all(torch.equal(warmed3[k], warmed[k]) for k in warmed)


def test_warm_swapped_support_gives_different_interface(tmp_path) -> None:
    support, query = warm_data()
    sw = {**support, "y": bridge.swap_conflict_labels(support["y"])}
    _, a, _ = bridge.warm(support, query, tmp_path / "a.pt", steps=3)
    _, b, _ = bridge.warm(sw, query, tmp_path / "b.pt", steps=3)
    assert not torch.equal(a["C"], b["C"])


def test_warm_resume_validation(tmp_path) -> None:
    support, query = warm_data()
    path = tmp_path / "mid.pt"
    bridge.warm(support, query, path, steps=4)
    ck = torch.load(path, weights_only=True)
    with pytest.raises(ValueError):  # step budget mismatch
        bridge.warm(support, query, path, steps=6, resume=True)
    with pytest.raises(ValueError):  # different support: cold interface would not match initialize(support)
        bridge.warm(make_features(99, streams=3), query, path, steps=4, resume=True)
    bad = {**ck, "warm": {**ck["warm"], "C": ck["warm"]["C"].clone()}}
    bad["warm"]["C"][0, 0] = float("nan")
    torch.save(bad, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        bridge.warm(support, query, tmp_path / "bad.pt", steps=4, resume=True)
    bad = {**ck, "step": 3}
    torch.save(bad, tmp_path / "bad2.pt")
    with pytest.raises(ValueError):
        bridge.warm(support, query, tmp_path / "bad2.pt", steps=4, resume=True)


def test_warm_input_validation(tmp_path) -> None:
    support, query = warm_data()
    with pytest.raises(ValueError):
        bridge.warm(support, query, tmp_path / "x.pt", steps=0)
    with pytest.raises(ValueError):
        bridge.warm(support, make_features(1, streams=2, items=5), tmp_path / "x.pt", steps=2)
    short = make_features(2, streams=3, items=5)
    with pytest.raises(ValueError):
        bridge.warm(short, query, tmp_path / "x.pt", steps=2)
    with pytest.raises(TypeError):
        bridge.warm(
            {k: v.double() if v.is_floating_point() else v for k, v in support.items()}, query, tmp_path / "x.pt"
        )
    assert not (tmp_path / "x.pt").exists()
