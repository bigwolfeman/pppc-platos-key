"""Unit checks for the fast-voice spike: a fixed-size linear side branch on one frozen mlp.down_proj.

Tiny random offline models only (the conftest dense and hybrid hosts, re-stamped with a fixture revision). These
checks pin plumbing and invariants (affine equivalence, zero branch, no host mutation, receipts, protection,
persistence). They say nothing about whether a voice generalizes."""

from __future__ import annotations

import copy
import dataclasses

import pytest
import torch
import torch.nn.functional as F

from lab.spikes.fast_voice.voice import Voice

SITE = "model.layers.1.mlp.down_proj"
WIDTH = 32
ATOL = 1e-4

PREFIX = [3, 4, 5, 6, 7]
OTHER = [11, 12, 13, 14, 15, 16]
OTHER2 = [20, 21, 22, 23]


@pytest.fixture(params=["hybrid", "dense"])
def host(request):
    base = request.getfixturevalue(request.param)
    return dataclasses.replace(base, revision="fixture-v1")


def ids(xs):
    return torch.tensor(xs, dtype=torch.long)


def native_last(host, xs):
    with torch.no_grad():
        return host.model(input_ids=ids(xs)[None]).logits[0, -1].float()


def module_at(model, path):
    return dict(model.named_modules())[path]


def snapshot(host):
    return {k: v.detach().clone() for k, v in host.model.state_dict().items()}


def hook_count(model):
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks) for m in model.modules())


def ce(voice, host, xs, target):
    with torch.no_grad():
        return F.cross_entropy(voice.logits(host, ids(xs))[None].float(), torch.tensor([target])).item()


def make_candidate(host, v=None, protected=(), radius=0.1, target=None):
    v = v or Voice(host, site=SITE, width=WIDTH, seed=0)
    r = v.observe(host, ids(PREFIX))
    if target is None:
        target = (r.prior + 5) % host.model.config.vocab_size
        if target == r.prior:
            target += 1
    cand = v.propose(host, r, target=target, verified=True, protected=[ids(p) for p in protected], radius=radius)
    return v, r, target, cand


# ---------------------------------------------------------------- shape, zero branch, affine equivalence


def test_shapes_and_zero_init(host):
    v = Voice(host, site=SITE, width=WIDTH, seed=0)
    proj = module_at(host.model, SITE)
    d_out, d_in = proj.weight.shape
    assert v.p.shape == (WIDTH, d_in) and v.p.dtype == torch.float32
    assert v.fast.shape == (d_out, WIDTH) and v.fast.dtype == torch.float32
    assert torch.count_nonzero(v.fast) == 0
    assert torch.count_nonzero(v.p) > 0


def test_seed_determines_compression(host):
    a = Voice(host, site=SITE, width=WIDTH, seed=0)
    b = Voice(host, site=SITE, width=WIDTH, seed=0)
    c = Voice(host, site=SITE, width=WIDTH, seed=1)
    assert torch.equal(a.p, b.p)
    assert not torch.equal(a.p, c.p)


def test_zero_branch_is_native(host):
    v = Voice(host, site=SITE, width=WIDTH, seed=0)
    out = v.logits(host, ids(PREFIX))
    assert out.shape == (host.model.config.vocab_size,) and out.dtype.is_floating_point
    assert torch.allclose(out.float(), native_last(host, PREFIX), atol=ATOL)


def test_affine_expression_equals_merged_weight(host):
    v = Voice(host, site=SITE, width=WIDTH, seed=0)
    g = torch.Generator().manual_seed(5)
    v.fast.copy_(torch.randn(v.fast.shape, generator=g) * 0.05)
    proj = module_at(host.model, SITE)
    w = proj.weight.detach().float()
    bias = None if proj.bias is None else proj.bias.detach().float()
    x = torch.randn(2, 7, w.shape[1], generator=g)
    side = F.linear(F.linear(x, v.p), v.fast)
    two_term = F.linear(x, w, bias) + side
    merged = F.linear(x, w + v.fast @ v.p, bias)
    assert torch.allclose(two_term, merged, atol=1e-4, rtol=1e-4)


def test_nonzero_branch_matches_merged_host(host):
    v = Voice(host, site=SITE, width=WIDTH, seed=0)
    g = torch.Generator().manual_seed(6)
    v.fast.copy_(torch.randn(v.fast.shape, generator=g) * 0.05)
    before = snapshot(host)
    out = v.logits(host, ids(PREFIX)).detach().float()

    merged = copy.deepcopy(host.model)
    proj = module_at(merged, SITE)
    with torch.no_grad():
        proj.weight.add_((v.fast @ v.p).to(proj.weight.dtype))
        ref = merged(input_ids=ids(PREFIX)[None]).logits[0, -1].float()
    assert torch.allclose(out, ref, atol=ATOL, rtol=1e-4)
    assert not torch.allclose(out, native_last(host, PREFIX), atol=ATOL)
    after = snapshot(host)
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_branch_acts_at_every_token(host):
    """A change to the branch must be visible at positions before the last one (not only an answer slot)."""
    v = Voice(host, site=SITE, width=WIDTH, seed=0)
    base = v.logits(host, ids(PREFIX)).detach().clone()
    v.fast.copy_(torch.randn_like(v.fast) * 0.05)
    assert not torch.allclose(v.logits(host, ids(PREFIX)), base, atol=ATOL)
    # prefix of the same ids gives a different score vector than the longer string, and each is branch-sensitive
    short = v.logits(host, ids(PREFIX[:3])).detach()
    v.fast.zero_()
    assert not torch.allclose(v.logits(host, ids(PREFIX[:3])), short, atol=ATOL)


# ---------------------------------------------------------------- no mutation, hooks


def test_host_is_never_modified(host):
    before = snapshot(host)
    flags = [p.requires_grad for p in host.model.parameters()]
    training = host.model.training
    hooks = hook_count(host.model)
    v = Voice(host, site=SITE, width=WIDTH, seed=0)
    v.logits(host, ids(PREFIX))
    r = v.observe(host, ids(PREFIX))
    cand = v.propose(
        host, r, target=(r.prior + 3) % host.model.config.vocab_size, verified=True, protected=[ids(OTHER)], radius=0.1
    )
    if cand is not None:
        cand.logits(host, ids(OTHER))
    after = snapshot(host)
    assert before.keys() == after.keys()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert [p.requires_grad for p in host.model.parameters()] == flags
    assert host.model.training == training
    assert hook_count(host.model) == hooks


def test_propose_leaves_source_voice_untouched(host):
    v = Voice(host, site=SITE, width=WIDTH, seed=0)
    p0, f0 = v.p.clone(), v.fast.clone()
    out0 = v.logits(host, ids(PREFIX)).detach().clone()
    r = v.observe(host, ids(PREFIX))
    cand = v.propose(
        host, r, target=(r.prior + 4) % host.model.config.vocab_size, verified=True, protected=[], radius=0.1
    )
    assert cand is not None and cand is not v
    assert torch.equal(v.p, p0) and torch.equal(v.fast, f0)
    assert torch.allclose(v.logits(host, ids(PREFIX)), out0, atol=1e-6)
    assert torch.equal(cand.p, v.p)


# ---------------------------------------------------------------- receipts


def test_receipt_prior_and_digest(host):
    v = Voice(host, site=SITE, width=WIDTH, seed=0)
    r = v.observe(host, ids(PREFIX))
    assert isinstance(r.prior, int)
    assert r.prior == int(torch.argmax(v.logits(host, ids(PREFIX))))
    assert r.prior == int(torch.argmax(native_last(host, PREFIX)))
    r2 = v.observe(host, ids(PREFIX))
    assert r.digest == r2.digest
    assert r.digest != v.observe(host, ids(OTHER)).digest
    assert v.observe(host, ids(PREFIX[:-1])).digest != r.digest


def test_receipt_digest_binds_voice_version(host):
    v = Voice(host, site=SITE, width=WIDTH, seed=0)
    r = v.observe(host, ids(PREFIX))
    other_seed = Voice(host, site=SITE, width=WIDTH, seed=1)
    assert other_seed.observe(host, ids(PREFIX)).digest != r.digest
    _, _, _, cand = make_candidate(host, v)
    assert cand is not None
    assert cand.observe(host, ids(PREFIX)).digest != r.digest


def test_stale_receipt_raises(host):
    _v, r, target, cand = make_candidate(host)
    assert cand is not None
    with pytest.raises(ValueError):  # receipt was issued against the old sidecar version
        cand.propose(host, r, target=target, verified=True, protected=[], radius=0.1)
    other = Voice(host, site=SITE, width=WIDTH, seed=1)
    with pytest.raises(ValueError):
        other.propose(host, r, target=target, verified=True, protected=[], radius=0.1)


def test_wrong_host_raises(host):
    v = Voice(host, site=SITE, width=WIDTH, seed=0)
    r = v.observe(host, ids(PREFIX))
    changed = dataclasses.replace(host, revision="fixture-v2")
    with pytest.raises(ValueError):
        v.propose(
            changed, r, target=(r.prior + 2) % host.model.config.vocab_size, verified=True, protected=[], radius=0.1
        )


# ---------------------------------------------------------------- propose


def test_no_evidence_abstains(host):
    v = Voice(host, site=SITE, width=WIDTH, seed=0)
    r = v.observe(host, ids(PREFIX))
    assert (
        v.propose(
            host, r, target=(r.prior + 3) % host.model.config.vocab_size, verified=False, protected=[], radius=0.1
        )
        is None
    )


def test_invalid_radius_raises(host):
    v = Voice(host, site=SITE, width=WIDTH, seed=0)
    r = v.observe(host, ids(PREFIX))
    target = (r.prior + 3) % host.model.config.vocab_size
    for radius in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            v.propose(host, r, target=target, verified=True, protected=[], radius=radius)


def test_target_equal_to_prior_abstains(host):
    v = Voice(host, site=SITE, width=WIDTH, seed=0)
    r = v.observe(host, ids(PREFIX))
    assert v.propose(host, r, target=r.prior, verified=True, protected=[], radius=0.1) is None


def test_out_of_range_target_raises(host):
    v = Voice(host, site=SITE, width=WIDTH, seed=0)
    r = v.observe(host, ids(PREFIX))
    with pytest.raises(ValueError):
        v.propose(host, r, target=host.model.config.vocab_size, verified=True, protected=[], radius=0.1)


def test_proposal_is_bounded_and_lowers_true_loss(host):
    v, _r, target, cand = make_candidate(host, radius=0.1)
    assert cand is not None
    delta = cand.fast - v.fast
    assert 0 < delta.norm().item() <= 0.1 * (1 + 1e-4)
    assert cand.fast.dtype == torch.float32 and cand.fast.shape == v.fast.shape
    assert ce(cand, host, PREFIX, target) < ce(v, host, PREFIX, target)


def test_smaller_radius_gives_smaller_step(host):
    v, _r, target, big = make_candidate(host, radius=0.2)
    _, _, _, small = make_candidate(host, v=v, radius=0.02, target=target)
    assert big is not None and small is not None
    assert (small.fast - v.fast).norm() <= 0.02 * (1 + 1e-4)
    assert (small.fast - v.fast).norm() < (big.fast - v.fast).norm() + 1e-9


def test_gradient_matches_independent_autograd_direction(host):
    """The proposal should align with the true cross-entropy gradient w.r.t. F through the full prefill."""
    v = Voice(host, site=SITE, width=WIDTH, seed=0)
    r = v.observe(host, ids(PREFIX))
    target = (r.prior + 6) % host.model.config.vocab_size

    fast = v.fast.clone().requires_grad_(True)
    probe = copy.deepcopy(host.model)
    proj = module_at(probe, SITE)

    def side(_m, inp, out):
        return out + F.linear(F.linear(inp[0].float(), v.p), fast).to(out.dtype)

    proj.register_forward_hook(side)
    loss = F.cross_entropy(probe(input_ids=ids(PREFIX)[None]).logits[0, -1][None].float(), torch.tensor([target]))
    (grad,) = torch.autograd.grad(loss, fast)
    cand = v.propose(host, r, target=target, verified=True, protected=[], radius=0.05)
    assert cand is not None
    step = (cand.fast - v.fast).flatten()
    cos = F.cosine_similarity(step, -grad.flatten(), dim=0).item()
    assert cos > 0.999


def test_protected_old_logits_preserved(host):
    protected = [OTHER, OTHER2]
    v, _r, target, cand = make_candidate(host, protected=protected)
    assert cand is not None
    for old in protected:
        assert torch.allclose(cand.logits(host, ids(old)), v.logits(host, ids(old)), atol=ATOL)
    assert ce(cand, host, PREFIX, target) < ce(v, host, PREFIX, target)


def test_unprotected_old_logits_do_move(host):
    """Control: without protection the same step changes the other prefix, so the check above is not vacuous."""
    v, _r, _target, cand = make_candidate(host, protected=[])
    assert cand is not None
    moved = (cand.logits(host, ids(OTHER)) - v.logits(host, ids(OTHER))).abs().max().item()
    assert moved > 10 * ATOL


def test_identical_protected_prefix_collides(host):
    """If the protected span contains the very prefix being corrected, the projected direction is exhausted."""
    _v, _r, _target, cand = make_candidate(host, protected=[PREFIX])
    assert cand is None


def test_repeated_target_must_improve_if_not_already_winner(host):
    _v, _r, target, cand = make_candidate(host)
    assert cand is not None
    r2 = cand.observe(host, ids(PREFIX))
    again = cand.propose(host, r2, target=target, verified=True, protected=[], radius=0.1)
    if again is not None:  # a further distinct step must be genuinely different from the one already held
        assert not torch.equal(again.fast, cand.fast)
        assert ce(again, host, PREFIX, target) < ce(cand, host, PREFIX, target)


# ---------------------------------------------------------------- persistence


def test_save_load_roundtrip(host, tmp_path):
    _, _, _target, cand = make_candidate(host)
    assert cand is not None
    path = tmp_path / "voice.pt"
    cand.save(path)
    assert path.exists()
    loaded = Voice.load(host, path)
    assert torch.equal(loaded.p, cand.p) and torch.equal(loaded.fast, cand.fast)
    assert loaded.p.dtype == torch.float32 and loaded.fast.dtype == torch.float32
    for xs in (PREFIX, OTHER):
        assert torch.allclose(loaded.logits(host, ids(xs)), cand.logits(host, ids(xs)), atol=1e-6)
    assert loaded.observe(host, ids(PREFIX)).digest == cand.observe(host, ids(PREFIX)).digest


def test_save_load_zero_voice(host, tmp_path):
    v = Voice(host, site=SITE, width=WIDTH, seed=0)
    v.save(tmp_path / "zero.pt")
    loaded = Voice.load(host, tmp_path / "zero.pt")
    assert torch.count_nonzero(loaded.fast) == 0
    assert torch.allclose(loaded.logits(host, ids(PREFIX)), native_last(host, PREFIX), atol=ATOL)


def test_load_rejects_other_host(hybrid, dense, tmp_path):
    a = dataclasses.replace(hybrid, revision="fixture-v1")
    b = dataclasses.replace(dense, revision="fixture-v1")
    path = tmp_path / "voice.pt"
    Voice(a, site=SITE, width=WIDTH, seed=0).save(path)
    with pytest.raises(ValueError):
        Voice.load(b, path)
    with pytest.raises(ValueError):
        Voice.load(dataclasses.replace(a, revision="fixture-v2"), path)
