"""Engineering checks for the batched voice writer (tiny random dense and hybrid hosts, no download).

They pin plumbing: lane independence under padding, per-lane updates, projection math, bounds, binding
receipts, no host mutation, and per-branch checkpoints. They say nothing about transfer."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from lab.spikes.fast_voice.voice import Voice
from lab.voice_transfer.writer import Engine, bind, frozen_hash, pick, project, tensor_hash, update

ATOL = 1e-5
TEXTS = ["a", "b c d e question answer", "0 1 2", "the cat sat on the mat . the dog bit"]


@pytest.fixture(params=["hybrid", "dense"])
def host(request):
    return dataclasses.replace(request.getfixturevalue(request.param), revision="fixture-v1")


@pytest.fixture
def engine(host):
    return Engine(host, fixture=True)


def rand_fast(engine, n, seed=0, scale=0.1):
    g = torch.Generator().manual_seed(seed)
    return engine.fresh(n) + scale * torch.randn(n, *engine.voice.fast.shape, generator=g)


def snapshot(host):
    return {k: v.detach().clone() for k, v in host.model.state_dict().items()}


def hook_count(model):
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks) for m in model.modules())


def prep(engine, texts=TEXTS, labels=(0, 1, 0, 1), eligible=None, seed=0):
    b = engine.inputs(texts)
    fast = rand_fast(engine, len(texts), seed)
    labels = list(labels)
    eligible = [True] * len(texts) if eligible is None else list(eligible)
    return b, fast, labels, eligible, bind(b, fast, labels, eligible)


def test_engine_site_and_labels(engine):
    assert engine.voice.spec["site"] == "model.layers.1.mlp.down_proj"
    assert engine.voice.fast.shape == (engine.voice.spec["output"], 32)
    assert not engine.voice.fast.any()
    assert engine.labels == [2, 3]
    assert engine.voice.p.shape == (32, engine.voice.spec["input"])


def test_padded_batch_inputs(engine):
    b = engine.inputs(TEXTS)
    assert len(set(b.lengths)) > 1  # padding is really exercised
    assert b.ids.shape == (len(TEXTS), max(b.lengths))
    assert b.last[:, 0].tolist() == [n - 1 for n in b.lengths]
    for i, n in enumerate(b.lengths):
        assert (b.ids[i, n:] == engine.host.tok.pad_token_id).all()
        assert (b.ids[i, :n] != 0).all()


def test_lanes_match_separate_voice_control(engine, host):
    b = engine.inputs(TEXTS)
    fast = rand_fast(engine, len(TEXTS))
    out = engine.forward(b, fast)
    for i, n in enumerate(b.lengths):
        v = Voice(host, engine.voice.spec["site"], 32, 0)
        v.fast = fast[i].clone()
        ctl = v.logits(host, b.ids[i, :n]).float()
        assert (ctl - out[i]).abs().max() < ATOL
        assert not torch.allclose(ctl, engine.forward(b)[i], atol=1e-4)  # the branch matters


def test_zero_branch_equals_native_and_hook_removed(engine, host):
    b = engine.inputs(TEXTS)
    native = engine.forward(b)
    assert (engine.forward(b, engine.fresh(len(TEXTS))) - native).abs().max() < ATOL
    assert hook_count(host.model) == 0
    assert engine.calls == 2 and engine.tokens == 2 * sum(b.lengths)


def test_changing_one_branch_changes_only_that_lane(engine):
    b = engine.inputs(TEXTS)
    fast = rand_fast(engine, len(TEXTS))
    base = engine.forward(b, fast)
    for k in range(len(TEXTS)):
        other = fast.clone()
        other[k] += 0.5
        out = engine.forward(b, other)
        for i in range(len(TEXTS)):
            moved = (out[i] - base[i]).abs().max()
            assert (moved > 1e-3) if i == k else (moved < ATOL)


def test_lane_independent_of_batch_companions(engine):
    fast = rand_fast(engine, len(TEXTS))
    full = engine.forward(engine.inputs(TEXTS), fast)
    for i, t in enumerate(TEXTS):
        solo = engine.forward(engine.inputs([t]), fast[i : i + 1])
        assert (solo[0] - full[i]).abs().max() < ATOL


def test_scores_and_pick(engine):
    b = engine.inputs(TEXTS)
    z = engine.forward(b, rand_fast(engine, len(TEXTS)))
    rows = engine.scores(b, z)
    for i, r in enumerate(rows):
        assert r["logits"] == pytest.approx(z[i, [2, 3]].tolist())
        assert r["tokens"] == b.lengths[i]
        assert r["ranks"] == [int((z[i] > z[i, t]).sum()) + 1 for t in (2, 3)]
        assert pick(r) == int(z[i, 3] > z[i, 2])
    with pytest.raises(ValueError, match="nonfinite"):
        engine.scores(b, torch.full_like(z, float("nan")))


def test_update_bounded_and_lowers_loss(engine):
    b, fast, labels, eligible, receipt = prep(engine)
    before = fast.clone()
    new, stats, feats = update(engine, b, fast, labels, eligible, None, receipt)
    assert torch.equal(fast, before)  # input not mutated
    assert feats.shape[:2] == (len(TEXTS), b.ids.shape[1]) and feats.shape[2] == 32
    assert (new - fast).flatten(1).norm(dim=1).max() <= 0.10001
    for i, s in enumerate(stats):
        wrote = s["step"] > 0
        assert wrote == (not torch.equal(new[i], fast[i]))
        assert s["step"] in (0.0, *(0.1 * 0.5**k for k in range(6)))
        assert (s["after"] < s["loss"]) if wrote else s["after"] == s["loss"]
        if wrote:
            assert pick(s["pre"]) != labels[i]
            assert (new[i] - fast[i]).norm() == pytest.approx(s["step"], rel=1e-4)
    assert any(s["step"] > 0 for s in stats)


def test_update_only_eligible_lanes_write(engine):
    b, fast, labels, _, _ = prep(engine)
    # make every lane a miss by targeting the opposite of the current pick
    pre = engine.scores(b, engine.forward(b, fast))
    labels = [1 - pick(r) for r in pre]
    eligible = [False, True, False, True]
    new, stats, _ = update(engine, b, fast, labels, eligible, None, bind(b, fast, labels, eligible))
    for i in (0, 2):
        assert torch.equal(new[i], fast[i]) and stats[i]["step"] == 0.0 and stats[i]["projected_fraction"] is None
    assert any(not torch.equal(new[i], fast[i]) for i in (1, 3))
    # a correct eligible lane is skipped
    labels = [pick(r) for r in pre]
    new, stats, _ = update(engine, b, fast, labels, [True] * 4, None, bind(b, fast, labels, [True] * 4))
    assert torch.equal(new, fast) and all(s["step"] == 0.0 for s in stats)


def test_update_lane_matches_single_lane_run(engine):
    b, fast, labels, eligible, receipt = prep(engine)
    new, _, _ = update(engine, b, fast, labels, eligible, None, receipt)
    for i, t in enumerate(TEXTS):
        b1 = engine.inputs([t])
        f1, l1, e1 = fast[i : i + 1], [labels[i]], [eligible[i]]
        solo, _, _ = update(engine, b1, f1, l1, e1, None, bind(b1, f1, l1, e1))
        assert (solo[0] - new[i]).abs().max() < 1e-4


def test_project_math(engine):
    g = torch.Generator().manual_seed(3)
    rich = [torch.randn(7, 32, generator=g), torch.randn(5, 32, generator=g)]
    one = torch.randn(1, 32, generator=g)
    low = [one.expand(6, 32).clone()]  # six identical positions: rank one
    q, ranks = project([rich, [], low], torch.device("cpu"))
    assert q.shape == (3, 8, 32) and ranks == [12, 0, 1]  # rank is uncapped, the basis keeps at most eight
    assert not q[1].any() and torch.allclose(q[2][0].abs(), (one[0] / one.norm()).abs(), atol=1e-5)
    eye = torch.eye(8)
    assert (q[0] @ q[0].T - eye).abs().max() < 1e-5
    assert (q[2][0].norm() - 1).abs() < 1e-5 and not q[2][1:].any()
    # leading right-singular subspace spans the feature rows
    x = torch.cat(rich).double()
    v = torch.linalg.svd(x, full_matrices=False)[2][:8]
    assert (q[0].double() @ v.T @ v @ q[0].double().T - eye.double()).abs().max() < 1e-4


def test_project_rank_ignores_float32_rounding_noise():
    g = torch.Generator().manual_seed(3)
    base = torch.randn(3, 32, generator=g)
    x = torch.cat([base, base[:1] * 2 + base[1:2] * 3])  # exactly three-dimensional up to float32 rounding
    assert project([[x]], torch.device("cpu"))[1] == [3]


def test_project_rank_counts_all_nonpadding_features(engine):
    # fewer than eight independent features -> exact count, never silently padded to eight
    x = torch.randn(3, 32, generator=torch.Generator().manual_seed(1))
    q, ranks = project([[x]], torch.device("cpu"))
    assert ranks == [3] and q[0, :3].norm(dim=1).tolist() == pytest.approx([1.0] * 3, abs=1e-5)
    assert not q[0, 3:].any()


def test_protected_update_orthogonal_to_basis_and_norms(engine):
    b, fast, labels, _, _ = prep(engine)
    pre = engine.scores(b, engine.forward(b, fast))
    labels = [1 - pick(r) for r in pre]
    eligible = [True] * 4
    rec = bind(b, fast, labels, eligible)
    _, _, feats = update(engine, b, fast, labels, eligible, None, rec)
    bank = [[feats[i, : b.lengths[i]].cpu()] for i in range(4)]
    q, ranks = project(bank, torch.device("cpu"))
    assert all(1 <= r for r in ranks)
    plain, ps, _ = update(engine, b, fast, labels, eligible, None, rec)
    prot, qs, _ = update(engine, b, fast, labels, eligible, q, rec)
    assert not torch.equal(plain, prot)
    for i in range(4):
        d = prot[i] - fast[i]
        assert (d.norm() <= 0.10001) and (d @ q[i].T).abs().max() < 1e-5 * max(1.0, d.norm().item())
        if qs[i]["step"]:
            assert 0 <= qs[i]["projected_fraction"] <= 1 + 1e-6
            assert d.norm() == pytest.approx(qs[i]["step"], rel=1e-4)
        if ps[i]["step"]:
            assert ps[i]["projected_fraction"] == pytest.approx(1.0, abs=1e-6)


def test_protection_leaves_protected_feature_directions_unchanged(engine):
    # The written delta ignores any feature component lying in the protected subspace.
    b, fast, _, _, _ = prep(engine)
    pre = engine.scores(b, engine.forward(b, fast))
    labels = [1 - pick(r) for r in pre]
    rec = bind(b, fast, labels, [True] * 4)
    _, _, feats = update(engine, b, fast, labels, [True] * 4, None, rec)
    q, _ = project([[feats[i, : b.lengths[i]].cpu()] for i in range(4)], torch.device("cpu"))
    prot, stats, _ = update(engine, b, fast, labels, [True] * 4, q, rec)
    assert any(s["step"] > 0 for s in stats)
    for i in range(4):
        z = feats[i, : b.lengths[i]]
        inside = (z @ q[i].T) @ q[i]
        assert ((inside @ (prot[i] - fast[i]).T).abs().max()) < 1e-5


def test_exhausted_projection_abstains(engine):
    b, fast, _, _, _ = prep(engine)
    pre = engine.scores(b, engine.forward(b, fast))
    labels = [1 - pick(r) for r in pre]
    rec = bind(b, fast, labels, [True] * 4)
    # a Q containing the whole gradient row space leaves nothing to write
    full = torch.linalg.qr(torch.randn(32, 32, generator=torch.Generator().manual_seed(0)))[0][:32]
    qq = torch.zeros(4, 32, 32)
    qq[:] = full
    new, stats, _ = update(engine, b, fast, labels, [True] * 4, qq, rec)
    assert torch.equal(new, fast) and all(s["step"] == 0.0 for s in stats)
    assert all(s["projected_fraction"] < 1e-5 for s in stats)


def test_no_host_or_parent_mutation(engine, host):
    snap = snapshot(host)
    h0 = frozen_hash(host)
    b, fast, labels, eligible, receipt = prep(engine)
    engine.forward(b, fast)
    update(engine, b, fast, labels, eligible, None, receipt)
    assert hook_count(host.model) == 0
    assert all(not p.requires_grad for p in host.model.parameters()) and not host.model.training
    after = host.model.state_dict()
    assert after.keys() == snap.keys() and all(torch.equal(after[k], snap[k]) for k in snap)
    assert frozen_hash(host) == h0
    assert not engine.voice.fast.any()  # base zero branch untouched


def test_frozen_hash_detects_change(host):
    h0 = frozen_hash(host)
    p = next(iter(host.model.parameters()))
    saved = p.detach().clone()  # the host fixture is session scoped: restore it bit for bit
    try:
        with torch.no_grad():
            p.view(-1)[0] += 1.0
        assert frozen_hash(host) != h0
    finally:
        with torch.no_grad():
            p.copy_(saved)
    assert frozen_hash(host) == h0


def test_receipt_binds_inputs_and_branch(engine):
    b, fast, labels, eligible, receipt = prep(engine)
    other = engine.inputs(["0 1 2", "a", "b c", "d e"])
    bad = [
        (other, fast, labels, eligible),
        (b, fast + 1e-3, labels, eligible),
        (b, fast, [1 - labels[0], *labels[1:]], eligible),
        (b, fast, labels, [not eligible[0], *eligible[1:]]),
        (b, fast[[1, 0, 2, 3]], labels, eligible),
    ]
    for args in bad:
        with pytest.raises(ValueError, match="stale receipt"):
            update(engine, *args, None, receipt)
    # the same branch values in a distinct tensor object still bind (content, not identity)
    update(engine, b, fast.clone(), labels, eligible, None, receipt)
    # padding length matters: same ids, different recorded lengths
    b2 = dataclasses.replace(b, lengths=[n + 1 for n in b.lengths])
    with pytest.raises(ValueError, match="stale receipt"):
        update(engine, b2, fast, labels, eligible, None, receipt)


@pytest.mark.parametrize(
    "labels,eligible",
    [
        ([0, 1, 2, 1], [True] * 4),
        ([0, 1, -1, 1], [True] * 4),
        ([0, 1, True, 1], [True] * 4),
        ([0, 1, "1", 1], [True] * 4),
        ([0, 1, 1.0, 1], [True] * 4),
        ([0, 1, None, 1], [True] * 4),
        ([0, 1, 0, 1], [True, 1, True, True]),
        ([0, 1, 0, 1], [True, None, True, True]),
    ],
)
def test_invalid_feedback_fails_closed(engine, labels, eligible):
    b = engine.inputs(TEXTS)
    fast = rand_fast(engine, 4)
    before = fast.clone()
    with pytest.raises(ValueError, match="disputed feedback"):
        update(engine, b, fast, labels, eligible, None, bind(b, fast, labels, eligible))
    assert torch.equal(fast, before)


def test_save_load_round_trip_per_branch(engine, host, tmp_path):
    fams = ["f0", "f1", "f2", "f3"]
    fast = rand_fast(engine, 4)
    engine.save(tmp_path, fams, "protected", fast)
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{f}-protected.pt" for f in fams]
    assert not engine.voice.fast.any()  # the shared engine is reset after saving
    out = engine.load(tmp_path, fams, "protected")
    assert torch.equal(out, fast)
    # each file holds exactly one stream's matrix, not the batch
    raw = torch.load(tmp_path / "f2-protected.pt", weights_only=True)
    assert set(raw) == {"spec", "p", "fast", "checksum"} and raw["fast"].shape == fast.shape[1:]
    assert torch.equal(raw["fast"], fast[2])
    assert (tmp_path / "f2-protected.pt").stat().st_size < 4 * fast.numel() * 4
    # subset resume in a different order
    assert torch.equal(engine.load(tmp_path, ["f3", "f1"], "protected"), fast[[3, 1]])
    # resuming into a brand-new engine reproduces the same logits
    b = engine.inputs(TEXTS)
    again = Engine(host, fixture=True)
    assert (again.forward(b, again.load(tmp_path, fams, "protected")) - engine.forward(b, fast)).abs().max() < ATOL


def test_branches_serialize_separately(engine, tmp_path):
    fams = ["f0", "f1"]
    wa, wb = rand_fast(engine, 2, 1), rand_fast(engine, 2, 2)
    engine.save(tmp_path, fams, "after_a", wa)
    engine.save(tmp_path, fams, "protected", wb)
    engine.save(tmp_path, fams, "plain", wb + 1)
    assert len(list(tmp_path.glob("*.pt"))) == 6
    assert torch.equal(engine.load(tmp_path, fams, "after_a"), wa)
    assert torch.equal(engine.load(tmp_path, fams, "protected"), wb)
    assert torch.equal(engine.load(tmp_path, fams, "plain"), wb + 1)
    hashes = {tensor_hash(engine.load(tmp_path, fams, k)) for k in ("after_a", "protected", "plain")}
    assert len(hashes) == 3


def test_load_rejects_corrupt_or_foreign_checkpoints(engine, host, tmp_path):
    fams = ["f0"]
    engine.save(tmp_path, fams, "k", rand_fast(engine, 1))
    path = tmp_path / "f0-k.pt"
    data = torch.load(path, weights_only=True)
    data["fast"] = data["fast"] + 1e-3
    torch.save(data, path)
    with pytest.raises(ValueError, match="invalid checkpoint"):
        engine.load(tmp_path, fams, "k")
    engine.save(tmp_path, fams, "k", rand_fast(engine, 1))
    wrong = dataclasses.replace(host, revision="fixture-v2")
    with pytest.raises(ValueError, match="base mismatch"):
        Voice.load(wrong, path)
    with pytest.raises(FileNotFoundError):
        engine.load(tmp_path, ["missing"], "k")
