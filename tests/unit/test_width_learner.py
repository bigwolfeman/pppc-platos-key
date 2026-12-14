"""Mechanical and algebraic checks, not outcomes of any pretrained task."""

import hashlib
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from lab.binding.bridge import initialize
from lab.evidence_width import learner as w
from lab.evidence_width.cases import BANKS, HERE, materials, read
from lab.evidence_width.run import combine, diag, restore
from lab.meaning.learner import references
from lab.voice_transfer.writer import Engine, frozen_hash


def test_blind_mapping():
    review = read(HERE / "review.json")
    keys = [s for s in ("P+", "P-", "Q+", "Q-") for _ in range(3)]
    for bank in BANKS:
        details = review[bank]
        assert len(details["permutations"]) == 11
        assert details["sha256"] == hashlib.sha256((HERE / f"{bank}.json").read_bytes()).hexdigest()
        for ids, labels in zip(details["permutations"], details["independent_labels"], strict=True):
            assert sorted(ids) == list(range(12))
            assert [keys[i] for i in ids] == labels


def test_signed_fusion():
    # Complementary presentation reversals carry the signal and nuisance in different coordinates.
    z = torch.eye(4)
    v = z[0]
    a = z[1]
    b = z[2]
    x = [v + a + b, v + a - b, -v + a - b, -v + a + b, v + a + b, v + a + b, v + a + b]
    p = {key: {"E": torch.eye(4)} for key in ["cold", "warm"]}
    r = w.fuse(x, [v, v], p)
    assert torch.allclose(r["views"], v) and torch.allclose(r["views32"], v)
    assert torch.allclose(r["sham"], r["full"])
    s = w.fuse(x[2:4] + x[0:2] + x[4:], [v, v], p)
    assert torch.allclose(s["views"], -r["views"])


@pytest.mark.parametrize("width", [32, 4096])
def test_step_equivalence(width):
    torch.manual_seed(5)
    x = w.unit(torch.randn(2, 16, 2, width))
    c = w.unit(torch.randn(2, 16, 2, 32))
    m = torch.randn(2, 16, 2)
    y = torch.randint(0, 2, (2, 16, 2)).float()
    fast, curve = w.adapt(x, c, m, y)
    assert len(curve) == 9
    check = torch.zeros_like(fast)
    for _ in range(8):
        check.requires_grad_(True)
        z = m + torch.einsum("fijd,fdk,fijk->fij", x, check, c)
        v = F.binary_cross_entropy_with_logits(z, y, reduction="sum") / 32
        (g,) = torch.autograd.grad(v, check)
        check = check.detach() - 16 * g
    torch.testing.assert_close(fast, check, atol=1e-5, rtol=1e-5)
    solo, _ = w.adapt(x[:1], c[:1], m[:1], y[:1])
    torch.testing.assert_close(fast[:1], solo)
    # One-family optimal data-dependent span: capacity is not the same as the choice of basis.
    basis = torch.linalg.qr(x[0].flatten(0, 1).T, mode="reduced").Q
    coords = x @ basis
    fit, _ = w.adapt(coords[:1], c[:1], m[:1], y[:1])
    torch.testing.assert_close(basis @ fit, solo, atol=1e-5, rtol=1e-5)


def test_unprivileged_reader(dense, tmp_path):
    host = replace(dense, revision="tiny")
    start = frozen_hash(host)
    engine = Engine(host, True)
    torch.manual_seed(2)
    params = {k: initialize({"c": torch.randn(4, 16, 2, host.d_model)}) for k in ("warm", "cold")}
    data = materials()["smoke"]
    mats, log = w.writer(engine, data["practice"], params)
    gate = {"low": 2, "high": 2, "threshold": 1.0}
    path = tmp_path / "states.pt"
    assert log["bytes"]["full"] == host.d_model * 32 * 4 and log["bytes"]["learned"] == 4096
    torch.save({"matrices": mats, "gate": gate}, path)
    before = diag(engine, params, mats, gate, 4)
    again = restore(path, engine, 4)
    assert before == diag(engine, params, again["matrices"], gate, 4)
    rows, _, _ = w.reader(engine, data["questions"], params, mats, gate)
    for row in rows:
        assert row["scores"]["gate"] == row["scores"]["fixed"] == row["scores"]["full"]
        assert row["scores"]["native"] == row["scores"]["repeat"]
        assert abs(sum(row["views"]) / 4 - row["vote"]) < 1e-5
    report, _ = combine(data, log, rows, references(engine, data["context"]), True)
    assert report["smoke"]
    assert frozen_hash(host) == start
    with pytest.raises(ValueError):
        w.reader(engine, data["truth"], params, mats, gate)
