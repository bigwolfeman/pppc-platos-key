"""No benchmark optimization. One arbitrary next token on tiny random frozen models."""

from dataclasses import replace

import pytest
import torch

from lab.decision_replay.adaptation import Intervention


@pytest.mark.parametrize("model", ["dense", "hybrid"])
@pytest.mark.parametrize("site", [1, "model.layers.1.mlp.down_proj"])
def test_tiny_resume_and_rollback(model, site, request, tmp_path):
    host = replace(request.getfixturevalue(model), revision="fixture-v1")
    ids = torch.tensor([3, 4, 5, 6, 7])
    original = {k: v.clone() for k, v in host.model.state_dict().items()}

    def fresh():
        layer = Intervention(host, "Cedar", "fixture-a", site)
        return layer, torch.optim.AdamW(layer.parameters(), lr=0.005)

    layer, opt = fresh()
    baseline = layer.logits(host, ids, "Cedar", enabled=False)
    assert torch.equal(layer.logits(host, ids, "Cedar"), baseline)
    losses = [layer.update(host, ids, 3, opt) for _ in range(4)]
    assert losses[-1] < losses[0]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())
    assert set(layer.state_dict()) == {"a", "b"}
    path = tmp_path / "candidate.pt"
    layer.save(path, opt, 4)
    expected = layer.update(host, ids, 3, opt)
    resumed, opt2 = fresh()
    assert resumed.restore(path, opt2) == 4 and opt2.param_groups[0]["lr"] == 0.005
    assert resumed.update(host, ids, 3, opt2) == pytest.approx(expected)
    assert torch.equal(resumed.logits(host, ids, "Cedar"), layer.logits(host, ids, "Cedar"))
    assert not torch.equal(resumed.logits(host, ids, "Cedar"), baseline)
    assert torch.equal(resumed.logits(host, ids, "Slate"), baseline)
    assert torch.equal(resumed.logits(host, ids, "Cedar", enabled=False), baseline)
    assert all(torch.equal(v, original[k]) for k, v in host.model.state_dict().items())
    with pytest.raises(ValueError, match="base mismatch"):
        layer.logits(replace(host, revision="new"), ids, "Cedar")
    with pytest.raises(ValueError, match="incompatible"):
        Intervention(host, "Cedar", "revoked", site).restore(path, opt2)
