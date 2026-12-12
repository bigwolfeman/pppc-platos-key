"""Use random in-memory models to validate patches, never test scientific outcomes."""

import hashlib
import re
from dataclasses import replace

import pytest
import torch

from lab.latent_scope.families import SMOKE
from lab.latent_scope.intervention import ORDERS, corrections, measure, validate_tokens


def test_minimal_projection_and_independent_gate():
    r = torch.Generator().manual_seed(0)
    free = torch.randn(2, 48, generator=r)
    teacher = torch.randn(2, 48, generator=r)
    centers = torch.stack((free, teacher))
    h = free[0].clone()
    contrast = teacher[1] - teacher[0]
    out, guess, stats = corrections(h, teacher[1], centers, 1, "fixture")
    assert guess == 0 and torch.equal(out["automatic"], out["opposite"])
    assert torch.equal(out["automatic"], corrections(h, teacher[0], centers, 0, "fixture")[0]["automatic"])
    assert torch.equal(out["self"], h)
    assert torch.dot(out["projection"] - teacher[1], contrast).abs() < 1e-4
    assert (out["projection"] - h).norm().item() == pytest.approx(stats["projection_distance"])
    assert (out["random"] - h).norm().item() == pytest.approx(stats["projection_distance"])
    assert not torch.allclose(out["projection"], out["random"])
    with pytest.raises(ValueError, match="zero contrast"):
        corrections(h, h, torch.stack((free, teacher[[0, 0]])), 1, "fixture")


class SimTok:
    pad_token_id = 0

    def __init__(self, n):
        self.n = n

    def encode(self, text, **kwargs):
        def code(word):
            if word in ("A", "B", "C"):
                return 1 + "ABC".index(word)
            return 4 + int(hashlib.sha256(word.encode()).hexdigest(), 16) % (self.n - 4)

        return list(map(code, re.findall(r"\w+|[^\w\s]", text)))


@pytest.mark.parametrize("name", ["dense", "hybrid"])
def test_synthetic_grid(name, request):
    host = request.getfixturevalue(name)
    host = replace(host, tok=SimTok(host.model.config.vocab_size))
    assert validate_tokens(host.tok, SMOKE, 0) < 512
    rows = measure(host, SMOKE, 0, layer=1)
    assert len(rows) == 24
    for i in range(0, 24, 6):
        pair = rows[i : i + 6]
        assert [tuple(x["order"]) for x in pair] == list(ORDERS)
        assert len({x["inferred_scope"] for x in pair}) == 1
        assert all(x["logits"]["base"] == x["logits"]["self"] for x in pair)
        assert all(x["gold"] == (x["scope"] ^ int(x["binding"] == "reversed")) for x in pair)
