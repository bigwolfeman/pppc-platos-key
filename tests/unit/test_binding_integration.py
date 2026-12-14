"""Engineering gates for the shared readout, field isolation, native decline and frozen parent."""

from dataclasses import replace

import pytest
import torch

from lab.binding import bridge, neural
from lab.binding.data import spans
from lab.binding.run import scope_check
from lab.voice_transfer.writer import Engine, frozen_hash


def test_text_boundary():
    for report in ["North: production\nEast: draft", "East: draft\nNorth: production"]:
        text = f"Project Alder: Which report?\n{report}\nReply with North or East."
        assert [text[a:b] for a, b in spans(text)] == ["Alder", "production", "draft"]
    with pytest.raises(ValueError):
        spans("bad text")


def test_visible_field_only_bilinear():
    f = {"c": torch.randn(2, 3, 2, 64), "e": torch.randn(2, 3, 2, 64), "m": torch.randn(2, 3, 2)}
    p = bridge.initialize(f)
    mat = torch.randn(2, 32, 32)
    base = bridge.read(f, p, mat)
    assert torch.equal(base, bridge.read({**f, "m": torch.randn_like(f["m"])}, p, mat))
    assert torch.equal(base, -bridge.read({**f, "e": -f["e"]}, p, mat))
    assert torch.allclose(base.flip(-1), bridge.read({"c": f["c"].flip(2), "e": f["e"].flip(2), "m": f["m"]}, p, mat))
    assert torch.allclose(base, bridge.read({**f, "y": torch.ones_like(f["m"])}, p, mat))
    with pytest.raises(ValueError):
        scope_check({"cold": p, "warm": p, "example": "bad"}, 0, 64)


@pytest.mark.parametrize("model", ["dense", "hybrid"])
def test_full_head(request, model):
    host = replace(request.getfixturevalue(model), revision="tiny")
    e = Engine(host, True)
    before = frozen_hash(host)
    rows = [
        {"prompt": f"row {i}", "id": str(i), "family": i // 12, "gold": [0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1][i % 12]}
        for i in range(24)
    ]
    b, p = neural.batch(e, rows)
    x, h, z, again = neural.native(e, b, p, True)
    assert torch.equal(z, again)
    delta = torch.linspace(-1.0, 1.0, len(rows))
    after = neural.emit(e, h, delta)
    assert torch.allclose(neural.difference(neural.values(after, e)) - x["m"], delta, atol=1e-5)
    y = neural.label_tensor(rows, 6, e.device)
    fast, loss = neural.linear_fit(e, b, y, "linear_diff")
    assert len(loss) == 9 and fast.shape == (2, host.d_model, 32)
    assert torch.isfinite(fast).all() and fast.norm() > 0
    assert torch.equal(neural.swapped(y).flip(-1), y)
    assert frozen_hash(host) == before


def test_bridge_has_no_test_pair_lookup():
    f = {"c": torch.randn(2, 8, 2, 64), "e": torch.randn(2, 8, 2, 64), "m": torch.randn(2, 8, 2)}
    p = bridge.initialize(f)
    mat = torch.randn(2, 32, 32)
    base = bridge.read(f, p, mat)
    other = {k: v.clone() for k, v in f.items()}
    for x in other.values():
        x[1] = 0
        x[0, 0, 1] = 0
        x[0, 1:] = 0
    assert torch.equal(base[0, 0, 0], bridge.read(other, p, mat)[0, 0, 0])


def test_reader_headers_are_separated():
    from lab.binding import score
    from lab.binding.data import materials

    data = materials()
    assert set(data) == {"smoke", "warm", "practice", "questions", "truth", "context"}
    assert len(data["practice"]) == 384 and len(data["questions"]) == 512
    assert all(set(r) == {"id", "family", "prompt"} for r in data["questions"])
    facts = [{**v, "pred": dict.fromkeys(score.ARMS, 0)} for v in data["truth"]]
    result = score.compare(facts)
    assert result["arms"]["native"]["conflict"]["quartets"]["correct"] == 0
    for part in [data["warm"], data["smoke"], data]:
        practice = part["practice"]
        for i in range(0, len(practice), 12):
            for j in range(0, 12, 2):
                a, b = practice[i + j : i + j + 2]
                assert a["prompt"].split(": ", 1)[1] == b["prompt"].split(": ", 1)[1]
                assert (a["gold"] != b["gold"]) == (j < 8)
