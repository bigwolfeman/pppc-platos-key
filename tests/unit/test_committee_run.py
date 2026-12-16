import numpy as np
import pytest

from lab.committee import data, policy, run


def test_split():
    x = run.read(data.HERE / "split.json")
    ids = [j for block in x.values() for v in block.values() for _, j in v]
    assert len(ids) == len(set(ids)) == 8488
    for name, n in [("train", 6144), ("hard", 1536), ("standard", 768)]:
        assert len(x["trial"][name]) == n
    for name in ("farm_voice", "one_dream"):
        prior = {j for v in run.read(data.HERE.parent / name / "split.json").values() for _, j in v}
        assert not prior & set(ids)


def test_route_order_independent():
    rng = np.random.default_rng(0)
    menus = [rng.normal(size=(k + 2, 17)) for k in range(8)]
    anchors = [1] * 8
    for stream in (0, 12):
        agents = {k: policy.Committee(stream) for k in policy.ARMS}
        a = run.route(agents, menus, anchors, stream, 0)[0]
        b = run.route(dict(reversed(agents.items())), menus, anchors, stream, 0)[0]
        assert a == b and all(t["rival"] != 1 for t in a.values())
        assert a["uniform"]["task"] == a["rival"]["task"] and a["uniform"]["rival"] == a["rival"]["rival"]


def test_no_examiner_in_public_input():
    with pytest.raises(ValueError, match="unexpected features"):
        run.event({"reference_profit": 100})
