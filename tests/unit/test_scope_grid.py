import numpy as np

from lab.decision_replay.scorer import digest
from lab.scope_grid import build, grid
from lab.voice_transfer.prepare import read


def test_fact_swap():
    for mode, g in build.draw().items():
        assert (
            digest(build.bank(g)) == read(build.HERE / "lock.json")["smoke" if mode == "smoke" else "capture"]["bank"]
        )
        for x in g["audit"]:
            for v in build.VERBS:
                a = build.prompt(x, v, True, False)
                b = build.prompt(x, v, False, False)
                assert sorted(a.split()) == sorted(b.split()) and a != b and build.decode(a) == build.decode(b)


def test_use_no_anchors():
    rng = np.random.default_rng(1)
    q = build.bank(build.draw()["smoke"])["audit"]
    x = rng.normal(size=(144, 64))
    w = grid.weights(1, 64)
    pred, flags = grid.policies(x, w, q, np.ones(144))
    a = x @ w[0, :, :-1].T + w[0, :, -1]
    np.testing.assert_array_equal(flags["support"].ravel(), a[:, 4] > 0)
    assert (pred["common"] == pred["support"]).all()
    assert flags["lexical"][0].tolist() == [False, False, True, True, False, False] * 2
