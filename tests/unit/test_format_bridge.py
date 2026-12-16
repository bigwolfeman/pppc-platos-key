import numpy as np

from lab.decision_replay.scorer import digest
from lab.format_bridge import analysis, build
from lab.voice_transfer.prepare import read


def test_rotated_facts():
    rng = np.random.default_rng(13)
    truth = rng.normal(size=(32, 4))
    rot = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    new = truth @ rot + np.array([1, 2, 3, 4])
    fit = analysis.maps(np.stack([truth, new]), truth)
    X = rng.normal(size=(17, 4))
    Y = X @ rot + np.arange(1, 5)
    np.testing.assert_allclose(np.c_[Y, np.ones(17)] @ fit["affine"][1], X, atol=1.0e-9)
    assert np.abs(np.c_[Y, np.ones(17)] @ fit["offset"][1] - X).mean() > 0.1


def test_unique():
    lock = read(build.HERE / "lock.json")
    seen = set()
    for mode, g in build.draw().items():
        v = build.render(g)
        assert digest(v) == lock["capture" if mode == "trial" else "smoke"]["bank"]
        for group in g.values():
            for u in group:
                k = (u["n"], u["q"], u["p"])
                assert k not in seen
                seen.add(k)
                for style in build.STYLES:
                    a = build.prompt(u, style, False)
                    b = build.prompt(u, style, True)
                    assert a != b and "North" in a and "East" in b
    assert len(seen) == 576


def test_aggregation_respects_repeats():
    rows = np.tile([[3, 1], [1, 3]], (256, 1))
    x = np.tile([1.0, -1.0], (9, 256))
    bad = -x.copy()
    bad[:2] = x[:2]
    s = analysis.report({"none": bad, "affine": x, "offset": bad}, rows)
    assert (
        s["saved_vs"]["offset"]["ci"] == [2, 2]
        and s["replication"]["delta"] == 0
        and s["summary"]["affine"]["seven"]["both"] == 1792
    )
