import numpy as np
import pytest

from lab.farm_search import policy, run


def fixture(n=80):
    rng = np.random.default_rng(18)
    pairs = []
    for i in range(n):
        x = rng.normal(size=(2, 17))
        x[:, :7] = np.arange(14).reshape(2, 7)
        x[:, 7] = [int(i % 2 == 0), int(i % 2 == 1)]
        pairs.append((i, 0, (0, "a", "b"), x, 0.0, i % 2))
    return pairs


def test_network_and_static_compare(tmp_path):
    pairs = fixture()
    w, c = policy.fit(pairs, "learned", 40)
    s, _ = policy.fit(pairs, "static", 40)
    assert c[-1] < c[0]
    path = tmp_path / "state.npz"
    np.savez(path, **w)
    restored = policy.restore(path)
    x, _, _ = policy.tensors(pairs)
    np.testing.assert_array_equal(policy.forward(restored, x), policy.forward(w, x))
    report = policy.prequential(pairs, restored, s)
    assert report["matched"] == 40
    assert report["arms"]["static"]["offset_switched"] == report["arms"]["fixed"]["both"] == 0
    assert report["arms"]["early"]["both"] > 30
    np.savez(path, **w, labels=np.zeros(80))
    with pytest.raises(ValueError):
        policy.restore(path)


def test_no_identity_or_grades(tmp_path):
    with pytest.raises(ValueError, match="exposure"):
        run.choose(tmp_path, [{"reference_profit": 100}], dict.fromkeys(run.stats.ARMS), 1.0)


def test_plan_order():
    assert (
        policy.encode({"harvest": [], "sell": [], "buy_seeds": [], "plant": []})
        == '{"harvest":[],"sell":[],"buy_seeds":[],"plant":[]}'
    )


def test_inversion_and_bounded():
    pairs = fixture()
    a, _ = policy.fit(pairs, "inverted", 40)
    b, _ = policy.fit(pairs, "learned", 40)
    x, _, _ = policy.tensors(pairs)
    va, vb = policy.forward(a, x), policy.forward(b, x)
    assert np.isfinite(va).all() and abs(va).max() <= 1.5
    assert np.mean(np.diff(va, axis=1) * np.diff(vb, axis=1) < 0) > 0.9
