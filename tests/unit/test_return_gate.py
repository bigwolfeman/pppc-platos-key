import numpy as np

from lab.decision_replay.scorer import digest
from lab.return_gate import build, learn
from lab.voice_transfer.prepare import read


def test_new_and_disjoint():
    seen = set()
    prior = (build.worlds.draw(), build.old.draw(), build.old.prior.draw())
    excluded = {
        (u["n"], u["q"], min(u["p"], 100 - u["p"]))
        for s in prior
        for m in s.values()
        for rows in m.values()
        for u in rows
    }
    for mode, g in build.draw().items():
        bank = build.bank(g)
        assert digest(bank) == read(build.HERE / "lock.json")["smoke" if mode == "smoke" else "capture"]["bank"]
        assert len(bank["practice"]) == len(g["practice"]) * 2
        for role, items in g.items():
            for t in items:
                k = t["n"], t["q"], min(t["p"], 100 - t["p"])
                assert k not in seen | excluded and (t["n"] * t["p"]) % 100 == 0
                seen.add(k)
                assert ("style" in t) == (role == "practice")


def test_gate_uses_only_competing_actions():
    r = np.array([[1.0, 0.5], [0, -1], [1, 0]])
    x = np.array([[-1.0], [1.0], [2.0], [3.0]])
    c = np.array([[50, 5], [1, 6], [4, 3], [3, 3]])
    a, info = learn.fit(x, r, c, 0)
    assert info["informative"] == 2 and info["disagree"] == 3 and info["favor_second"] == 1
    assert np.array_equal(learn.margin(x, r)[:, 1:] > 0, [[False, False], [False, True], [False, True], [False, True]])
    c[0] = [5, 90]
    b, _ = learn.fit(x, r, c, 0)
    np.testing.assert_array_equal(a["sign"], b["sign"])
    assert not np.array_equal(a["direct"], b["direct"])
    np.testing.assert_array_equal(learn.fit(x[:1], r, c[:1], 0)[0]["sign"], r[0])
    assert info["rival_ticks"] == 5 + 1 + 4 + 3


def test_prefix_invariance():
    rng = np.random.default_rng(62)
    x = rng.normal(size=(48, 60))
    r = rng.normal(size=(1, 3, 61))
    c = rng.integers(10, 40, size=(48, 2))
    base, logs = learn.collect(x, r, c)
    order = logs[0]["actionable.8"]["indices"]
    changed = c.copy()
    changed[np.setdiff1d(np.arange(48), order)] = [1, 100]
    other, _ = learn.collect(x, r, changed)
    for k in base:
        if k.startswith("actionable.8."):
            np.testing.assert_array_equal(base[k], other[k])


def test_primal():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(24, 10))
    y = rng.normal(size=24)
    w = learn.ridge(x, y, None)
    a = x - x.mean(0)
    ref = np.linalg.solve(a.T @ a + 0.01 * np.sum(a * a) / len(x) * np.eye(10), a.T @ (y - y.mean()))
    np.testing.assert_allclose(w[:-1], ref, atol=1e-9)
    assert abs(learn.margin(x, w).mean() - y.mean()) < 1.0e-10


def test_label_exchange_keeps_channels(tmp_path):
    import torch

    from lab.return_gate.offline import inputs, sha

    x = torch.arange(24).reshape(4, 6)
    z = torch.tensor([[0, 1], [1, 0], [1, 1], [1, 1]])
    p = tmp_path / "practice.pt"
    torch.save({"x": x, "z": z}, p)
    meta = {"files": {p.name: sha(p)}, "roles": {"practice": {"inputs": digest([1, 2])}}}
    data, m = inputs(tmp_path, meta, "practice", [1, 2])
    np.testing.assert_array_equal(data, np.stack([np.arange(6) + 3, np.arange(6) + 15]))
    np.testing.assert_array_equal(m, [1, 0])
