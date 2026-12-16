import numpy as np

from lab.decision_replay.scorer import digest
from lab.query_voice import learn, worlds
from lab.voice_transfer.prepare import read


def test_inputs_and_heldout_percentages():
    keys = set()
    for mode, tasks in worlds.draw().items():
        meta = read(worlds.HERE / "lock.json")["smoke" if mode == "smoke" else "capture"]
        assert digest(tasks) == meta["hashes"]["tasks"]
        assert digest(worlds.bank(tasks)) == meta["bank"]
        for name, g in tasks.items():
            for w in g:
                key = (w["n"], w["q"], w["p"])
                assert key not in keys
                keys.add(key)
                assert (w["p"] % 3 == 0) == (name == "audit")
            if name in ("matched", "audit"):
                for a, b in zip(g[::2], g[1::2], strict=True):
                    assert a["seed"] == b["seed"] and a["p"] != b["p"] and a["n"] == b["n"] and a["q"] == b["q"]


def test_actual_sql_answer():
    x = worlds.costs({"n": 500, "q": 5, "p": 20, "seed": 5}, True)
    assert 0 < x[2] < x[1] and x[3] == sum(1 + (i * 71) % 103 for i in range(100))


def test_extra_contrast_keeps_constant():
    rng = np.random.default_rng(55)
    x = rng.normal(size=(24, 12))
    y = rng.normal(size=24)
    J = np.kron(np.eye(12), np.array([[2.5, -1.5], [-1.5, 2.5]]))
    ref = np.linalg.solve(x.T @ J @ x + 0.1 * np.eye(12), x.T @ J @ y)
    np.testing.assert_allclose(ref, learn.train(x, y, "contrast", 0), atol=1.0e-11)


def test_trial_independent():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(80, 2, 4, 16))
    f = rng.normal(size=(80, 4))
    w = learn.states(x[:32], f[:32])
    m = learn.apply(x[32:], f[32:], w)
    y = rng.normal(size=48)
    a = learn.fit(m, y)
    y[24:] *= -1
    b = learn.fit(m, y)
    for k in a:
        np.testing.assert_allclose(a[k], b[k] * (-1 if "independent" in k else 1))
