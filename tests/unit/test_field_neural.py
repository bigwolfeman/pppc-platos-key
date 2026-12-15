"""No simulator or host download; admissions, orientation and as-of checks."""

import pytest
import torch

from lab.field_views import data, learner, run


def test_views():
    p = data.smoke()[0]["prompt"]
    for i in range(4):
        ctx, names, o = data.parse(data.view(p, i))
        assert ctx == p.splitlines()[0] and names[i % 2] == "River" and o[data.LABELS[i // 2]] == "amber"
        assert data.view(data.view(p, i), i) == p
    with pytest.raises(ValueError):
        data.view(p.replace("Stone:", "River:"), 1)


def test_orientation():
    x = torch.eye(3)
    v = learner.fuse([x, x, -x, -x])
    assert all(torch.equal(x, t) for t in v.values())
    assert set(learner.fuse([x])) == {"one"}


def features(n):
    torch.manual_seed(0)
    return {
        **learner.fuse([torch.randn(n, 8) for _ in range(4)]),
        "c": learner.unit(torch.randn(n, 32)),
        "m": torch.randn(n),
    }


def test_autograd_ordinary():
    f = features(5)
    y = [0, 1, 1, 0, 1]
    mats, loss = learner.fit(f, list(range(5)), y)
    for i, arm in enumerate(learner.KEYS):
        w = torch.zeros(8, 32, requires_grad=True)
        target = torch.tensor(y).float()
        x = f[arm if arm != "swap" else "four"]
        if arm == "swap":
            target = 1 - target
        for _ in range(8):
            p = f["m"] + ((x @ w) * f["c"]).sum(-1)
            l = torch.nn.functional.binary_cross_entropy_with_logits(p, target)
            w = w - 16 * torch.autograd.grad(l, w)[0]
        torch.testing.assert_close(w, mats[i])
        assert loss[0][i] > loss[-1][i]


def test_threshold_and_future_invariance(tmp_path):
    rows = data.smoke() + [dict(r, t=r["t"] + 20, id="x" + r["id"]) for r in data.smoke()]
    rows[1]["reward"] = [0, 0]
    f = features(40)
    a, la = learner.writer(rows, f, rows)
    assert la["smoke-20"]["n"] == 19
    for r in rows[20:]:
        r["reward"].reverse()
    b, lb = learner.writer(rows, f, rows)
    assert la["smoke-20"] == lb["smoke-20"] and la["smoke-40"] != lb["smoke-40"]
    p = tmp_path / "a.pt"
    torch.save(a, p)
    assert set(learner.restore(p, 8)[0]) == set(b)
    with pytest.raises(ValueError):
        learner.restore(p, 32)
    with pytest.raises(ValueError):
        learner.writer(rows, f, rows[::-1])


def test_no_signal_no_step():
    assert not learner.fit(features(5), [], [])[0].any()
    with pytest.raises(ValueError):
        run.serve(None, data.smoke(), None, {}, False)


def test_full_fixture():
    run.fixture()
