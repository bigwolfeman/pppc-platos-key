import numpy as np
import pytest

from lab.portable_rehearsal.learner import Writer
from lab.rehearsal_transfer import study as s


def test_provider_is_single_use():
    v = s.Feedback(np.zeros((16, 3), int), [1, 1, 1])
    a = np.zeros(16, int)
    assert v.observe(0, a).all()
    for t in (0, 2):
        with pytest.raises(ValueError):
            v.observe(t, a)
    assert v.n == 1


def test_planted_and_saved(tmp_path):
    # With separated clusters, one-bit rejection and occasional success identify four actions.
    rng = np.random.default_rng(314)
    truth = rng.integers(0, 4, 256)
    x = np.eye(4)[truth]
    m = Writer(4, chunk=32)
    for i, v in enumerate(x):
        a = m.choose(v, rng.random(2))
        m.observe(a == truth[i])
    m.flush()
    m.export(tmp_path / "reader.npz")
    out = s.predict(tmp_path / "reader.npz", np.eye(4))
    np.testing.assert_array_equal(out, np.arange(4)[None])
    logits = np.eye(4) - m.total / m.n
    logits = (logits / np.linalg.norm(logits, axis=1, keepdims=True)) @ m.weight[:, 0]
    loss = np.logaddexp.reduce(logits, axis=-1) - logits.diagonal()
    assert loss.mean() < np.log(4)


def test_small_stream_shapes(tmp_path):
    f = tmp_path / "fit"
    f.mkdir()
    (tmp_path / "predict").mkdir()
    (tmp_path / "grade").mkdir()
    for i in range(2):
        s.fit_block((f, i, True))
        s.choose_block((tmp_path, i, True))
    d = s.assess(tmp_path, True)
    assert d["balanced"]["32"]["practice_n"] == 256 and d["balanced"]["32"]["arms"]["fixed"]["test"] == 64


def test_writer_matches_original_stream_math():
    from lab.bias_stream import core

    rng = np.random.default_rng(72)
    x = rng.normal(size=(32, 96)).astype("f")
    truth = rng.integers(0, 4, (16, 32))
    u = rng.random((32, 3))
    snaps, log = core.train(x, truth, u, prefixes=(1, 16, 32))
    ix = core.NAMES.index("eps1_zero")
    w = Writer(96, 16, passes=1)
    feedback = s.Feedback(truth, u[:, 2])
    for i, row in enumerate(x):
        action = w.choose(row, u[i, :2])
        bit = feedback.observe(i, action)
        np.testing.assert_array_equal(action, log["actions"][ix, :, i])
        np.testing.assert_array_equal(bit, log["bits"][ix, :, i])
        w.observe(bit)
        if (i + 1) in snaps:
            np.testing.assert_array_equal(w.weight, snaps[i + 1]["W"][core.WIDX["eps1_zero"]])


def test_frequency_reference_and_privileged_mode(tmp_path):
    y = s.oracle("practice", 0, True)
    x = s.features("practice", True)
    _, u = s.schedule(0, len(x))
    a, b = s.interact(x, u[:, :2], s.Feedback(y, u[:, 2]), "prior", tmp_path, True)
    archive = np.load(tmp_path / "prior.npy")
    for k, n in enumerate(s.steps(True)):
        score = np.zeros((16, 4))
        for j in range(4):
            seen = a[:, :n] == j
            score[:, j] = (1 + (b[:, :n] * seen).sum(1)) / (4 + seen.sum(1))
        np.testing.assert_array_equal(score.argmax(1), archive[k])
        np.testing.assert_array_equal(a[:, k], np.full(16, k))
    assert (y[:4] == np.arange(4)[:, None]).sum() == 32
    assert (y[8:12] == np.arange(4)[:, None]).sum() == 80
