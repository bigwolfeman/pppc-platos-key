import json
import shutil

import numpy as np
import pytest

from lab.portable_rehearsal import demo
from lab.portable_rehearsal.learner import Writer
from lab.portable_rehearsal.serve import predict, states


def test_data_and_charges():
    demo.check(demo.DATA)
    bank = states(demo.DATA / "practice.npz")
    assert bank.shape == (616, 4096)
    assert np.isfinite(bank).all()
    assert demo.labels("practice", 0).shape == (16, 616)
    assert json.loads((demo.DATA / "acting.json").read_text()) == json.loads(
        (demo.HERE.parent / "spikes/matched-bit-refit/acting.json").read_text()
    )


def test_one_bit_and_no_duplicate_feedback(tmp_path):
    m = Writer(3, chunk=2, passes=8)
    v = np.array([1.0, 2.0, 3.0])
    draws = np.array([0.2, 0.1])
    a = m.choose(v, draws)
    a[0] = 3
    v *= 3
    with pytest.raises(RuntimeError):
        m.choose(v, draws)
    with pytest.raises(ValueError):
        m.observe([2])
    with pytest.raises(RuntimeError):
        m.export(tmp_path / "early.npz")
    assert m.n == 0 and m.updates == 0
    m.observe([False])
    assert m.updates == 1 and len(m.buffer) == 1 and m.weight[0, 0, 0] < 0
    with pytest.raises(RuntimeError):
        m.observe([1])
    m.choose(v, draws)
    m.observe([1])
    assert m.updates == 16 and not m.buffer and m.n == 2
    m.choose(v, draws)
    m.observe([1])
    m.flush()
    m.flush()
    assert m.updates == 24
    np.testing.assert_allclose(m.total, [7.0, 14.0, 21.0])


def test_clean_snapshot_and_scope(tmp_path):
    m = Writer(4, 2, chunk=16)
    f = tmp_path / "w.npz"
    x = np.eye(4)
    m.choose(x[0], [0.9, 0.5])
    m.observe([1, 0])
    m.export(f, 1)
    with np.load(f, allow_pickle=False) as d:
        assert set(d.files) == {"weight", "center"}
        assert d["weight"].shape == (4, 1, 4)
        np.testing.assert_array_equal(d["weight"], m.weight[:, 1:2])
    a = predict(f, x)
    m.flush()
    assert np.array_equal(a, predict(f, x))
    with pytest.raises(ValueError):
        predict(f, np.ones((2, 1)))
    for bad in [np.array([np.inf] * 4), np.zeros((1, 4)), np.ones(4, dtype=int)]:
        with pytest.raises(ValueError):
            m.choose(bad, [0.5, 0.5])


def test_corrupt_manifest(tmp_path):
    shutil.copy(demo.DATA / "manifest.json", tmp_path)
    (tmp_path / "practice.npz").write_bytes(b"broken")
    with pytest.raises((ValueError, FileNotFoundError)):
        demo.check(tmp_path)


def test_one_pass_first_block():
    model, practice = demo.practice(states(demo.DATA / "practice.npz"), 0, "once")
    assert model.n == model.updates == 616
    assert not model.buffer
    pred = demo.serve(model)
    expected = demo.labels("audit", 0)
    np.testing.assert_array_equal((pred == expected).reshape(4, -1).sum(1), [1124, 1017, 1196, 1168])
    np.testing.assert_array_equal(practice, [924, 855, 980, 992])
