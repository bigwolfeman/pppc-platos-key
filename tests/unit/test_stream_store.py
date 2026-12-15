import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from lab.stream_voice.demo import demo
from lab.stream_voice.store import Reader, Store

X = np.eye(2)
PAIR = [(X, [1, 0])]


def test_round_trip(tmp_path):
    assert demo(tmp_path) == [0, 1]
    s = Store(tmp_path, "demo/explicit-action-and-context-v1")
    assert s.status()["sequence"] == 2
    assert s.status()["previous"] is None
    with pytest.raises(ValueError):
        s.rollback()


def test_fails_closed(tmp_path):
    s = Store(tmp_path, "encoder/v1")
    assert s.reader_path() is None
    for v in [0, 1, False, None, "yes"]:
        with pytest.raises(ValueError):
            s.observe(1, PAIR, verified=v)
    s.observe(1, PAIR, verified=True)
    h = s.stage()
    before = s.status()
    for seq, p in [(1, PAIR), (3, PAIR), (2, PAIR + [(X, [1, np.nan])]), (2, [(X, [0, 0])])]:
        with pytest.raises(ValueError):
            s.observe(seq, p, verified=True)
        assert s.status() == before
    with pytest.raises(ValueError):
        Store(tmp_path, "v2").status()
    s.observe(2, PAIR, verified=True)
    with pytest.raises(ValueError):
        s.promote(h)
    assert s.reader_path() is None
    h = s.stage()
    s.reader_path(candidate=True).write_bytes(b"bad")
    with pytest.raises(ValueError):
        s.promote(h)


def test_content_separation(tmp_path):
    s = Store(tmp_path, "v1")
    s.observe(1, PAIR, verified=True)
    s.promote(s.stage())
    active = s.reader_path()
    reader = Reader.load(active, "v1")
    s.observe(2, [(X, [0, 1])] * 2, verified=True)
    s.stage()
    assert s.reader_path() == active and reader.score(X).argmax() == 0
    assert Reader.load(s.reader_path(candidate=True), "v1").score(X).argmax() == 1
    assert set(np.load(active, allow_pickle=False).files) == {"version", "kind", "w", "encoder", "dim", "count"}


def test_lock_duplicate(tmp_path):
    def send(_):
        try:
            return Store(tmp_path, "v1").observe(1, PAIR, verified=True)
        except ValueError:
            return 0

    with ThreadPoolExecutor(4) as pool:
        assert sum(pool.map(send, range(16))) == 1
    s = Store(tmp_path, "v1")
    s.promote(s.stage())
    assert Reader.load(s.reader_path(), "v1").count == 1


def test_failed_publish(tmp_path, monkeypatch):
    s = Store(tmp_path, "v1")
    s.observe(1, PAIR, verified=True)
    s.promote(s.stage())
    before = s.status()
    replace = os.replace

    def fail(a, b):
        if str(b).endswith("state.json"):
            raise OSError("fixture")
        replace(a, b)

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        s.observe(2, PAIR, verified=True)
    assert s.status() == before
    assert Reader.load(s.reader_path(), "v1").count == 1


def test_batch_matches_whole_stream_with_ties():
    from lab.stream_voice.memory import Memory

    rng = np.random.default_rng(0)
    events = [(rng.normal(size=(9, 23)), rng.integers(0, 5, size=9)) for _ in range(40)]
    ref = Memory(23, "v")
    candidate = Memory(23, "v")
    for x, y in events:
        ref.observe(x, y, verified=True)
    for batch in (events[:10], events[10:]):
        candidate.observe_batch(iter(batch), verified=True)
    assert candidate.count == ref.count > 256
    for a, b in [(candidate.A, ref.A), (candidate.b, ref.b), (candidate.weights(), ref.weights())]:
        np.testing.assert_allclose(a, b, atol=1e-10)
    before = candidate.A.copy()
    assert candidate.observe_batch(events, verified=False) == 0
    with pytest.raises(ValueError):
        candidate.observe_batch(events + [(X, [0, 0])], verified=True)
    np.testing.assert_array_equal(before, candidate.A)


def test_no_cross_event_comparisons():
    from lab.stream_voice.memory import Memory

    m = Memory(2, "v")
    assert m.observe_batch([(X, [0, 0]), (X, [1, 1])], verified=True) == m.count == 0
    assert m.observe_batch([(X, [0, 1])], verified=True) == 1
    with pytest.raises(ValueError):
        m.observe_batch([(X * 1e300, [1, 2])], verified=True)
    assert m.count == 1
