"""Streaming preference memory on fabricated vectors (no data, network or GPU)."""

from __future__ import annotations

import zipfile
from itertools import combinations

import numpy as np
import pytest

from lab.farm_voice.readout import linear
from lab.stream_voice import memory as mem
from lab.stream_voice.memory import Memory, Reader

ENC = "fake-model@rev0+render:abc123"


def make_events(seed=0, dim=6, sizes=(5, 4, 7, 3), levels=4):
    g = np.random.default_rng(seed)
    return [(g.normal(size=(n, dim)) * 3 + 2, g.integers(0, levels, size=n).astype(float)) for n in sizes]


def brute(events, dim, pooled_with_readout=True):
    """Reference: explicit pair matrix, ridge with s = mean |d|^2; optionally also the farm readout."""
    d, y = [], []
    for x, r in events:
        for i, j in combinations(range(len(x)), 2):
            if r[j] != r[i]:
                d.append(x[j] - x[i])
                y.append(np.sign(r[j] - r[i]))
    if not d:
        return np.zeros(dim), 0
    d, y = np.array(d), np.array(y)
    s = np.sum(d * d) / len(d)
    w = np.linalg.solve(d.T @ d + s * np.eye(dim), d.T @ y)
    if pooled_with_readout:
        xs = np.vstack([x for x, _ in events])
        pairs, off = [], 0
        for x, r in events:
            pairs += [
                (off + i, off + j, np.sign(r[j] - r[i])) for i, j in combinations(range(len(x)), 2) if r[j] != r[i]
            ]
            off += len(x)
        np.testing.assert_allclose(w, linear(xs, np.array(pairs, dtype=float).T.astype(int)), rtol=1e-8, atol=1e-10)
    return w, len(d)


def fill(events, dim=6):
    m = Memory(dim, ENC)
    for x, r in events:
        m.observe(x, r, verified=True)
    return m


def snap(m):
    return m.A.copy(), m.b.copy(), m.count


def same(m, s):
    assert m.count == s[2] and np.array_equal(m.A, s[0]) and np.array_equal(m.b, s[1])


# ---- equivalence to batch ridge -------------------------------------------------------------


@pytest.mark.parametrize("dim,sizes", [(6, (5, 4, 7, 3)), (3, (6, 6)), (40, (5, 4))])  # d < n and d > n
def test_matches_batch_ridge_and_readout(dim, sizes):
    ev = make_events(1, dim, sizes)
    m = fill(ev, dim)
    w, count = brute(ev, dim)
    assert m.count == count
    np.testing.assert_allclose(m.reader().w, w, rtol=1e-8, atol=1e-10)
    q = np.random.default_rng(9).normal(size=(11, dim))
    np.testing.assert_allclose(m.reader().score(q), q @ w, rtol=1e-8, atol=1e-9)


def test_statistics_match_definition_exactly_in_form():
    ev = make_events(2, 5, (6, 5))
    m = fill(ev, 5)
    a, b = np.zeros((5, 5)), np.zeros(5)
    for x, r in ev:
        for i, j in combinations(range(len(x)), 2):
            if r[j] != r[i]:
                d = x[j] - x[i]
                a += np.outer(d, d)
                b += d * np.sign(r[j] - r[i])
    np.testing.assert_allclose(m.A, a, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(m.b, b, rtol=1e-11, atol=1e-11)
    assert m.A.dtype == m.b.dtype == np.float64
    assert np.array_equal(m.A, m.A.T)


def test_scale_is_trace_over_count():
    ev = make_events(3)
    m = fill(ev)
    s = np.trace(m.A) / m.count
    np.testing.assert_array_equal(m.weights(), np.linalg.solve(m.A + s * np.eye(6), m.b))


def test_event_order_row_permutation_and_shift_invariance():
    ev = make_events(4)
    base = fill(ev).weights()
    np.testing.assert_allclose(fill(ev[::-1]).weights(), base, rtol=1e-9, atol=1e-12)
    g = np.random.default_rng(5)
    perm = []
    for x, r in ev:
        p = g.permutation(len(x))  # reverses some pair orientations: d and y both flip
        perm.append((x[p], r[p]))
    np.testing.assert_allclose(fill(perm).weights(), base, rtol=1e-9, atol=1e-12)
    shifted = [(x + g.normal(size=6) * 1e3, r + 17.5) for x, r in ev]  # per-event offsets, reward shift
    np.testing.assert_allclose(fill(shifted).weights(), base, rtol=1e-6, atol=1e-9)
    scaled_reward = [(x, r * 5 - 3) for x, r in ev]  # y is a sign, so reward scale is irrelevant
    np.testing.assert_allclose(fill(scaled_reward).weights(), base, rtol=1e-9, atol=1e-12)


def test_one_batch_equals_split_events_only_when_graphs_match():
    # Two events are not one event: cross-event pairs must never be formed.
    (x1, r1), (x2, r2) = make_events(6, 4, (4, 4))
    split = fill([(x1, r1), (x2, r2)], 4)
    joint = fill([(np.vstack([x1, x2]), np.concatenate([r1, r2]))], 4)
    assert split.count < joint.count or np.all(r1 == r1[0])
    w, c = brute([(x1, r1), (x2, r2)], 4)
    assert split.count == c
    np.testing.assert_allclose(split.reader().w, w, rtol=1e-8, atol=1e-10)


def test_ties():
    x = np.random.default_rng(7).normal(size=(4, 3))
    m = Memory(3, ENC)
    assert m.observe(x, np.array([1.0, 1.0, 1.0, 1.0]), verified=True) == 0
    assert m.count == 0 and not m.A.any() and not m.b.any()
    assert m.observe(x, np.array([0.0, 0.0, 1.0, 1.0]), verified=True) == 4  # 2*2 strict pairs, 2 tied pairs skipped
    assert m.count == 4
    w, c = brute([(x, np.array([0.0, 0.0, 1.0, 1.0]))], 3)
    assert c == 4
    np.testing.assert_allclose(m.reader().w, w, rtol=1e-9, atol=1e-12)
    assert m.observe(x[:1], np.array([2.0]), verified=True) == 0  # single row: no pair
    assert m.count == 4


def test_identical_vectors_with_different_rewards_serve_zeros_not_nan():
    m = Memory(3, ENC)
    x = np.ones((2, 3))
    assert m.observe(x, np.array([0.0, 1.0]), verified=True) == 1
    assert m.count == 1 and not m.A.any()
    assert not m.reader().w.any()


def test_bias_free_orientation_antisymmetry():
    # Swapping which option is preferred flips the weights exactly.
    x = np.random.default_rng(8).normal(size=(5, 4))
    r = np.array([0.0, 2.0, 1.0, 3.0, -1.0])
    np.testing.assert_allclose(fill([(x, -r)], 4).weights(), -fill([(x, r)], 4).weights(), rtol=1e-10, atol=1e-13)


# ---- no mutation ----------------------------------------------------------------------------


def bad_inputs():
    x = np.random.default_rng(10).normal(size=(3, 4))
    r = np.array([0.0, 1.0, 2.0])
    nan_x, inf_x, nan_r = x.copy(), x.copy(), r.copy()
    nan_x[1, 2] = np.nan
    inf_x[0, 0] = np.inf
    nan_r[2] = np.nan
    return [
        (None, r),
        (x, None),
        (nan_x, r),
        (inf_x, r),
        (x, nan_r),
        (x[:, :3], r),  # wrong dim
        (x[0], r),  # 1-D x
        (x, r[:2]),  # length mismatch
        (x, r.reshape(3, 1)),  # 2-D rewards
        (x[None], r),  # 3-D x
        ([["a", "b", "c", "d"]] * 3, r),
        (x, ["lo", "mid", "hi"]),
    ]


def test_invalid_inputs_raise_and_never_mutate():
    ev = make_events(11, 4, (5, 5))
    m = fill(ev, 4)
    before = snap(m)
    for x, r in bad_inputs():
        with pytest.raises(ValueError):
            m.observe(x, r, verified=True)
        same(m, before)


@pytest.mark.parametrize("flag", [1, 0, "yes", None, "True", 1.0])
def test_verified_must_be_a_bool(flag):
    m = fill(make_events(12, 4, (4,)), 4)
    before = snap(m)
    x, r = make_events(13, 4, (4,))[0]
    with pytest.raises(TypeError):
        m.observe(x, r, verified=flag)
    same(m, before)


def test_verified_is_required_keyword():
    m = Memory(2, ENC)
    with pytest.raises(TypeError):
        m.observe(np.zeros((2, 2)), np.array([0.0, 1.0]))
    with pytest.raises(TypeError):
        m.observe(np.zeros((2, 2)), np.array([0.0, 1.0]), True)


def test_unverified_does_not_mutate_and_returns_zero():
    m = fill(make_events(14, 4, (4, 4)), 4)
    before = snap(m)
    x, r = make_events(15, 4, (6,))[0]
    assert m.observe(x, r, verified=False) == 0
    assert m.observe(x, r, verified=np.False_) == 0
    same(m, before)
    assert m.observe(x, r, verified=True) > 0 and m.count > before[2]


def test_overflow_is_rejected_without_mutation():
    m = Memory(2, ENC)
    m.observe(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([0.0, 1.0]), verified=True)
    before = snap(m)
    with pytest.raises(ValueError):
        m.observe(np.array([[0.0, 0.0], [1e200, 1e200]]), np.array([0.0, 1.0]), verified=True)
    same(m, before)


def test_inputs_are_copied_not_aliased():
    x, r = make_events(16, 4, (5,))[0]
    m = Memory(4, ENC)
    m.observe(x, r, verified=True)
    before = snap(m)
    x[:] = 0
    r[:] = 0
    same(m, before)
    assert not m.A.flags.writeable and not m.b.flags.writeable
    with pytest.raises(ValueError):
        m.A[0, 0] = 1.0


# ---- reader ---------------------------------------------------------------------------------


def test_empty_gives_zeros_and_metadata():
    m = Memory(5, ENC)
    rd = m.reader()
    assert not rd.w.any() and rd.w.shape == (5,) and rd.w.dtype == np.float64
    assert rd.count == 0 and rd.dim == 5 and rd.encoder == ENC and m.dim == 5 and m.encoder == ENC
    out = rd.score(np.ones((3, 5)))
    assert out.dtype == np.float64 and out.shape == (3,) and not out.any()
    assert rd.score(np.ones((0, 5))).shape == (0,)


def test_reader_is_immutable_and_detached():
    m = fill(make_events(17, 6, (5, 5)))
    rd = m.reader()
    w0, c0 = rd.w.copy(), rd.count
    assert not rd.w.flags.writeable
    with pytest.raises(ValueError):
        rd.w[0] = 5.0
    assert not np.shares_memory(rd.w, m.A) and not np.shares_memory(rd.w, m.b)
    x, r = make_events(18, 6, (6,))[0]
    m.observe(x, r, verified=True)
    assert m.count > c0 and not np.allclose(m.weights(), w0)
    assert np.array_equal(rd.w, w0) and rd.count == c0
    assert m.reader().w is not rd.w


def test_reader_constructor_does_not_alias_caller_array():
    w = np.arange(3.0)
    rd = Reader(w, ENC, 4)
    w[0] = 99
    assert rd.w[0] == 0.0


def test_score_rejects_bad_input():
    rd = fill(make_events(19)).reader()
    for bad in (
        None,
        np.ones(6),
        np.ones((2, 5)),
        np.full((2, 6), np.nan),
        np.full((2, 6), np.inf),
        np.ones((2, 6, 1)),
    ):
        with pytest.raises(ValueError):
            rd.score(bad)
    with pytest.raises(ValueError):
        Reader(np.array([1e300, 1e300]), ENC, 1).score(np.array([[1e300, 1e300]]))


def test_encoder_and_dim_validation():
    for enc in ("", "  ", " pad", None, 3, b"x"):
        with pytest.raises(ValueError):
            Memory(3, enc)
        with pytest.raises(ValueError):
            Reader(np.zeros(3), enc, 0)
    for dim in (0, -1, 2.5, True, "3", None):
        with pytest.raises(ValueError):
            Memory(dim, ENC)
    with pytest.raises(ValueError):
        Reader(np.array([1.0, np.nan]), ENC, 0)
    with pytest.raises(ValueError):
        Reader(np.zeros((2, 2)), ENC, 0)
    with pytest.raises(ValueError):
        Reader(np.zeros(2), ENC, -1)


# ---- persistence ----------------------------------------------------------------------------


def test_save_load_exact_and_restart_equals_uninterrupted(tmp_path):
    ev = make_events(20, 6, (5, 4, 6, 5))
    full = fill(ev)
    half = fill(ev[:2])
    p = tmp_path / "mem.npz"
    half.save(p)
    back = Memory.load(p, ENC)
    same(back, snap(half))
    assert back.dim == 6 and back.encoder == ENC and back.A.dtype == np.float64
    for x, r in ev[2:]:
        back.observe(x, r, verified=True)
    same(back, snap(full))  # bitwise: restart is exactly the as-of-train state
    assert np.array_equal(back.reader().w, full.reader().w)


def test_memory_file_holds_only_fixed_size_statistics(tmp_path):
    dim = 7
    small, big = Memory(dim, ENC), Memory(dim, ENC)
    small.observe(*make_events(21, dim, (3,))[0], verified=True)
    for ev in make_events(22, dim, (9,) * 30):
        big.observe(*ev, verified=True)
    ps, pb = tmp_path / "s.npz", tmp_path / "b.npz"
    small.save(ps)
    big.save(pb)
    assert big.count > 10 * small.count
    for p in (ps, pb):
        with np.load(p, allow_pickle=False) as f:
            assert set(f.files) == {"kind", "version", "encoder", "dim", "count", "A", "b"}
            assert sum(f[k].size for k in f.files if k not in ("kind", "encoder")) == dim * dim + dim + 3
            assert all(f[k].dtype.kind != "O" for k in f.files)
    assert abs(ps.stat().st_size - pb.stat().st_size) < 64


def test_reader_file_has_weights_and_metadata_only(tmp_path):
    m = fill(make_events(23))
    p = tmp_path / "r.npz"
    rd = m.reader()
    rd.save(p)
    with np.load(p, allow_pickle=False) as f:
        assert set(f.files) == {"kind", "version", "encoder", "dim", "count", "w"}
        assert f["w"].shape == (6,) and int(f["count"]) == m.count and int(f["dim"]) == 6
    back = Reader.load(p, ENC)
    assert np.array_equal(back.w, rd.w) and back.count == rd.count and back.dim == 6 and back.encoder == ENC
    assert not back.w.flags.writeable
    q = np.random.default_rng(24).normal(size=(4, 6))
    assert np.array_equal(back.score(q), rd.score(q))


def test_wrong_encoder_fails_closed(tmp_path):
    m = fill(make_events(25))
    pm, pr = tmp_path / "m.npz", tmp_path / "r.npz"
    m.save(pm)
    m.reader().save(pr)
    for bad in ("other-model@rev0+render:abc123", ENC + "x", "", None):
        with pytest.raises(ValueError):
            Memory.load(pm, bad)
        with pytest.raises(ValueError):
            Reader.load(pr, bad)


def test_kind_mismatch_fails_closed(tmp_path):
    m = fill(make_events(26))
    pm, pr = tmp_path / "m.npz", tmp_path / "r.npz"
    m.save(pm)
    m.reader().save(pr)
    with pytest.raises(ValueError):
        Memory.load(pr, ENC)  # a reader has no statistics to resume from
    with pytest.raises(ValueError):
        Reader.load(pm, ENC)  # never leak A, b through a reader


def _rewrite(src, dst, **changes):
    with np.load(src, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    for k, v in changes.items():
        if v is None:
            d.pop(k)
        else:
            d[k] = v
    with open(dst, "wb") as f:
        np.savez(f, **d)


def test_malformed_memory_files_fail_closed(tmp_path):
    m = fill(make_events(27))
    src = tmp_path / "ok.npz"
    m.save(src)
    a = m.A.copy()
    a_nan, a_inf, a_asym, a_neg = a.copy(), a.copy(), a.copy(), a.copy()
    a_nan[0, 0] = np.nan
    a_inf[1, 2] = a_inf[2, 1] = np.inf
    a_asym[0, 1] += 1.0
    a_neg[0, 0] = -1.0
    cases = {
        "nan_A": {"A": a_nan},
        "inf_A": {"A": a_inf},
        "nan_b": {"b": np.where(np.arange(6) == 2, np.nan, m.b)},
        "asym": {"A": a_asym},
        "negdiag": {"A": a_neg},
        "A_shape": {"A": a[:5, :5]},
        "b_shape": {"b": m.b[:5]},
        "dim": {"dim": np.array(7, dtype=np.int64)},
        "neg_count": {"count": np.array(-1, dtype=np.int64)},
        "zero_count_stats": {"count": np.array(0, dtype=np.int64)},
        "f32_A": {"A": a.astype(np.float32)},
        "float_count": {"count": np.array(3.0)},
        "vector_count": {"count": np.array([1, 2], dtype=np.int64)},
        "missing_b": {"b": None},
        "extra_rows": {"X": np.zeros((3, 6))},
        "bad_version": {"version": np.array(99, dtype=np.int64)},
        "bad_kind": {"kind": np.array("other")},
    }
    for name, change in cases.items():
        dst = tmp_path / f"{name}.npz"
        _rewrite(src, dst, **change)
        with pytest.raises(ValueError):
            Memory.load(dst, ENC)


def test_malformed_reader_files_fail_closed(tmp_path):
    src = tmp_path / "ok.npz"
    fill(make_events(28)).reader().save(src)
    cases = {
        "nan": {"w": np.array([np.nan] + [0.0] * 5)},
        "inf": {"w": np.array([np.inf] + [0.0] * 5)},
        "shape": {"w": np.zeros(5)},
        "two_d": {"w": np.zeros((6, 1))},
        "A_extra": {"A": np.zeros((6, 6))},
        "no_w": {"w": None},
        "neg_count": {"count": np.array(-3, dtype=np.int64)},
    }
    for name, change in cases.items():
        dst = tmp_path / f"{name}.npz"
        _rewrite(src, dst, **change)
        with pytest.raises(ValueError):
            Reader.load(dst, ENC)


def test_unreadable_files_fail_closed(tmp_path):
    ok = tmp_path / "ok.npz"
    fill(make_events(29)).save(ok)
    raw = ok.read_bytes()
    (tmp_path / "trunc.npz").write_bytes(raw[: len(raw) // 2])
    (tmp_path / "junk.npz").write_bytes(b"not a zip at all")
    (tmp_path / "empty.npz").write_bytes(b"")
    with open(tmp_path / "pickled.npz", "wb") as f:  # object arrays need pickle, which is never allowed
        np.savez(f, kind=np.array("memory", dtype=object), version=np.array(1), encoder=np.array(ENC, dtype=object))
    for name in ("trunc", "junk", "empty", "pickled", "absent"):
        with pytest.raises(ValueError):
            Memory.load(tmp_path / f"{name}.npz", ENC)
        with pytest.raises(ValueError):
            Reader.load(tmp_path / f"{name}.npz", ENC)
    assert zipfile.is_zipfile(ok)


def test_save_is_atomic_and_leaves_no_temp_files(tmp_path, monkeypatch):
    m = fill(make_events(30))
    p = tmp_path / "mem.npz"
    m.save(p)
    good = p.read_bytes()
    m.observe(*make_events(31, 6, (6,))[0], verified=True)

    def boom(f, **arrays):
        f.write(b"partial garbage")
        raise OSError("disk full")

    monkeypatch.setattr(mem.np, "savez", boom)
    with pytest.raises(OSError):
        m.save(p)
    assert p.read_bytes() == good  # old file intact, never half-written
    assert [q.name for q in tmp_path.iterdir()] == ["mem.npz"]
    monkeypatch.undo()
    m.save(p)
    assert Memory.load(p, ENC).count == m.count
    assert [q.name for q in tmp_path.iterdir()] == ["mem.npz"]
    with pytest.raises(FileNotFoundError):
        m.save(tmp_path / "missing" / "x.npz")


def test_save_overwrites_without_numpy_suffix_games(tmp_path):
    m = fill(make_events(32))
    p = tmp_path / "state.bin"  # no .npz suffix: the exact path is used
    m.save(p)
    assert p.exists() and not (tmp_path / "state.bin.npz").exists()
    same(Memory.load(p, ENC), snap(m))


def test_reads_do_not_depend_on_global_random_state_or_call_order():
    m = fill(make_events(33))
    np.random.seed(1)
    a = m.reader().score(np.ones((2, 6)))
    np.random.seed(2)
    m.reader()
    b = m.reader().score(np.ones((2, 6)))
    assert np.array_equal(a, b)
