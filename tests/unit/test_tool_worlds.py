"""Fabricated fixtures only: no archive, no real file."""

import bz2
import zlib

import numpy as np
import pytest

from lab.tool_worlds import actions, corpus, features, policies, stats


def text(n, seed=1):
    rng = np.random.default_rng(seed)
    words = [bytes(rng.choice(list(b"abcdefgh"), size=int(rng.integers(2, 7))).astype(np.uint8)) for _ in range(200)]
    out = bytearray()
    while len(out) < n:
        out += words[int(rng.integers(0, 200))] + b" "
    return bytes(out[:n])


def noise(n, seed=2):
    return np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8).tobytes()


@pytest.mark.parametrize("data", [text(64), text(3000), noise(2000), b"a" * 70000])
def test_roundtrip_and_accounting(data):
    m = actions.measure(data)
    assert len(m["b"]) == len(m["m"]) == len(actions.ACTIONS)
    assert m["b"][0] == len(data) + 1 and m["m"][0] == 0.0
    assert m["m"][3] == pytest.approx((100_000 + 400_000) / 1024)
    assert m["m"][2] < m["m"][4]  # a 512 byte window needs less than a dictionary-sized xz decoder
    assert actions.measure(data) == m  # byte-for-byte reproducible accounting


def test_dictionary_size_is_visible_in_memory():
    d = text(40000)
    mem = {a: actions.decode_cost(actions.encode(d, a))[2] for a in (4, 5)}
    assert mem[4] - mem[5] > 30  # 64 KiB dictionary versus 4 KiB
    default = lzma_default(d)
    assert actions.decode_cost(b"\x05" + default)[2] > 8000  # preset 6 default dictionary is 8 MiB


def lzma_default(d):
    import lzma

    return lzma.compress(d, format=lzma.FORMAT_XZ)


def test_bad_inputs_fail_loud():
    with pytest.raises(ValueError):
        actions.encode(b"x", 6)
    with pytest.raises(ValueError):
        actions.encode(b"x", True)
    blob = actions.encode(text(2000), 1)
    with pytest.raises(ValueError):
        actions.decode_cost(blob[: len(blob) // 2])
    with pytest.raises(ValueError):
        actions.decode_cost(b"")
    with pytest.raises(ValueError):
        actions.decode_cost(b"\x03" + zlib.compress(b"x"))
    assert bz2.decompress(actions.encode(text(500), 3)[1:]) == text(500)


def test_features_shapes_and_ranges():
    row = features.size_row(5000)
    assert row.shape == (features.N_SIZE,) and row[3:].sum() == 1.0
    assert features.size_row(64)[3] == 1.0 and features.size_row(65536)[-1] == 1.0
    c = features.content_row(b"\x00" * 100)
    assert c.shape == (features.N_CONTENT,) and np.all((0 <= c) & (c <= 1)) and c[7] == 1.0
    assert features.features(noise(4000)).shape == (features.N_SIZE + features.N_CONTENT,)
    assert features.content_row(noise(4000))[0] > features.content_row(text(4000))[0]
    with pytest.raises(ValueError):
        features.size_row(0)
    with pytest.raises(ValueError):
        features.content_row(b"")


def test_features_do_not_depend_on_bytes_after_the_sample():
    a = text(4096) + b"x" * 100
    b = text(4096) + b"y" * 100
    np.testing.assert_array_equal(features.content_row(a), features.content_row(b))


def test_classify_rules():
    assert corpus.classify("Python-3.12.8/Modules/_io/fileio.c") == ("cpython_c", "Modules/_io")
    assert corpus.classify("Python-3.12.8/Lib/os.py") is None
    assert corpus.classify("Python-3.12.8/Doc/library/os.rst") is None
    assert corpus.classify("Django-5.1.4/django/conf/locale/af/LC_MESSAGES/django.po") == ("django_po", "lang/af")
    assert corpus.classify("Django-5.1.4/django/conf/locale/af/LC_MESSAGES/django.mo") == ("django_mo", "lang/af")
    assert corpus.classify("Django-5.1.4/django/contrib/admin/static/a.js")[0] == "django_web"
    assert corpus.classify("Django-5.1.4/django/db/models.py") is None
    assert corpus.classify("go/src/runtime/asm_amd64.s") == ("go_asm", "src/runtime")
    assert corpus.classify("go/src/net/a.go") is None
    assert corpus.classify("go/test/fixedbugs/issue12345.go") == ("go_testprog", "fixedbugs/12")
    assert corpus.classify("go/test/ken/a.go") == ("go_testprog", "test/ken")
    assert corpus.classify("go/src/archive/zip/testdata/a.zip")[0] == "go_binary"


def test_prepare_uses_digests_once_and_skips_old(tmp_path):
    a, b = text(300, 1), text(400, 2)
    fx = [
        ("Python-3.12.8/Tools/a.py", a),
        ("Python-3.12.8/Tools/b.py", a),  # content duplicate
        ("Python-3.12.8/Tools/c.py", b),
        ("Python-3.12.8/Tools/tiny.py", b"x" * 10),
        ("Python-3.12.8/PCbuild/p.props", text(500, 3)),
        ("go/src/x/y.txt", text(600, 4)),
        ("go/src/x/z.txt", text(700, 5)),
    ]
    caps = {"smoke_tools": 2, "smoke_pcbuild": 1, "smoke_gotext": 1}
    rows, bank, report = corpus.prepare(tmp_path, "smoke", caps, None, fixture=fx)
    assert {r["role"] for r in rows} == {"calibrate", "test"}
    assert report["smoke_tools"]["duplicate_skipped"] == 1 and report["smoke_tools"]["eligible"] == 3
    assert len({r["id"] for r in rows}) == len(rows) == 4
    assert all(corpus.sha(bank[r["id"]]) == r["id"] for r in rows)
    old = tmp_path / "2026-12-16-lossless-tool-routing"
    old.mkdir()
    import gzip
    import json

    with gzip.open(old / "manifest.json.gz", "wt") as f:
        json.dump([{"id": corpus.sha(b)}], f)
    with pytest.raises(ValueError):  # excluded digest leaves too few files for the cap
        corpus.prepare(tmp_path, "smoke", {**caps, "smoke_tools": 2}, tmp_path, fixture=fx)
    rows2, _, report2 = corpus.prepare(tmp_path, "smoke", {**caps, "smoke_tools": 1}, tmp_path, fixture=fx)
    assert report2["smoke_tools"]["old_skipped"] == 1 and corpus.sha(b) not in {r["id"] for r in rows2}


def test_prepare_fails_loud_when_family_is_short(tmp_path):
    with pytest.raises(ValueError):
        corpus.prepare(tmp_path, "smoke", {"smoke_tools": 1, "smoke_pcbuild": 1, "smoke_gotext": 1}, None, fixture=[])


def constructed(n=120, seed=0):
    """Two kinds of file: 'dense' compresses well in bz2 but needs a big decoder; 'plain' is the opposite."""
    rng = np.random.default_rng(seed)
    kind = rng.integers(0, 2, n)
    size = rng.integers(2000, 60000, n).astype(float)
    B = np.zeros((n, 6))
    M = np.zeros((n, 6))
    B[:, 0] = size + 1
    B[:, 1] = size * np.where(kind == 1, 0.40, 0.50)
    B[:, 2] = B[:, 1] * 1.10
    B[:, 3] = size * np.where(kind == 1, 0.20, 0.52)
    B[:, 4] = size * np.where(kind == 1, 0.30, 0.50)
    B[:, 5] = B[:, 4] * 1.05
    M[:, 1], M[:, 2], M[:, 3], M[:, 4], M[:, 5] = 30, 9, 488, 40 + size / 1024, 40
    X = np.zeros((n, features.N_SIZE + features.N_CONTENT))
    for i in range(n):
        X[i, :features.N_SIZE] = features.size_row(int(size[i]))
        X[i, features.N_SIZE] = kind[i] * 0.9 + rng.normal(0, 0.02)
    groups = [f"g{i % 12}" for i in range(n)]
    return policies.Data(size, B, M, X, groups)


def test_store_is_exactly_one_and_oracle_changes_with_price():
    D = constructed()
    np.testing.assert_allclose(policies.cost(D, 77.0)[:, 0], 1.0)
    low = policies.first_min(policies.cost(D, 0.0))
    high = policies.first_min(policies.cost(D, 100.0))
    assert (low == 3).any() and not (high == 3).any()  # opposite winners on the same files


def test_price_only_and_tables_are_conditioned_as_documented():
    D = constructed()
    X = D.X
    po = policies.PriceOnly(D)
    assert len(set(po.pick(X, D.n, 0.0))) == 1 and po.pick(X, D.n, 0.0)[0] == 3
    assert po.pick(X, D.n, 100.0)[0] != 3
    ft = policies.FreqTable(D)
    np.testing.assert_array_equal(ft.pick(X, D.n, 0.0), ft.pick(X, D.n, 1e6))  # ignores price
    st = policies.SizeTable(D)
    assert not np.array_equal(st.pick(X, D.n, 0.0), st.pick(X, D.n, 100.0))


def test_decomposed_needs_the_content_column():
    D = constructed(200)
    built = policies.build(D, 0)
    c = policies.cost(D, 0.0)
    regret = {k: (c[np.arange(len(D)), v.pick(D.X, D.n, 0.0)] - c.min(1)).mean() for k, v in built.items()}
    assert regret["decomposed"] < 0.02
    assert regret["decomposed_size"] > regret["decomposed"] + 0.005  # size alone cannot see the kind
    assert regret["decomposed_perm"] > regret["decomposed"]
    assert regret["price_only"] > regret["decomposed"]
    assert set(built) >= {"fixed_store", "price_only", "freq_table", "size_table", "decomposed", "gap_world"}


def test_gap_world_returns_valid_actions_and_is_deterministic():
    D = constructed()
    a = policies.GapWorld(D).pick(D.X, D.n, 1.0)
    b = policies.GapWorld(D).pick(D.X, D.n, 1.0)
    np.testing.assert_array_equal(a, b)
    assert a.min() >= 0 and a.max() < 6


def test_unseen_size_bin_falls_back_to_nearest():
    D = constructed()
    st = policies.SizeTable(D)
    assert st.pick(D.X[:1], np.array([65536.0]), 1.0).shape == (1,)
    assert st.pick(D.X[:1], np.array([64.0]), 1.0).shape == (1,)


def test_train_and_test_prices_are_disjoint_and_unsorted_safe():
    assert not set(policies.TRAIN_PRICES) & set(policies.TEST_PRICES)
    assert policies.REGRESSION_PRICE in policies.TRAIN_PRICES and policies.REGRESSION_PRICE not in policies.TEST_PRICES


def test_group_interval_resamples_whole_groups():
    diff = [1.0] * 6 + [-1.0] * 2
    groups = ["a", "a", "b", "b", "c", "c", "d", "d"]
    r = stats.group_interval(diff, groups, draws=2000)
    assert r["groups"] == 4 and r["files"] == 8 and r["mean"] == pytest.approx(0.5)
    assert r["ci"][0] <= 0.5 <= r["ci"][1]
    # one group only: every draw is identical so the interval collapses to its mean
    one = stats.group_interval([1.0, 2.0], ["z", "z"], draws=100)
    assert one["ci"] == [1.5, 1.5]
    assert stats.verdict([0.1, 0.2]) == "positive" and stats.verdict([-0.2, -0.1]) == "negative"
    assert stats.verdict([-0.1, 0.1]) == "includes zero"
    with pytest.raises(ValueError):
        stats.group_interval([1.0], ["a", "b"])


def test_followup_classes_and_price_tables():
    assert corpus.classify("Django-5.1.4/tests/admin_views/test_a.py") == ("django_testpy", "tests/admin_views")
    assert corpus.classify("Python-3.12.8/Lib/test/decimaltestdata/abs.decTest") == ("cpython_dectest", "decTest/ab")
    assert corpus.classify("go/src/cmd/cover/testdata/a.golden") == ("go_golden", "src/cmd/cover/testdata")
    assert corpus.classify("Django-5.1.4/tests/a.py")[0] == "django_testpy"
    for mode, fams in corpus.FAMILIES.items():
        assert policies.PRICES[mode]
        assert not set(policies.PRICES[mode]) & set(policies.TRAIN_PRICES)
    roles = corpus.FAMILIES["followup"]
    trial = corpus.FAMILIES["trial"]
    assert {f for f, r in roles.items() if r == "calibrate"} == {f for f, r in trial.items() if r == "calibrate"}
    assert not {f for f, r in roles.items() if r == "test"} & set(trial)


def test_test_group_may_not_hold_calibration_files(tmp_path):
    fx = [
        ("go/src/x/testdata/a.png", noise(300, 1)),
        ("go/src/x/testdata/a.golden", text(300, 2)),
        ("go/src/y/b.golden", text(400, 3)),
    ]
    caps = dict.fromkeys(corpus.FAMILIES["followup"], 0) | {"go_binary": 1, "go_golden": 1}
    rows, _, rep = corpus.prepare(tmp_path, "followup", caps, None, fixture=fx)
    assert rep["go_golden"]["shared_group_skipped"] == 1
    assert [r["group"] for r in rows if r["role"] == "test"] == ["src/y"]
    assert {r["role"] for r in rows} == {"calibrate", "test"}


def test_clipped_gap_targets_are_bounded():
    D = constructed(60)
    raw, bounded = policies.GapWorld(D), policies.GapWorld(D, clip=1.0)
    ratio = np.abs(bounded.model.W).max() / np.abs(raw.model.W).max()
    assert ratio < 1.0
    assert "gap_world_scaled" in policies.build(D, 0, extra=True) and "gap_world_scaled" not in policies.build(D, 0)
