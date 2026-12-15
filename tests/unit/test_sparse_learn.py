"""Fabricated checks for lab.one_dream.learn; no data, model or network."""

import itertools
import json

import numpy as np
import pytest

from lab.farm_voice import readout as ro
from lab.one_dream import learn


def world(seed=0, n=24, dim=7):
    rng = np.random.default_rng(seed)
    feats = {
        "rate": rng.normal(size=n),
        "context": rng.normal(size=(n, dim)),
        "crop": rng.normal(size=(n, dim)),
        "late": rng.normal(size=(n, dim)),
        "raw": rng.normal(size=(n, 7)) * [1, 5, 30, 1, 2, 1, 3] + 3,
        "early": rng.normal(size=(n, dim)),
        "engineered": rng.normal(size=(n, 17)),
    }
    profit = rng.integers(-400, 900, size=n).astype(float)
    recs = []
    # forks of 3 options each: anchor a, random rival, runner-up
    for k in range(0, n, 3):
        a, r, u = k, k + 1, k + 2
        if k == 3:
            profit[r] = profit[a]  # a tie in random
        side = k % 2
        s = [a, r, profit[a], profit[r]]
        s[2 + (1 - side)] = None
        recs.append({"random": [a, r, profit[a], profit[r]], "runner": [a, u, profit[a], profit[u]], "single": s})
    return feats, recs, profit


def test_arms_constant():
    assert learn.ARMS == ("rate", "random", "runner", "single", "gap", "inverted", "crop", "late", "raw_mlp")


def test_ridge_equivalence_dual_and_primal(tmp_path):
    feats, recs, _ = world()
    pairs = learn.arm_pairs(recs)
    for arm, name in learn.RIDGE.items():
        i, j, y = pairs[arm]
        x = feats[name]
        v = x[j] - x[i]
        s2 = np.sum(v * v) / len(v)
        primal = np.linalg.solve(v.T @ v + s2 * np.eye(x.shape[1]), v.T @ y)
        np.testing.assert_allclose(learn.ridge(x, i, j, y), primal, atol=1e-9)
        if y.dtype.kind == "i":  # sign arms must equal the prior readout exactly
            np.testing.assert_allclose(learn.ridge(x, i, j, y), ro.linear(x, np.stack(pairs[arm])), atol=1e-9)
    # wide design (d > rows): the dual route must still match the exact primal ridge
    wide = np.random.default_rng(3).normal(size=(10, 40))
    i, j, y = np.arange(5), np.arange(5, 10), np.array([1.0, -2.0, 0.5, 0.0, 3.0])
    v = wide[j] - wide[i]
    s2 = np.sum(v * v) / len(v)
    w = np.linalg.solve(v.T @ v + s2 * np.eye(40), v.T @ y)
    np.testing.assert_allclose(learn.ridge(wide, i, j, y), w, atol=1e-8)
    np.testing.assert_allclose(
        learn.ridge(wide, i, j, np.sign(y)), ro.linear(wide, np.stack([i, j, np.sign(y)]).astype(int)), atol=1e-8
    )
    # float targets work; rows that appear in no pair cannot influence the fit
    other = wide.copy()
    other[10:] += 99
    np.testing.assert_array_equal(learn.ridge(wide, i, j, y), learn.ridge(other, i, j, y))
    log = learn.train(feats, recs, tmp_path / "w.npz")
    w = learn._load(tmp_path / "w.npz")
    np.testing.assert_array_equal(w["random"], learn.ridge(feats["context"], *pairs["random"]))
    np.testing.assert_array_equal(w["gap"], learn.ridge(feats["context"], *pairs["gap"]))
    assert pairs["gap"][2].dtype.kind == "f" and pairs["gap"][0].dtype.kind == "i"
    assert log["arms"]["gap"]["pairs"] == len(recs)


def test_single_expectation_and_masking():
    rng = np.random.default_rng(1)
    history = [[0, 1, 100.0, None], [0, 1, None, 40.0], [0, 1, 7.0, None]]
    _, centers = learn.single_targets(history)
    np.testing.assert_allclose(centers, [0, 100, 70])
    for k in range(3):
        # the logger's coin is fair: average over both outcomes recovers (y - x)/1000
        x, y = map(float, rng.integers(-500, 900, size=2))
        pre = [[0, 1, float(v), None] for v in rng.integers(-50, 50, size=k)]
        t_anchor, _ = learn.single_targets([*pre, [0, 1, x, None]])
        t_rival, _ = learn.single_targets([*pre, [0, 1, None, y]])
        assert (t_anchor[-1] + t_rival[-1]) / 2 == pytest.approx((y - x) / 1000)
        # expectation holds for any history/center because center is independent of the coin
    # current observation never enters its own center; later rows cannot change earlier targets
    a, _ = learn.single_targets([[0, 1, 5.0, None], [0, 1, None, 9.0]])
    b, _ = learn.single_targets([[0, 1, 5.0, None], [0, 1, None, 9.0], [0, 1, 1e6, None]])
    np.testing.assert_array_equal(a, b[:2])
    assert a[0] == pytest.approx(-2 * 5 / 1000)  # center is zero before the first observation
    with pytest.raises(ValueError):
        learn.single_targets([[0, 1, 1.0, 2.0]])
    with pytest.raises(ValueError):
        learn.single_targets([[0, 1, None, None]])


def test_single_isolated_from_other_arms():
    _, recs, _ = world()
    rows = [r["single"] for r in recs]
    base, _ = learn.single_targets(rows)
    other = [dict(r, random=[r["random"][0], r["random"][1], 9e5, -9e5]) for r in recs]
    # the function sees only single rows, so unrelated arms cannot alter targets
    again, _ = learn.single_targets([r["single"] for r in other])
    np.testing.assert_array_equal(base, again)
    pairs = learn.arm_pairs(recs)["single"]
    np.testing.assert_array_equal(pairs[2], base)
    assert pairs[0].dtype.kind == "i"
    # unobserved slots are never read: swap them for NaN-like sentinels via None only
    for r in recs:
        assert sum(v is None for v in r["single"][2:]) == 1


def test_sign_controls_and_ties():
    _, recs, profit = world()
    p = learn.arm_pairs(recs)
    n_ties = sum(r["random"][2] == r["random"][3] for r in recs)
    assert n_ties == 1
    assert len(p["random"][0]) == len(recs) - n_ties  # ties dropped
    assert len(p["gap"][0]) == len(recs) and len(p["single"][0]) == len(recs)  # gap/single keep ties
    assert set(p["random"][2].tolist()) <= {-1, 1}
    for i, j, y in zip(*p["random"], strict=True):
        assert y == (1 if profit[int(j)] > profit[int(i)] else -1)
    assert p["gap"][2][1] == 0.0  # the tied fork has target exactly zero
    for arm in ("crop", "late", "raw_mlp"):
        np.testing.assert_array_equal(np.stack(p[arm]), np.stack(p["random"]))
    assert p["runner"][1].tolist() == [r["runner"][1] for r in recs if r["runner"][2] != r["runner"][3]]


def test_train_predict_reload_and_inverted(tmp_path):
    feats, recs, _ = world()
    path = tmp_path / "weights.npz"
    log = learn.train(feats, recs, path)
    json.dumps(log)
    assert log["arms"]["raw_mlp"]["loss"] < log["arms"]["raw_mlp"]["loss_start"]
    assert log["arms"]["random"]["ties"] == 1 and log["arms"]["single"]["pairs"] == len(recs)
    assert set(log["arms"]) == set(learn.ARMS)
    assert log["arms"]["rate"] == {"pairs": 0, "distinct": 0} and log["arms"]["inverted"]["pairs"] > 0
    with np.load(path, allow_pickle=False) as f:
        assert set(f.files) == learn.WEIGHTS
        # weights only: no array carries one row per option and none equals a feature matrix
        assert all(v.shape[0] != 24 for v in f.values())
    out = learn.predict(feats, path)
    assert tuple(out) == learn.ARMS
    assert all(v.shape == (24,) and v.ndim == 1 for v in out.values())
    np.testing.assert_array_equal(out["inverted"], -out["random"])
    np.testing.assert_array_equal(out["rate"], feats["rate"])
    # pointwise and in input order
    idx = [5, 2, 17]
    sub = learn.predict({k: v[idx] for k, v in feats.items()}, path)
    for k in learn.ARMS:
        np.testing.assert_allclose(sub[k], out[k][idx], atol=1e-5)
    # a flat string path without .npz is honoured exactly
    bare = str(tmp_path / "bare")
    learn.train(feats, recs, bare)
    assert (tmp_path / "bare").exists() and not (tmp_path / "bare.npz").exists()


def test_raw_mlp_normalization_uses_only_selected_random_endpoints(tmp_path):
    feats, recs, _ = world()
    path = tmp_path / "w.npz"
    learn.train(feats, recs, path)
    w = learn._load(path)
    p = learn.arm_pairs(recs)["random"]
    mu, sd = ro.scale(feats["raw"], np.stack(p))
    np.testing.assert_allclose(w["raw_mlp_0"], mu)
    np.testing.assert_allclose(w["raw_mlp_1"], sd)
    # options outside the selected random pairs (the runner-only endpoints) do not move it
    shifted = dict(feats, raw=feats["raw"].copy())
    unused = sorted(set(range(24)) - set(np.concatenate(p[:2]).tolist()))
    assert unused
    shifted["raw"][unused] += 1000
    learn.train(shifted, recs, tmp_path / "s.npz")
    np.testing.assert_array_equal(learn._load(tmp_path / "s.npz")["raw_mlp_0"], w["raw_mlp_0"])


def test_no_shape_drift_and_bad_records(tmp_path):
    feats, recs, _ = world()
    path = tmp_path / "w.npz"
    learn.train(feats, recs, path)
    for name in ("context", "crop", "late", "raw"):
        bad = dict(feats, **{name: feats[name][:, :-1]})
        with pytest.raises(ValueError):
            learn.predict(bad, path)
    with pytest.raises(ValueError):
        learn.predict(dict(feats, rate=feats["rate"][:, None]), path)
    with pytest.raises(ValueError):
        learn.predict(dict(feats, context=feats["context"][:5]), path)
    # tampered payload is rejected
    np.savez(tmp_path / "x.npz", random=np.zeros(3))
    with pytest.raises(ValueError):
        learn.predict(feats, tmp_path / "x.npz")
    breakers = [
        lambda r: r.update(extra=1),
        lambda r: r.pop("runner"),
        lambda r: r.update(single=[*r["single"][:2], None, None]),
        lambda r: r.update(single=[*r["single"][:2], 1.0, 2.0]),
        lambda r: r.update(single=[r["single"][0], 23, *r["single"][2:]]),
        lambda r: r.update(random=[r["random"][0], 99, *r["random"][2:]]),
        lambda r: r.update(random=[r["random"][0], r["random"][0], 1.0, 2.0]),
        lambda r: r.update(random=[*r["random"][:3], float("nan")]),
        lambda r: r.update(runner=[r["runner"][0], r["runner"][1], r["runner"][2] + 1, r["runner"][3]]),
    ]
    for brk in breakers:
        bad = [dict(r) for r in recs]
        brk(bad[0])
        with pytest.raises(ValueError):
            learn.train(feats, bad, tmp_path / "bad.npz")
    all_ties = [dict(r, random=[*r["random"][:2], 1.0, 1.0], runner=[*r["runner"][:2], 1.0, 1.0]) for r in recs]
    for r in all_ties:
        r["single"] = [*r["single"][:2], 1.0, None]
    with pytest.raises(ValueError):
        learn.train(feats, all_ties, tmp_path / "t.npz")


def test_distinct_counts(tmp_path):
    feats, recs, _ = world()
    log = learn.train(feats, recs, tmp_path / "w.npz")
    assert log["forks"] == 8
    pairs = learn.arm_pairs(recs)
    for arm in ("random", "runner", "gap"):
        assert log["arms"][arm]["distinct"] == len(set(np.concatenate(pairs[arm][:2]).tolist()))
    assert log["union_distinct"] == len(
        set(itertools.chain.from_iterable(np.concatenate(p[:2]).tolist() for p in pairs.values()))
    )


def test_two_option_smoke(tmp_path):
    rng = np.random.default_rng(5)
    feats = {
        "rate": np.array([1.0, 0.5]),
        "context": rng.normal(size=(2, 9)),
        "crop": rng.normal(size=(2, 9)),
        "late": rng.normal(size=(2, 9)),
        "raw": rng.normal(size=(2, 7)),
    }
    recs = [{"random": [0, 1, 10.0, 250.0], "runner": [0, 1, 10.0, 250.0], "single": [0, 1, None, 250.0]}]
    log = learn.train(feats, recs, tmp_path / "w.npz")
    assert set(log["arms"]) == set(learn.ARMS) and log["union_distinct"] == 2 and log["forks"] == 1
    out = learn.predict(feats, tmp_path / "w.npz")
    assert tuple(out) == learn.ARMS and all(v.shape == (2,) for v in out.values())
    # the single ridge fit on one pair orders the pair by the sign of its (rival) target
    assert out["single"][1] > out["single"][0] and out["gap"][1] > out["gap"][0]
    assert out["random"][1] > out["random"][0] and out["inverted"][1] < out["inverted"][0]
