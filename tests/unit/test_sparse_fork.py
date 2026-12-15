import numpy as np
import pytest

from lab.one_dream import data, stats


def test_disjoint_splits():
    split = data.read(data.HERE / "split.json")
    seen = [k for b in split.values() for _, k in b]
    assert len(seen) == len(set(seen)) == 324
    old = {k for b in data.read(data.HERE.parent / "farm_voice/split.json").values() for _, k in b}
    assert not old & set(seen)


def test_masking_and_offset():
    found = set()
    for j in range(100):
        f = {"id": str(j), "task": "invented" + str(j), "options": [{"prior": x} for x in (0.0, 4.0, 3.0, 3.0)]}
        a = data.assign(f)
        assert a["runner"] == 2 and a["anchor"] == 1 and a["random"] != 1
        choices = sorted({a["anchor"], a["random"], a["runner"]})
        pay = {k: k * 10 for k in choices}
        small, r = data.pack(f, a, 10, pay)
        assert len(small["options"]) == len(choices)
        for k in ("random", "runner"):
            assert r[k] == [10 + choices.index(1), 10 + choices.index(a[k]), 10, pay[a[k]]]
        assert r["single"][2 + a["coin"]] == r["random"][2 + a["coin"]] and r["single"][3 - a["coin"]] is None
        with pytest.raises(ValueError):
            data.pack(f, a, 10, {**pay, 7: 0})
        found.add((a["coin"], a["random"]))
    assert len(found) == 6


def test_statistics_and_draws():
    rows = []
    for i in range(192):
        scores = {a: [1.0, 0.0] for a in stats.ARMS}
        scores["random"] = [0.0, 1.0] if i % 3 else [0.0, 0.0]
        y = [{"score": k / 2, "profit": k, "success": bool(k), "status": "completed"} for k in [0, 1]]
        rows.append(
            {
                "id": f"{i:04d}",
                "difficulty": 3 if i < 64 else 5,
                "crops": ["abc", "def"],
                "outcomes": y,
                "scores": scores,
            }
        )
    a = stats.compare(rows)["primary"]
    z = np.array([0.5 if i % 3 else 0.0 for i in range(64, 192)])
    assert a["mean_diff"] == z.mean()
    q = np.random.default_rng(0).choice(z, (10000, 128)).mean(1)
    np.testing.assert_allclose(np.percentile(q, [2.5, 97.5]), a["ci95"])
    with pytest.raises(ValueError):
        stats.compare(rows[:-1])
    rows[0]["scores"]["runner"][0] = np.nan
    with pytest.raises(ValueError):
        stats.compare(rows)
