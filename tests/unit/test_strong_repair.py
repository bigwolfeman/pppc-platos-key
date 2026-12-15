import numpy as np

from lab.decision_replay.scorer import digest
from lab.farm_search.policy import forward
from lab.strong_repair import cohort, learn
from lab.voice_transfer.prepare import read


def test_split_is_reserved_unique_and_disjoint():
    split = read(cohort.HERE / "split.json")
    assert split == cohort.allocate()
    seen = [t[2] for m in split.values() for b in m.values() for t in b]
    assert len(seen) == len(set(seen))
    assert all(cohort.LO <= t[0] < cohort.HI for m in split.values() for b in m.values() for t in b)
    old = {k for g in read(cohort.base.HERE / "split.json").values() for _, _, k in g}
    old |= {
        k for m in read(cohort.base.ROOT / "lab/farm_challenge/split.json").values() for s in m.values() for _, k in s
    }
    assert not old & set(seen)


def test_ties_give_no_direction_and_fit_is_deterministic():
    rng = np.random.default_rng(1)
    pairs = []
    for i in range(12):
        x = rng.normal(size=(2, 17))
        win = i % 2
        raw = (0, 5) if win else (5, 0)
        pairs.append({"x": x, "s": 0.0, "raw": raw, "kept": (3, 3) if i < 6 else (max(3, raw[0]), max(3, raw[1]))})
    w, losses, counts = learn.fit(pairs, "repair", steps=20)
    assert counts["ties"] == 6 and losses[-1] < losses[0]
    w2, _, _ = learn.fit(pairs, "repair", steps=20)
    assert all(np.array_equal(w[k], w2[k]) for k in w)
    assert np.isfinite(forward(w, pairs[0]["x"])).all()
    assert digest(counts)
