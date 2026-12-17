"""Independent calendar and stream checks; synthetic data only."""

import numpy as np

from lab.bank_dates import score
from lab.deadline.build import calendar
from lab.online_date.world import block_draws, calendar_strict, mapping, receipts


def small_items():
    return [{"start": "2027-02-01", "intent": i, "source_index": 0} for i in range(8) for _ in range(4)] + [
        {"start": "2028-02-07", "intent": i, "source_index": 0} for i in range(8)
    ]


def test_receipts_equal_published_scorer():
    items = small_items()
    mine = receipts([t["start"] for t in items], [t["intent"] for t in items], mapping(8, 2))
    assert np.array_equal(mine, score.receipts(items, True))


def test_calendar_matches_original():
    for s in ("2027-02-01", "2028-02-07", "2027-02-05", "2027-12-31"):
        assert calendar(s) == calendar_strict(s)


def test_each_job_one_true_action_and_balanced_rotations():
    y = receipts(["2027-02-01"] * 9, np.arange(9) % 8, mapping(8, 2))
    assert np.all(y.sum(2) == 1) and np.all(y.reshape(2, 4, 9, 4).sum(1) == 1)


def test_block_draws_are_deterministic_and_independent_per_block():
    a, b = block_draws(0, 100), block_draws(1, 100)
    again = block_draws(0, 100)
    assert all(np.array_equal(x, y) for x, y in zip(a, again, strict=True))
    assert not np.array_equal(a[0], b[0]) and sorted(a[0]) == list(range(100))
    assert not np.array_equal(a[1], b[1])


def test_permutation_does_not_front_load_one_of_each_intent():
    # A round-robin stream shows 77 distinct intents in its first 77 jobs; independent permutations do not.
    intents = np.repeat(np.arange(77), 16)
    first = [len(set(intents[block_draws(b, 1232)[0][:77]])) for b in range(32)]
    assert max(first) < 77 and 40 < np.mean(first) < 60
