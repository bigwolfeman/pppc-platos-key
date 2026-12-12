import numpy as np
import pytest

from lab.reflective_replay.dynamics import NOMINAL, fit, make_world, predict
from lab.reflective_replay.opposed import aggregate, prepare, reflect, simulate


def test_goals_stay_fixed_and_outcomes_recomputed():
    rng = np.random.default_rng(734)
    _, priors, _, wake, pool = make_world(rng)
    models, idx = prepare(priors[0], wake, pool, rng.permutation(len(pool)), NOMINAL)
    a = pool[idx[:4]]
    b = reflect(a)
    np.testing.assert_array_equal(a, reflect(b))
    np.testing.assert_array_equal(a[:, 4], b[:, 4])
    np.testing.assert_array_equal(-a[:, :4], b[:, :4])
    states = np.vstack([a, b])
    targets = predict(models["teacher"], states)
    assert not np.allclose(targets[4:], -targets[:4])
    np.testing.assert_allclose(fit(priors[0], np.column_stack([states, targets]), 2.0), models["opposed"])


def test_pairing_by_world():
    rows = [r for i in range(3) for r in simulate(i, True)]
    for name in ("shared", "personal"):
        s = aggregate(rows[::-1], name)
        assert s["worlds"] == 3 and s["decisions"] == 768
        assert s["opposed_minus"]["top"]["n"] == 3
        assert s["opposed_minus"]["top"]["mean"] == pytest.approx(s["arms"]["opposed"]["z"] - s["arms"]["top"]["z"])
        for cell in s["arms"].values():
            assert cell["success"] == s["arms"]["base"]["success"] + cell["fixed"] - cell["broken"]
    with pytest.raises(ValueError, match="incomplete"):
        aggregate(rows[1:], "shared")
