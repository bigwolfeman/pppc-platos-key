"""Test the decision denominator, oracle and paired unit with disjoint smoke seeds only."""

from collections import Counter

import numpy as np

from lab.reflective_replay.run import outcome, summary, world


def test_forecast_choice_not_endpoint_threshold_on_predicted_values():
    actual = np.zeros((2, 3, 3))
    actual[:, :, 2] = [0.0, 0.5, 1.0]
    pred = actual.copy()
    pred[0, :, 2] = [1.0, 0.0, 0.5]
    pred[1, :, 2] = [0.4, 0.4, 0.7]
    # First learner imagines a perfect hit but misses; second has a tie, chooses the first and succeeds.
    assert outcome(pred, actual, np.zeros((2, 3))).tolist() == [False, True]


def test_paired_computation_and_denominators():
    rows = [r for i in range(3) for r in world(i, smoke=True)[0]]
    assert Counter(r["world"] for r in rows) == {0: 2, 1: 2, 2: 2}
    s = summary(rows)
    assert s["decisions"] == 768 and s["command_forecasts_per_arm"] == 6912
    assert s["own_minus_partner_z"]["n"] == 3
    for arm in s["arms"].values():
        assert arm["success"] - s["arms"]["base"]["success"] == arm["fixed"] - arm["broken"]
        assert arm["success"] <= s["oracle_success"]
    assert np.isclose(s["own_minus_partner_z"]["mean"], s["arms"]["own"]["z"] - s["arms"]["partner"]["z"])


def test_disagreement_with_opposite_signs_is_not_stable_error():
    from lab.reflective_replay.dynamics import NOMINAL, make_world
    from lab.reflective_replay.night import rehearse

    r = np.random.default_rng(499)
    _, _, _, wake, proposals = make_world(r)
    # Opposite incoming-motion residuals on repeated inputs, same module scale.
    wake[32:] = wake[:32]
    wake[:, 5] = np.column_stack([np.ones(64), wake[:, 0], wake[:, 1], wake[:, 0] * wake[:, 1]]) @ NOMINAL[0]
    wake[:32, 5] += 0.3
    wake[32:, 5] -= 0.3
    wake[:, 7] = wake[:, 4]
    priors = np.stack([NOMINAL, NOMINAL])
    _, info = rehearse(priors, wake, proposals, r)
    assert np.all(np.array(info["local_bias"])[:, 0] < 0)
