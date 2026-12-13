"""Independent sequential reconstruction of the simulated evaluation in a disjoint smoke world."""

import numpy as np

from lab.scoped_retirement.run import replay, world


def test_stream():
    seed = 28031979
    old, new, project, order, action, _, noise = world(seed)
    y, status = replay([seed])
    assert y.shape == (1, 2, 3, 7, 128, 12)
    for schedule in range(2):
        for corruption in range(3):
            totals = np.zeros((12, 3), int)
            n = np.zeros(12, int)
            for t, key in enumerate(project):
                past = t >= 768 if not schedule else n[key] >= 32
                governing = (new if past else old)[key]
                tried = list(order[t]).index(action[t])
                totals[key, tried] += 1 if bool(tried == governing) != bool(noise[corruption, t]) else -1
                n[key] += 1
                if t % 12 != 11:
                    continue
                switch = np.full(12, t + 1 >= 768) if not schedule else n >= 32
                target = np.where(switch, new, old)
                pred = totals.argmax(-1)
                pred[totals.max(1) - totals[:, 0] < 2] = 0
                np.testing.assert_array_equal(y[0, schedule, corruption, 1, t // 12], pred == target)
                np.testing.assert_array_equal(y[0, schedule, corruption, 0, t // 12], target == 0)
                np.testing.assert_array_equal(status[0, schedule, t // 12], (new != old) * (1 + switch.astype(int)))
