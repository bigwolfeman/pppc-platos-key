import runpy
from pathlib import Path

import numpy as np


def test_history_only_direction():
    api = runpy.run_path(str(Path(__file__).parents[2] / "lab/spikes/coverage-transfer/direction.py"))
    api["selfcheck"]()
    events = [np.eye(2), np.array([[5.0, 0.0], [0.0, 2.0]])]
    assert api["choose"](events).tolist() == [0, 1]
