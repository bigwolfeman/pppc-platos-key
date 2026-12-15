import runpy
from pathlib import Path

api = runpy.run_path(str(Path(__file__).parents[2] / "lab/spikes/visible-farm-arithmetic/check.py"))


def test_visible_batches():
    assert api["net"]("D1,4: 2 crop (3/3/8) + 1 rare; D2: 1 crop", 6, {"crop": (3, 3, 8), "rare": (1, 1, 4)}) == 15
    assert api["net"]("no planting", 1, {}) == 0


def test_order():
    p = "Context: 2 plots and 6 days; catalog: one_bean 3/2/5; rye 1/3/4.\nStone: D1: 1 rye\nRiver: D1: 1 one_bean\nReply."
    assert api["choose"](p) == {"pick": 1, "profit": [2, 3]}
