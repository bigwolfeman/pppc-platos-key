from math import nextafter

import pytest

from scripts.verify_scope_result import compare


def test_one_ulp_softmax_only():
    x = 0.6314396486239415
    y = nextafter(x, 1.0)
    assert compare({"softmax": {"mean_top_prob": x}}, {"softmax": {"mean_top_prob": y}}) == 1
    for key in ("mean", "lo", "hi", "n_correct", "greedy_accuracy"):
        with pytest.raises(ValueError):
            compare({"primary": {key: x}}, {"primary": {key: y}})
    with pytest.raises(ValueError):
        compare({"softmax": {"mean_top_prob": x}}, {"softmax": {"mean_top_prob": x + 0.0001}})
