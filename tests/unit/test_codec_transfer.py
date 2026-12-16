import numpy as np
import pytest

from lab.codec_choice.tools import features
from lab.codec_transfer import run


def test_identical_sizes():
    for n in (64, 127, 256, 4097, 100000):
        np.testing.assert_array_equal(run.size_row(n), features(b"x" * n, "size"))


def test_whole_group_ratios():
    rows = []
    for role in ("source", "tests"):
        for i in range(8):
            picks = dict.fromkeys(run.ARMS, 0)
            picks["size"] = 1
            rows.append(
                {
                    "id": role + str(i),
                    "role": role,
                    "group": "a" if i < 3 else "b",
                    "n": 100,
                    "sizes": [50, 48 if i < 3 else 51, 55],
                    "picks": picks,
                }
            )
    result = run.compare(rows)["source"]["size_minus"]["table"]
    assert result["better"] == 3 and result["worse"] == 5 and result["bytes_saved"] == 1
    assert result["mean"] == pytest.approx(0.00125)
    assert result["ci"] == pytest.approx([-0.01, 0.02])
    with pytest.raises(ValueError):
        run.compare(rows + [rows[0]])
