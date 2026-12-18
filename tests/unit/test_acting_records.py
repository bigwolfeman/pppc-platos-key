"""Regression test: published own-policy counts (acting.json, chunks.json) and block-bootstrap sensitivity.

The intervals are conditional on the same 32 mapping blocks; they are a sensitivity check, not new evidence.
"""

import importlib.util
from pathlib import Path

import numpy as np

SPIKE = Path(__file__).resolve().parents[2] / "lab/spikes/matched-bit-refit"
spec = importlib.util.spec_from_file_location("verify_aggregates", SPIKE / "verify_aggregates.py")
va = importlib.util.module_from_spec(spec)
spec.loader.exec_module(va)

# NOTES.md own-policy table: per chunk, [practice bal, held bal, practice skew, held skew, rare skew, noisy bal, noisy skew]
TABLE = {
    "once": [27204, 34740, 32342, 38576, 10066, 31570, 35982],
    "1": [26633, 33461, 29911, 35925, 11182, 29830, 32026],
    "64": [28450, 35621, 32335, 37977, 11812, 32199, 33815],
    "256": [29237, 37922, 33666, 40301, 12477, 33756, 35594],
    "616": [27204, 42124, 32342, 43128, 13595, 37007, 38525],
}
# published (1 / 64 / 256 / 616 / once) practice and held, per stratum, from acting.json column sums
PRACTICE_NOISY_BAL = {"once": 25454, "256": 26956}


def test_published_table_counts():
    a, _ = va.load()
    for k, (pb, hb, ps, hs, rare, nb, ns) in TABLE.items():
        s = a[k].sum(0)
        assert (s[0, 4], s[0, 0], s[2, 4], s[2, 0], s[2, 3], s[1, 0], s[3, 0]) == (pb, hb, ps, hs, rare, nb, ns)
    assert PRACTICE_NOISY_BAL["once"] == a["once"].sum(0)[1, 4]


def test_prose_counts_and_denominator():
    a, c = va.load()
    s = a["256"].sum(0)
    assert (s[0, 1], s[0, 2]) == (11787, 8605)  # fixed / broke vs no replay at 256, balanced
    assert s[0, 4] - a["once"].sum(0)[0, 4] == 2033  # extra balanced practice successes
    assert a["256"].sum(0)[3, 0] - a["once"].sum(0)[3, 0] == -388  # skewed noisy held net
    assert (c["616"].sum(0)[0, 1], c["616"].sum(0)[0, 2]) == (15496, 6244)  # complete vs immediate, balanced
    assert round((15496 - 6244) / va.N * 100, 2) == 11.73
    assert va.N == 78848


def test_archives_consistent():
    a, c = va.load()
    assert va.consistency(a, c) == []
    for k, v in a.items():
        assert v.shape == (32, 4, 5), k
    # full buffer cannot affect the practice stream: practice equals no replay at every block
    assert np.array_equal(a["616"][:, :, 4], a["once"][:, :, 4])


def test_bootstrap_intervals():
    a, _ = va.load()
    got = {k: va.bootstrap(g) for k, g in va.comparisons(a).items()}
    exp = {
        "chunk256 vs once, practice": [(2.58, 2.26, 2.88), (1.90, 1.65, 2.15), (1.68, 1.35, 2.02), (0.45, 0.07, 0.83)],
        "chunk256 vs once, held": [(4.04, 3.36, 4.68), (2.77, 2.07, 3.52), (2.19, 1.53, 2.83), (-0.49, -1.13, 0.11)],
        "full vs once, held": [(9.36, 8.78, 9.97), (6.90, 6.32, 7.49), (5.77, 5.32, 6.22), (3.23, 2.72, 3.71)],
        "immediate vs once, practice": [
            (-0.72, -1.21, -0.25),
            (-0.57, -0.99, -0.17),
            (-3.08, -3.67, -2.52),
            (-3.68, -4.12, -3.24),
        ],
        "immediate vs once, held": [
            (-1.62, -2.28, -1.00),
            (-2.21, -2.92, -1.49),
            (-3.36, -4.08, -2.65),
            (-5.02, -5.72, -4.35),
        ],
        "chunk256 vs immediate, held": [(5.66, 5.03, 6.26), (4.98, 4.22, 5.77), (5.55, 4.71, 6.35), (4.53, 3.76, 5.31)],
    }
    for k, rows in exp.items():
        np.testing.assert_allclose(got[k], np.array(rows), atol=0.006, err_msg=k)
    assert not got["full vs once, practice"].any()
    # skewed noisy: 256 held interval includes zero; the other three 256 held intervals exclude it
    assert got["chunk256 vs once, held"][3, 2] > 0 > got["chunk256 vs once, held"][3, 1]
