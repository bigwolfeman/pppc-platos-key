"""Synthetic check: stream-specific compression is different from truncating all evidence upfront."""

import runpy
from pathlib import Path

import torch

from lab.evidence_width.learner import adapt, increment, unit

SPIKE = runpy.run_path(str(Path(__file__).resolve().parents[2] / "lab/spikes/write-rank/inspect_rank.py"))


def test_two_keys():
    torch.manual_seed(3)
    e = unit(torch.randn(4, 16, 2, 192))
    c = unit(torch.randn(4, 1, 2, 32)).expand(-1, 16, -1, -1)
    mat, _ = adapt(e, c, torch.randn(4, 16, 2), torch.randint(2, (4, 16, 2)).float())
    a, b, s = SPIKE["factor"](mat)
    assert (s[:, 2] < 1e-5).all()
    ef = unit(torch.randn_like(e))
    cf = unit(torch.randn_like(c))
    actual = increment(ef, cf, mat)
    got = SPIKE["apply"](a, b, ef.flatten(1, 2), cf.flatten(1, 2))
    torch.testing.assert_close(actual.flatten(1, 2), got, atol=2e-6, rtol=1e-5)
    assert SPIKE["analyze"](mat, (a, b))["two"]["max_relative_frobenius"] < 1e-5


def test_more_than_two_keys():
    x = torch.eye(8)[None]
    a, b, _ = SPIKE["factor"](x)
    assert SPIKE["analyze"](x, (a, b))["two"]["max_gain2_ideal_bound"] == 2.0
