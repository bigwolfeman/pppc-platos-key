"""Replay committed matched-world results from the portable rows and reload a committed tiny reader."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from lab.neural_worlds import readers, stats

RES = Path(__file__).resolve().parents[2] / "lab/experiments/results/2026-12-16-neural-worlds-matched-reversals"
pytestmark = pytest.mark.skipif(not RES.exists(), reason="results not committed yet")


def test_primary_interval_replays_from_rows():
    t = json.loads((RES / "result.json").read_text())
    rows = json.load(gzip.open(RES / "rows.json.gz", "rt"))["test_fresh"]
    rev = np.array(rows["cls"]) == "r"
    a, b = np.array(rows["arms"]["neural/match_dod"]["both"]), np.array(rows["arms"]["neural/rand_ord"]["both"])
    got = stats.paired(a[rev], b[rev], seed=0, draws=10000)
    want = t["budgets"]["1000"]["test_fresh"]["contrasts"]["both/reversal"]["PRIMARY: neural/match_dod - neural/rand_ord"]
    assert got["n"] == want["n"] == int(rev.sum()) == 673
    assert got["mean_diff"] == pytest.approx(want["mean_diff"], abs=2e-3)  # rows are rounded to 3 decimals
    assert (got["lo"] > 0) == (want["lo"] > 0)


def test_positive_and_negative_controls_in_committed_rows():
    rows = json.load(gzip.open(RES / "rows.json.gz", "rt"))
    for name, r in rows.items():
        rev = np.array(r["cls"]) == "r"
        assert np.all(np.array(r["arms"]["fixed/oracle"]["both"])[rev] == 1.0)
        for arm in ("neural/blind_match_dod", "fixed/max_value_routine", "fixed/min_resource_routine", "main/match_dod"):
            assert np.all(np.array(r["arms"][arm]["both"])[rev] == 0.0), (name, arm)


def test_committed_reader_reloads_and_is_tiny():
    p = RES / "weights/match_dod_init0.pt"
    assert p.stat().st_size < 40_000
    r = readers.load_reader(str(p))
    assert sum(x.numel() for x in r.net.parameters()) < 5000 and r.blind is False


def test_followup_controls_and_replay():
    d = Path(RES).parent / "2026-12-16-neural-worlds-objective-versus-architecture"
    t = json.loads((d / "result.json").read_text())
    rows = json.load(gzip.open(d / "rows.json.gz", "rt"))
    rev = np.array(rows["cls"]) == "r"
    assert rev.sum() == t["counts"]["reversal"] == 721
    for lam in ("0", "4", "16"):
        assert np.all(np.array(rows["arms"][f"additive/lam{lam}"]["both"])[rev] == 0.0)
    a, b = (np.array(rows["arms"][k]["both"])[rev] for k in ("interaction/lam4", "interaction/lam0"))
    got = stats.paired(a, b, seed=0, draws=10000)
    want = t["contrasts"]["interaction/lam4 - interaction/lam0"]
    assert got["mean_diff"] == pytest.approx(want["mean_diff"], abs=2e-3) and got["lo"] > 0 and want["lo"] > 0
