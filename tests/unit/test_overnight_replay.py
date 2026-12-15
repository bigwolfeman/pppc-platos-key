from pathlib import Path

from lab.decision_replay.scorer import digest
from lab.farm_search.run import filehash
from lab.farm_voice import stats
from lab.stream_voice.replay import replay
from lab.stream_voice.run import contrasts
from lab.voice_transfer.prepare import read

ROOT = Path(__file__).parents[2] / "lab/experiments/results"


def test_archived_activation_receipts():
    p = ROOT / "2026-12-15-activation-guided-farm-decisions"
    assert digest(read(p / "frozen.json")) == read(p / "choose-receipt.json")["result"]["freeze"]
    assert filehash(p / "weights.npz") == read(p / "fit-receipt.json")["result"]["weights"]
    rows = read(p / "rows.json")
    assert stats.compare(rows) == read(p / "result.json")
    q = ROOT / "2026-12-15-incremental-activation-memory"
    held = read(q / "frozen.json")
    assert digest(held) == read(q / "predict-receipt.json")["result"]["prediction_hash"]
    stitched = []
    for x, y in zip(rows, held, strict=True):
        assert x["id"] == y["id"]
        stitched.append({**x, "scores": y["scores"]})
    assert contrasts(stitched) == read(q / "result.json")["audit"]
    assert len(replay()) == 2


def test_unique_fallback_slot():
    rows = read(ROOT / "2026-12-15-correcting-a-strong-planner/rows.json")
    assert len(rows) == 192
    for row in rows:
        arms = row["arms"]
        cash = arms["expert4"]["cash"]
        assert max(cash[1:]) >= cash[0]
        for a in arms.values():
            assert a["cash"][1:] == cash[1:] and a["profit"] == max(a["cash"])


def test_sparse_receipts():
    import numpy as np

    from lab.one_dream.stats import compare
    from lab.stream_voice.run import ENCODER, Reader

    path = ROOT / "2026-12-15-one-verified-alternative"
    rows = read(path / "rows.json")
    assert compare(rows) == read(path / "result.json")
    assert digest(rows) == read(path / "grade-receipt.json")["result"]["outcomes"]
    assert digest(read(path / "frozen.json")) == read(path / "choose-receipt.json")["result"]["freeze"]
    with np.load(path / "weights.npz", allow_pickle=False) as bank:
        np.testing.assert_array_equal(bank["gap"], Reader.load(path / "gap.npz", ENCODER).w)
