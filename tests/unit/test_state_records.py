"""Replay stored outcomes and both sealed choices without a simulator or GPU."""

import gzip
import json
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import digest
from lab.state_map import score

ROOT = Path(__file__).resolve().parents[2] / "lab"
A = ROOT / "experiments/results/2026-12-16-structured-versus-latent-readouts"
B = ROOT / "experiments/results/2026-12-16-compute-the-interactions"
D = ROOT / "spikes/candidate-familiarity"


def read(f):
    return json.loads(gzip.decompress(f.read_bytes()) if f.suffix == ".gz" else f.read_text())


def test_coverage():
    plan = read(ROOT / "state_map/split.json")
    keys = [k for m in plan.values() for g in m.values() for _, k in g]
    assert len(set(keys)) == len(keys) == 780
    for name in ("active_voice", "latent_dynamics", "committee", "close_call"):
        assert not set(keys) & {k for m in read(ROOT / name / "split.json").values() for g in m.values() for _, k in g}


def test_two_seals():
    rows = read(A / "rows.json.gz")
    saved = read(A / "result.json")
    joined = (A / "both.sha").read_text().splitlines()
    assert score.compare(rows) == {k: saved[k] for k in ("arms", "contrasts")}
    for base, seal in zip([A, B], joined, strict=True):
        r = read(base / "receipts/trial-predict.json")
        choices = read(base / "choices.json.gz")
        assert digest(r) == seal and digest(choices) == r["result"]["seal"]
        assert read(base / "receipts/trial-grade.json")["previous"] == seal
        for t, x in zip(rows, choices, strict=True):
            assert t["id"] == x["id"]
            for k in x["scores"].keys() & t["scores"].keys():
                assert np.argmax(t["scores"][k]) == np.argmax(x["scores"][k])
        if base == B:
            for name, u in read(B / "result.json")["arms"].items():
                sel = [t["outcomes"][int(np.argmax(x["scores"][name]))] for t, x in zip(rows, choices, strict=True)]
                assert (
                    sum(v["success"] for v in sel) == u["reference"] and np.mean([v["score"] for v in sel]) == u["mean"]
                )


def test_repeated_candidates():
    rows = read(A / "rows.json.gz")
    record = read(D / "result.json")
    assert len(rows) == 512 and record["rankings"]["learned"] == [np.argmax(t["scores"]["learned"]) for t in rows]
    for k, picks in record["rankings"].items():
        selected = [t["outcomes"][i] for i, t in zip(picks, rows, strict=True)]
        assert (
            sum(x["success"] for x in selected) == record["scores"][k]["reference"]
            and np.mean([x["score"] for x in selected]) == record["scores"][k]["mean"]
        )
