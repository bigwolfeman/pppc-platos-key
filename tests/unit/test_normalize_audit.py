import json
from pathlib import Path


def test_public_reconstruction_matches_original_null_totals():
    root = Path(__file__).resolve().parents[2] / "lab"
    r = json.loads((root / "spikes/normalize-invalid/result.json").read_text())
    counts = r["overall"]
    rows = [
        json.loads(line)
        for line in (root / "experiments/results/2026-12-17-normalize-trial/per_stream.jsonl").read_text().splitlines()
    ]
    null = [v for v in rows if v["regime"] == "novel" and v["arm"] == "null_decomposed" and v["B"] == 512]
    assert len(null) == 32 and sum(v["ok"] for v in null) == r["rates"][0][0] * counts["n"]
    assert counts["outside_n"] == counts["one"] == 3977
    assert counts["wins"] - counts["losses"] == counts["random"] - counts["gate"]
    assert counts["prefer_outside"] > counts["old"]
