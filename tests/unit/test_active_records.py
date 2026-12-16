import gzip
import json
from pathlib import Path

from lab.active_voice import offline
from lab.close_call import run as cheap
from lab.decision_replay.scorer import digest
from lab.even_voice import run as even

ROOT = Path(__file__).resolve().parents[2] / "lab/experiments/results"


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes())


def test_portable_cheap():
    p = ROOT / "2026-12-16-close-calls-versus-committees"
    assert cheap.compare(read(p / "rows.json.gz")) == read(p / "result.json")
    assert digest(read(p / "decisions.json.gz")) == read(p / "receipts/trial-choose.json")["result"]["seal"]


def test_both_choice_seals():
    p = ROOT / "2026-12-16-normalized-early-acquisition"
    q = ROOT / "2026-12-16-even-activation-readout"
    rows = read(p / "rows.json.gz")
    main = read(p / "decisions.json.gz")
    choices = read(q / "choices.json")
    assert digest(main) == read(p / "choose-receipt.json")["result"]["seal"]
    assert digest(choices) == read(q / "choose-receipt.json")["result"]["seal"]
    assert all(
        x["picks"] == y["picks"] and y["picks"]["uniform__qwen"][-1] == z["picks"]["raw"]
        for x, y, z in zip(main, rows, choices, strict=True)
    )
    assert offline.compare(rows) == read(p / "result.json")
    assert even.summarize(choices, rows) == read(q / "result.json")
