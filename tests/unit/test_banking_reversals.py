import json
import runpy
from pathlib import Path


def test_reversal_audit():
    root = Path(__file__).parents[2] / "lab"
    d = root / "spikes/banking-reversals"
    f = runpy.run_path(str(d / "offsets.py"))
    expected = json.loads((d / "offsets.json").read_text())
    pairs = json.loads((d / "result.json").read_text())
    truth = f["index"]("rows.json")
    for group, tests in expected.items():
        ids = pairs[group]["pairs"]
        assert len({k for pair in ids for k in pair}) == 2 * len(ids)
        for a, x in tests.items():
            raw = f["index"](("multi" if a == "four_four" else "read") + "/rows.json")
            assert f["compare"](ids, truth, raw, a) == x
            for i, j in ids:
                assert truth[i]["stream"] == truth[j]["stream"] and truth[i]["form"] == truth[j]["form"]
                if group == "hidden_exact":
                    assert truth[i]["category"] == truth[j]["category"] == "hidden"


def test_replay_field_statistics():
    from lab.field_views.score import compare

    p = Path(__file__).parents[2] / "lab/experiments/results"
    bank = p / "2026-12-14-archived-banking-consolidation"
    farm = p / "2026-12-14-farm-plan-transfer"
    rows = [r for path in (bank, farm) for r in json.loads((path / "rows.json").read_text())]
    report = compare(rows)
    for field, path in [("banking", bank), ("farm", farm)]:
        result = json.loads((path / "result.json").read_text())
        assert result[field] == report[field]
        for key, parts in result["partitions"].items():
            for name, v in parts.items():
                assert v == report["partitions"][key][name]
    arithmetic = json.loads((p.parents[1] / "spikes/visible-farm-arithmetic/predictions.json").read_text())
    for r in rows:
        if r["stream"] == "farm":
            c = arithmetic[r["id"]]
            assert c["profit"] == r["profit"] and r["reward"][c["pick"]] == max(r["reward"])
