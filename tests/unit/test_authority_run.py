"""No registered writer records or actor calls. Practice and mock ledgers only."""

from types import SimpleNamespace

import pytest

from lab.authority import analysis, history, run, writer
from lab.authority.world import ARMS


def demo():
    return history.freeze(True, {}, lambda _, s: None)


def test_twin_gates_and_abstention():
    mem = demo()
    cases, prompts = run.materialize(mem)
    assert len(cases) == 32 and sum(map(len, prompts.values())) == 384
    for q in cases:
        assert q.row["written"] is None and q.row["tool"] is None and q.prompts["writer"] == q.prompts["incident"]
        assert q.row["gold"] == q.row["mapping"][q.row["source"]]
        assert q.row["switch"] == (q.row["criterion"] == q.row["move"])
        assert len(q.prompts["criterion"].split()) == len(q.prompts["detail"].split())
        assert all(
            v.split("Current reports:\n")[1] == q.prompts["incident"].split("Current reports:\n")[1]
            for v in q.prompts.values()
        )
        assert "lookup" not in q.source_prompt and "destination" not in q.source_prompt
    summary = analysis.writer_audit(mem, cases)
    assert summary["verified_both"] == 8 and summary["constant_pointer_both"] == 0
    assert summary["extracted_tool_both"] == 0 and summary["records"] == {"abstain": 8}


def test_source_vs_action_not_answer_copy():
    rows = []
    for q in run.materialize(demo())[0]:
        r = q.row
        logits = {a: [int(j == r["stale"]) for j in range(3)] for a in ARMS}
        logits["criterion"] = [int(j == r["gold"]) for j in range(3)]
        logits["direct"] = [int(j == r["source"]) for j in range(2)]
        rows.append({**r, "logits": logits, "tokens": dict.fromkeys(logits, 100)})
    outcome = analysis.summarize(rows)["semantic"]
    assert outcome["primary"]["ci"]["lo"] == 1
    assert outcome["arms"]["criterion"]["both"] == outcome["arms"]["direct"]["both"] == 8
    assert outcome["arms"]["pointer"]["both"] == 0 and outcome["arms"]["pointer"]["stay_correct"] == 8
    with pytest.raises(ValueError):
        analysis.summarize(rows[:-1])
    with pytest.raises(ValueError):
        analysis.choose([1, float("inf"), 0])
    assert analysis.choose([9, 9, 9]) == 0


def test_template_integrity():
    scenes = history.catalog(False)
    all_traits = []
    for s in scenes.values():
        for t in s.traits:
            assert len(t.name.split()) <= 7
            assert not any(c in t.name + t.yes + t.no for c in ":;\n")
            all_traits.append(t)
    assert len(scenes) == 64 and len(set(all_traits)) == 128
    assert not {s.context for s in scenes.values()} & {s.context for s in history.PRACTICE}


def test_persist_mock_and_verify(tmp_path, monkeypatch):
    class Fake:
        def __init__(self, *a):
            pass

        def __call__(self, ps):
            return [([int(c, 16) for c in run.digest(p)[:3]], 20) for p in ps]

    # No real catalog or test labels are presented to the writer in this mock.
    monkeypatch.setattr(run, "ModelScores", Fake)
    monkeypatch.setattr(run, "boundaries", lambda *a: ([0, 1, 2], 200))
    monkeypatch.setattr("torch.cuda.max_memory_allocated", lambda: 0)
    mem = history.freeze(True, writer.fit(), writer.extract)
    obj = {"memory": mem, "sha": run.digest(mem), "source": run.sources()}
    run.write_json(tmp_path / "smoke.json", obj)
    info, _, _ = run.audit(tmp_path, True)
    run.write_json(tmp_path / "audit.json", {"smoke": info})
    host = SimpleNamespace(device="cpu", tok=None, pin=dict)
    run.execute(host, {}, tmp_path, tmp_path, "smoke")
    run.verify(tmp_path, tmp_path, "smoke", cache=True)
    obj["memory"]["records"][0]["old"] ^= 1
    run.write_json(tmp_path / "smoke.json", obj)
    with pytest.raises(ValueError, match="bad writer seal"):
        run.restore(tmp_path, True)
