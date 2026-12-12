"""Offline integration and attribution tests, not an evaluation of the predictions."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from lab.home_followup import engine, run, validation, writer
from lab.home_followup.fixtures import fixtures


def fake_score(prompts):
    return {p: ([1.0, 0.0, -1.0], len(p.split())) for p in prompts}


def abstain(text):
    return {"status": "abstain_model", "note": "", "input_tokens": 12, "output_tokens": 2}


def length(s):
    return len(s.split())


def test_end_to_end_separation_and_coverage():
    (s,) = fixtures()
    called = []

    def extract(evidence):
        called.append(evidence)
        return abstain(evidence)

    def score(prompts):
        assert called == [r.evidence for r in s.rules]
        return fake_score(prompts)

    result = engine.evaluate((s,), score, extract, length, development=True)
    assert result["writer_status"] == {"abstain_model": 3}
    assert result["writer_tokens"] == {"input_tokens": 36, "output_tokens": 6}
    pairs = {(r["id"], r["arm"]): r for r in result["rows"]}
    assert len(pairs) == len(result["rows"]) == 90
    for d in s.decisions:
        if d.phase == "audit":
            assert pairs[d.key, "generated"]["prompt_digest"] == pairs[d.key, "none"]["prompt_digest"]
            assert len({r["target"] for r in result["rows"] if r["id"] == d.key}) == 1
    assert result["summary"]["balanced"]["paired"]["generated-raw"]["ci"] is None
    assert result["summary"]["exception"]["counts"]["mixed"]["n"] == 3
    assert result["summary"]["balanced"]["counts"]["generated"]["n"] == 6
    assert result["plans"]["Workshop"]["stats"]["cost"]["mixed"]["probes"] == 24
    assert result["plans"]["Workshop"]["stats"]["cost"]["ordinary"]["probes"] == 24


def test_no_audit_label_or_future_input_to_selection():
    (s,) = fixtures()
    modified = replace(
        s, decisions=tuple(replace(d, gold=(d.gold + 1) % 3) if d.phase == "audit" else d for d in s.decisions)
    )
    a, b = [engine.evaluate((obj,), fake_score, abstain, length, development=True) for obj in (s, modified)]
    assert a["plans"] == b["plans"] and a["writings"] == b["writings"]
    assert [r["prompt_digest"] for r in a["rows"]] == [r["prompt_digest"] for r in b["rows"]]
    assert a["rows"] != b["rows"]


def test_preflight_precedes_inference_and_errors_do_not_score():
    with pytest.raises(ValueError, match="oversized"):
        engine.evaluate(fixtures(), None, None, lambda _: 193, development=True)

    def too_long(_):
        return dict(abstain(None), status="ok", note="foo " * 193)

    assert engine.evaluate(fixtures(), fake_score, too_long, length, development=True)["writer_status"] == {
        "abstain_budget": 3
    }
    with pytest.raises(RuntimeError, match="writer failure"):
        engine.evaluate(fixtures(), None, lambda _: writer.write("x", lambda p: None), length, development=True)
    with pytest.raises(ValueError, match="reserved"):
        engine.evaluate(fixtures(), None, None, length, development=False)


def test_equal_project_weight_not_pooled():
    rows = []
    for project, n in [("one", 1), ("three", 3)]:
        for i in range(n):
            for group in ["ordinary", "exception"]:
                for arm in ["ordinary", "mixed"]:
                    ok = int((project == "one") == (arm == "mixed"))
                    rows.append(
                        {
                            "arm": arm,
                            "project": project,
                            "phase": "audit",
                            "group": group,
                            "id": group + str(i),
                            "tokens": 1,
                            "ok": ok,
                            "tie": False,
                        }
                    )
    pair = engine.summarize(rows, development=False)["balanced"]["paired"]["mixed-ordinary"]
    assert pair["fixed"] == 2 and pair["broken"] == 6 and pair["mean"] == 0
    assert pair["ci"]["mean"] == 0 and pair["ci"]["n"] == 2
    with pytest.raises(ValueError, match="incomplete"):
        engine.summarize(rows[:-1], development=False)


def test_corrupt_or_failed_writer_cannot_resume(tmp_path):
    def fail(_):
        return {"status": "infrastructure_error", "reason": "test"}

    with pytest.raises(RuntimeError):
        run.checkpoint(tmp_path, "key", fail)
    assert not list(tmp_path.iterdir())
    run.checkpoint(tmp_path, "key", abstain)
    assert run.checkpoint(tmp_path, "key", None) == abstain(None)
    path = next(tmp_path.glob("*.json"))
    path.write_text(path.read_text().replace("abstain_model", "ok"))
    with pytest.raises(ValueError, match="corrupt"):
        run.checkpoint(tmp_path, "key", None)


def source_document():
    # Construct a hypothetical shape, never a rights attestation or allowed in collect.
    (s,) = fixtures()

    def entry(i, r):
        return {"work_id": str(i), "base_commit": "d" * 40, "record": asdict(replace(r, project="Test"))}

    rules = [entry("incident" + str(i), r) for i, r in enumerate(s.rules)]
    decisions = [{**entry(i, d), "passes": [k == d.gold for k in range(3)]} for i, d in enumerate(s.decisions)]
    return {
        "schema": 1,
        "streams": [
            {
                "repository": "https://github.com/test/fixture",
                "project": "Test",
                "source_sha256": "a" * 64,
                "checker_sha256": "b" * 64,
                "test_command": "not executed",
                "independence_review": "mock",
                "rights": {k: {"cleared": True, "basis": "mock only"} for k in ("source", "incidents", "fixtures")},
                "rules": rules,
                "decisions": decisions,
            }
        ],
    }


def test_manifest_is_not_run_permission(tmp_path):
    path = tmp_path / "candidate.json"
    doc = source_document()
    path.write_text(json.dumps(doc))
    cfg = SimpleNamespace(mode="inspect", manifest=str(path))
    streams, report, dev = run.cohort(cfg)
    assert not dev and len(streams) == 1 and len(report["manifest_sha256"]) == 64
    cfg.mode = "collect"
    with pytest.raises(ValueError, match="no reviewed"):
        run.cohort(cfg)
    first = doc["streams"][0]

    def reject(match):
        path.write_text(json.dumps(doc))
        with pytest.raises(ValueError, match=match):
            validation.qualify(path)

    first["rights"]["incidents"]["cleared"] = False
    reject("rights")
    first["rights"]["incidents"]["cleared"] = True
    d = first["decisions"][0]
    d["work_id"] = first["rules"][0]["work_id"]
    reject("reused work")
    d["work_id"] = "fresh"
    d["record"]["available"] = first["decisions"][-1]["record"]["available"]
    reject("not all available")
    d["passes"] = [True, True, False]
    reject("checker")
