"""Regression fixture: a real syntactically valid wrong note, but simulated action choices."""

from dataclasses import replace

import pytest

from lab.decision_replay.scorer import digest
from lab.home_followup.fixtures import fixtures
from lab.lesson_review.admission import Probe, review


def test_reversed_exception_quarantined_even_if_net_positive():
    (stream,) = fixtures()
    family = "blank-readings"
    # Engineering smoke, Qwen3.5-0.8B, 79267f7. This contradicts the dial correction.
    note = (
        "When Shop Sheet Verification, Verify blank days against scale totals and confirm planer feed dial settings "
        "before counting. Exception: If planer feed dial leaves blank, drop blanks to match scale totals; "
        "do not carry previous setting forward."
    )
    fingerprint = digest([stream.project, family, note])
    ds = [d for d in stream.decisions if d.family == family and d.phase == "practice"]

    def choose(d, verb):
        return next(i for i, op in enumerate(d.actions) if op.startswith(verb))

    # Simulate following the faulty instruction: use observed-only mean even for a dial.
    probes = [Probe(d.key, fingerprint, choose(d, "Carry"), choose(d, "Average")) for d in ds]
    result = review(stream, family, note, probes)
    assert result["status"] == "quarantine" and len(result["fixed"]) == 4 and len(result["broken"]) == 2
    assert set(result["broken"]) == {d.key for d in ds if d.group == "exception"}
    assert review(stream, family, note, [replace(p, with_note=p.unaided) for p in probes])["status"] == "no_benefit"
    with pytest.raises(ValueError, match="unmatched"):
        review(stream, family, "different", probes)
    with pytest.raises(ValueError, match="practice"):
        review(stream, family, note, probes[:-1] + [replace(probes[-1], decision=stream.decisions[-1].key)])


def test_replay_uses_the_actual_candidate_and_never_audit():
    from lab.lesson_review.admission import replay_candidate

    (s,) = fixtures()
    note = "Candidate text only."

    def check_prompts(inputs):
        assert len(inputs) == 12 and sum(note in p for p in inputs) == 6
        assert all(d.request not in p for p in inputs for d in s.decisions if d.phase == "audit")
        assert all(r.note not in p for p in inputs for r in s.rules)
        return {p: ([0.0, 1.0, 2.0], 100) for p in inputs}

    r = replay_candidate(s, s.rules[0].family, note, check_prompts)
    assert r["status"] == "no_benefit" and len(r["practice"]) == 12


def test_constant_position_blocks_admission_without_looking_at_audit():
    from lab.home_followup.reader import reader_gate

    controls = [
        {"phase": "practice", "id": str(i), "target": i, "arm": arm, "pred": 0}
        for i in range(3)
        for arm in ("none", "forced")
    ]
    audit = [{"phase": "audit", "id": "other", "arm": "none", "pred": 2}]
    assert reader_gate(controls + audit)["status"] == "invalid_constant_label"
    assert reader_gate(controls + audit)["counts_abc"] == {"none": [3, 0, 0], "forced": [3, 0, 0]}
    controls[-1]["pred"] = 1
    assert reader_gate(controls)["status"] == "variable_labels"
    with pytest.raises(ValueError, match="incomplete"):
        reader_gate(controls[:-1])
