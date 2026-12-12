import re
from collections import Counter

from lab.decision_replay.world import FAMILIES
from lab.home_followup import fixtures as fx
from lab.home_followup.validation import validate

STREAM = fx.fixtures()[0]
DECISIONS = STREAM.decisions


def test_passes_structural_validation_in_development_mode():
    assert validate(fx.fixtures(), development=True) == {"projects": 1, "rules": 3, "decisions": 24}


def test_deterministic_and_seed_sensitive():
    assert fx.fixtures() == fx.fixtures()
    assert fx.fixtures(1) != fx.fixtures()


def test_shape_per_family():
    assert STREAM.project == "Workshop" and len(fx.fixtures()) == 1
    for rule in STREAM.rules:
        mine = [d for d in DECISIONS if d.family == rule.family]
        assert [(d.phase, d.group) for d in mine] == (
            [("practice", "ordinary")] * 4
            + [("practice", "exception")] * 2
            + [("audit", "ordinary"), ("audit", "exception")]
        )


def test_unique_text_and_indices():
    assert len({d.key for d in DECISIONS}) == len({d.request for d in DECISIONS}) == 24
    assert all(type(d.gold) is int and 0 <= d.gold <= 2 and len(set(d.actions)) == 3 for d in DECISIONS)
    assert Counter(d.gold for d in DECISIONS).keys() == {0, 1, 2}  # shuffling spreads the gold index
    assert not {r.family for r in STREAM.rules} & set(FAMILIES)
    for d in DECISIONS:
        low = d.request.casefold()
        assert not any(w in low for w in (d.family, d.phase, "gold", "exception", "ordinary", "audit", "practice"))


def test_chronology():
    rules = [r.available for r in STREAM.rules]
    assert len(set(rules)) == 3 and min(rules) > 0
    practice = [d for d in DECISIONS if d.phase == "practice"]
    audit = [d for d in DECISIONS if d.phase == "audit"]
    assert max(rules) < min(d.decided for d in DECISIONS)
    assert len({d.decided for d in DECISIONS}) == 24 and all(d.available > d.decided for d in DECISIONS)
    assert max(d.available for d in practice) < min(d.decided for d in audit)


def test_gold_is_the_unique_toy_checker_pass():
    # Recompute from the generators' data: the gold action text must match the policy's canonical action.
    for family, (texts, _) in fx._FAMILIES.items():
        for d in (d for d in DECISIONS if d.family == family):
            canonical = 1 if d.group == "exception" else 0
            assert d.actions[d.gold] == texts[canonical]
            assert sorted(d.actions) == sorted(texts)
    for family in fx._FAMILIES:
        for group, data, _ in fx._items(family, 0):
            assert fx._gold(family, group, data) == (1 if group == "exception" else 0)


def test_rules_terse_distinct_and_not_leaking_audits():
    notes = [r.note for r in STREAM.rules]
    assert len(set(notes)) == 3 and len({r.evidence for r in STREAM.rules}) == 3
    for r in STREAM.rules:
        assert len(re.findall(r"\w+|[^\w\s]", r.note)) <= 192  # conservative stand-in for a tokenizer count
        assert "Exception:" in r.evidence and r.note not in r.evidence
    for d in DECISIONS:
        assert d.request not in " ".join(r.note + r.evidence for r in STREAM.rules)
