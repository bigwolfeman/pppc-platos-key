import re

from lab.why.software import POLICIES
from lab.why.spec import NAMES, Policy

_BANNED = re.compile(
    r"\b(higher|lower|larger|smaller|greater|bigger|more|fewer|less|most|least|"
    r"highest|lowest|maximum|minimum|max|min|north|east|west|rule|policy|hidden)\b",
    re.IGNORECASE,
)


def test_count_and_types() -> None:
    assert len(POLICIES) == 32
    assert all(type(p) is Policy for p in POLICIES)
    assert all(len(p.sources) == 2 and len(p.reasons) == 2 for p in POLICIES)


def test_global_distinctness() -> None:
    assert len({p.key for p in POLICIES}) == 32
    assert len({p.situation for p in POLICIES}) == 32
    sources = [s for p in POLICIES for s in p.sources]
    reasons = [r for p in POLICIES for r in p.reasons]
    assert len(set(sources)) == len(sources)
    assert len(set(reasons)) == len(reasons)
    for p in POLICIES:
        assert p.sources[0] != p.sources[1]
        assert p.reasons[0] != p.reasons[1]


def test_keys() -> None:
    assert all(re.fullmatch(r"[a-z]+(_[a-z]+)*", p.key) for p in POLICIES)


def test_no_digits_or_separators() -> None:
    for p in POLICIES:
        for text in (p.situation, *p.sources, *p.reasons):
            assert not re.search(r"\d", text), text
            assert "\n" not in text and text == text.strip()
        for s in p.sources:
            assert ":" not in s, s
            assert 1 <= len(s.split()) <= 5, s


def test_situation_shape() -> None:
    for p in POLICIES:
        assert p.situation.endswith(".") and p.situation.count(".") == 1
        assert p.situation.startswith("The ") or p.situation.startswith("A ")
        assert "deciding how many" in p.situation
        assert len(p.situation.split()) <= 20


def test_reason_shape_and_sentence() -> None:
    for p in POLICIES:
        for s, r in zip(p.sources, p.reasons):
            assert not r.endswith((".", "!", "?")) and ":" not in r
            assert r[0].islower() and 4 <= len(r.split()) <= 16, r
            sentence = f"Use {s} because {r}."
            assert sentence.count(".") == 1


def test_no_leakage_words() -> None:
    for p in POLICIES:
        for text in (p.situation, *p.sources, *p.reasons):
            assert not _BANNED.search(text), (p.key, text)
            for name in NAMES:
                assert name.lower() not in text.lower()


def test_no_security_topics() -> None:
    topics = re.compile(r"secur|vulnerab|secret|leak|credential|exploit|attack", re.IGNORECASE)
    for p in POLICIES:
        for text in (p.key, p.situation, *p.sources, *p.reasons):
            assert not topics.search(text), (p.key, text)
    keys = {p.key for p in POLICIES}
    assert {"translation_strings", "missing_docs"} <= keys


def test_situation_does_not_name_sources_or_reasons() -> None:
    for p in POLICIES:
        for s in p.sources:
            assert s.lower() not in p.situation.lower()


def test_scope_units_consistent() -> None:
    """Both sources share a unit: a unit word in the situation must not be
    contradicted by a source naming another unit."""
    units = {"seconds", "milliseconds", "megabytes"}
    for p in POLICIES:
        present = {u for u in units if u in p.situation}
        for text in (*p.sources, *p.reasons):
            assert not (set(text.split()) & (units - present)), (p.key, text)
