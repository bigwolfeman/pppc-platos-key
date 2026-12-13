import re

from lab.authority.software import SCENES
from lab.authority.spec import Scene, Trait

BANNED_TEXT = ("north", "east", "west", "agent", "source", "identity", "action")
SECURITY = (
    "secur", "secret", "vulnerab", "password", "token", "auth", "encrypt", "credential",
    "exploit", "cve", "permission", "malware", "attack", "threat", "leak", "privacy",
)  # fmt: skip
HINTS = (
    "better", "correct", "primary", "official", "trust", "authorit", "reliable", "accurate", "preferred",
    "larger", "smaller", "more", "fewer", "higher", "lower", "ship", "image", "first",
)  # fmt: skip
NEGATION = re.compile(r"\b(no|not|non|none|never|without|neither|nor|excluding|exclusion|lack|lacking)\b|n't")


def traits():
    return [t for s in SCENES for t in s.traits]


def test_shape_and_uniqueness():
    assert isinstance(SCENES, tuple) and len(SCENES) == 32
    assert all(type(s) is Scene and len(s.traits) == 2 for s in SCENES)
    assert all(type(t) is Trait for t in traits())
    assert len({id(s) for s in SCENES}) == 32
    assert len({s.key for s in SCENES}) == 32
    assert len({s.context for s in SCENES}) == 32
    assert len({t.name.lower() for t in traits()}) == 64
    assert all(re.fullmatch(r"[a-z]+(_[a-z]+)*", s.key) for s in SCENES)


def test_contexts_are_concise_neutral_sentences():
    for s in SCENES:
        c = s.context
        assert re.fullmatch(r"Two reports (count|measure) [^.]+\.", c), c
        assert 6 <= len(c.split()) <= 18, c
        assert not re.search(r"[\d:;\"'\u201c\u201d]", c), c
        low = c.lower()
        assert not any(w in low for w in BANNED_TEXT + SECURITY + HINTS), c


def test_traits_are_clean():
    for t in traits():
        for text in (t.name, t.yes, t.no):
            assert text == text.strip() and text
            assert not re.search(r"\d|[:;\"'\u201c\u201d]", text), text
            assert not re.search(r"[.!?,]$", text), text
            low = text.lower()
            assert not any(w in low for w in BANNED_TEXT + SECURITY), text
        assert 2 <= len(t.name.split()) <= 5 and "-" not in t.name
        assert not NEGATION.search(t.name), t.name
        for clause in (t.yes, t.no):
            assert clause[0].islower(), clause
            assert t.name.lower() not in clause.lower()
            assert not any(w in clause.lower() for w in HINTS), clause
        assert t.yes != t.no
        assert t.yes.split()[-1] != t.no.split()[-1] or len(t.yes.split()) > 2


def test_traits_are_distinct_within_scene():
    for s in SCENES:
        a, b = s.traits
        assert a.name.lower() != b.name.lower()
        assert not {a.yes, a.no} & {b.yes, b.no}
        assert set(a.name.lower().split()) != set(b.name.lower().split())


def test_no_overlap_with_previous_why_contexts():
    from lab.why.software import _ROWS

    old = {row[1].lower() for row in _ROWS}
    assert not old & {s.context.lower() for s in SCENES}
    assert not {r[0] for r in _ROWS} & {s.key for s in SCENES}


def test_frozen():
    import dataclasses

    import pytest

    with pytest.raises(dataclasses.FrozenInstanceError):
        SCENES[0].key = "x"
