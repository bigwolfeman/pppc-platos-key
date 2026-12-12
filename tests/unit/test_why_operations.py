import re
from dataclasses import FrozenInstanceError

import pytest

from lab.why.operations import POLICIES
from lab.why.spec import NAMES, Policy

# Words that would state a pick-the-larger/smaller rule or imply the direction of an error.
DIRECTION = re.compile(
    r"\b(high\w*|low\w*|larg\w*|small\w*|great\w*|big\w*|more|most|fewer|fewest|less|least|"
    r"max\w*|minim\w*|inflat\w*|exceed\w*|extra)\b",
    re.IGNORECASE,
)
NAME_RE = re.compile("|".join(rf"{n}" for n in NAMES), re.IGNORECASE)
STOP = frozenset(
    [
        "the",
        "a",
        "an",
        "of",
        "is",
        "are",
        "and",
        "to",
        "in",
        "that",
        "for",
        "it",
        "its",
        "from",
        "on",
        "who",
        "has",
        "have",
        "with",
        "by",
        "when",
        "what",
        "this",
        "their",
        "as",
        "at",
        "or",
    ]
)


def test_inventory():
    assert isinstance(POLICIES, tuple)
    assert len(POLICIES) == 32
    assert all(type(p) is Policy for p in POLICIES)


def test_frozen():
    with pytest.raises(FrozenInstanceError):
        POLICIES[0].key = "x"  # type: ignore[misc]


def test_distinctness():
    assert len({p.key for p in POLICIES}) == 32
    assert len({p.situation.lower() for p in POLICIES}) == 32
    assert len({s.lower() for p in POLICIES for s in p.sources}) == 64
    assert len({r.lower() for p in POLICIES for r in p.reasons}) == 64


@pytest.mark.parametrize("p", POLICIES, ids=lambda p: p.key)
def test_fields(p):
    assert re.fullmatch(r"[a-z]+(?:_[a-z]+)*", p.key)
    assert isinstance(p.sources, tuple) and isinstance(p.reasons, tuple)
    assert len(p.sources) == len(p.reasons) == 2
    assert p.sources[0] != p.sources[1] and p.reasons[0] != p.reasons[1]
    # situation: one short sentence, no digits
    assert p.situation.endswith(".") and p.situation.count(".") == 1
    assert p.situation[0].isupper() and not re.search(r"\d|\n", p.situation)
    assert 5 <= len(p.situation.split()) <= 20
    for s in p.sources:
        assert s == s.strip() and s == s.lower() and not re.search(r"[:\n\d]", s)
        assert 2 <= len(s.split()) <= 5
    for r in p.reasons:
        assert r == r.strip() and not re.search(r"\d|\n|[.:]", r)
        assert r[0].islower() and 4 <= len(r.split()) <= 22


@pytest.mark.parametrize("p", POLICIES, ids=lambda p: p.key)
def test_no_leaks(p):
    text = " ".join((p.key, p.situation, *p.sources, *p.reasons))
    assert not NAME_RE.search(text)
    assert not DIRECTION.search(text)
    # the situation must not name either source
    for s in p.sources:
        assert s.lower() not in p.situation.lower()
    # a reason must not name the other source
    for i in (0, 1):
        assert p.sources[1 - i].lower() not in p.reasons[i].lower()


@pytest.mark.parametrize("p", POLICIES, ids=lambda p: p.key)
def test_rendering(p):
    for s, r in zip(p.sources, p.reasons, strict=True):
        line = f"Use {s} because {r}."
        assert line.count(".") == 1 and "\n" not in line


def test_reasons_are_distinct_circumstances():
    """Within a policy, the two reasons must share under half of their content words."""
    for p in POLICIES:
        a, b = ({w for w in re.findall(r"[a-z']+", r.lower()) if w not in STOP} for r in p.reasons)
        assert len(a & b) / min(len(a), len(b)) < 0.5, p.key
