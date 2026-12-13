import re
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from lab.authority.daily import SCENES
from lab.authority.spec import Scene, Trait

ROOT = Path(__file__).resolve().parents[2]
NAME_BANNED = {"no", "not", "non", "without", "never", "excluding", "exclusion", "lack", "absence", "none"}
WORD_BANNED = {"north", "east", "west", "agent", "source", "identity", "action", "pine", "criterion"}
FORBIDDEN_CHARS = re.compile(r"[0-9:;\"'`“”‘’]")
ALL_TRAITS = [(s, t) for s in SCENES for t in s.traits]


def words(text):
    return re.findall(r"[a-z]+", text.lower())


def test_shape_and_uniqueness():
    assert isinstance(SCENES, tuple) and len(SCENES) == 32
    assert all(type(s) is Scene and type(s.traits) is tuple and len(s.traits) == 2 for s in SCENES)
    assert all(type(t) is Trait for _, t in ALL_TRAITS)
    assert len({s.key for s in SCENES}) == 32 and len({s.context for s in SCENES}) == 32
    assert all(re.fullmatch(r"[a-z]+(_[a-z]+)*", s.key) for s in SCENES)
    assert len({id(s) for s in SCENES}) == 32


def test_contexts_are_concise_sentences_without_leaks():
    for s in SCENES:
        c = s.context
        assert re.fullmatch(r"Two reports count [^.:;]+\.", c), c
        assert len(words(c)) <= 16 and not FORBIDDEN_CHARS.search(c)
        assert not set(words(c)) & {"pine", "criterion", "trust", "prefer", "choose", "reliable", "accurate"}


def test_trait_text_rules():
    for s, t in ALL_TRAITS:
        for text in (t.name, t.yes, t.no):
            assert text == text.strip() and text.lower() == text and text, (s.key, text)
            assert not FORBIDDEN_CHARS.search(text) and text[-1].isalpha(), (s.key, text)
            assert not set(words(text)) & (WORD_BANNED - {"criterion"}), (s.key, text)
        assert not set(words(t.name)) & NAME_BANNED, (s.key, t.name)
        assert 2 <= len(words(t.name)) <= 4 and len(words(t.yes)) <= 12 and len(words(t.no)) <= 12
        assert t.yes != t.no and t.name not in (t.yes, t.no)
        assert t.name not in t.yes and t.name not in t.no, (s.key, t.name)


def test_traits_are_distinct_and_unique():
    for s in SCENES:
        a, b = s.traits
        assert a.name != b.name
        assert not {a.yes, a.no} & {b.yes, b.no}
    names = [t.name for _, t in ALL_TRAITS]
    assert len(set(names)) == len(names)


def test_no_reuse_of_previous_contexts():
    prior = "\n".join(p.read_text() for p in (ROOT / "lab" / "why").glob("*.py"))
    for s in SCENES:
        assert s.context not in prior and s.key not in re.findall(r'"([a-z_]+)"', prior)


def test_domains_cover_requested_topics_and_exclude_sensitive_ones():
    text = " ".join(s.context.lower() for s in SCENES)
    for topic in (
        "gallery",
        "basketball",
        "grocery",
        "library",
        "museum",
        "warehouse",
        "bakery",
        "rainy",
        "meetings",
        "spelling",
    ):
        assert topic in text
    sensitive = {
        "security",
        "attack",
        "password",
        "malware",
        "medical",
        "disease",
        "patient",
        "virus",
        "drug",
        "weapon",
        "hazard",
    }
    assert not set(words(text + " " + " ".join(t.yes + " " + t.no + " " + t.name for _, t in ALL_TRAITS))) & sensitive


def test_scenes_are_frozen():
    with pytest.raises(FrozenInstanceError):
        SCENES[0].key = "x"
    with pytest.raises(FrozenInstanceError):
        SCENES[0].traits[0].yes = "x"
