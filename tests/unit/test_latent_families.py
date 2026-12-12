import dataclasses
import difflib
import re
from pathlib import Path

import pytest

from lab.latent_scope.families import FAMILIES, SMOKE, Family

ALL = FAMILIES + (SMOKE,)
BANNED = re.compile(r"\b(exception|exceptions|exceptional|default|defaults|ordinary|otherwise)\b", re.IGNORECASE)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _requests(f: Family) -> list[str]:
    return [*f.ordinary, *f.exception]


def test_counts_and_types():
    assert len(FAMILIES) == 24
    assert isinstance(FAMILIES, tuple) and isinstance(SMOKE, Family)
    assert SMOKE not in FAMILIES
    for f in ALL:
        assert len(f.actions) == len(f.ordinary) == len(f.exception) == 3
        assert all(isinstance(x, str) and x.strip() for x in (f.key, f.condition, *f.actions, *_requests(f)))


def test_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        FAMILIES[0].key = "x"  # type: ignore[misc]


def test_keys_unique_and_smoke_disjoint():
    keys = [f.key for f in ALL]
    assert len(set(keys)) == 25
    assert all(re.fullmatch(r"[a-z][a-z0-9_]*", k) for k in keys)


def test_requests_all_distinct_across_families_and_smoke():
    texts = [_norm(r) for f in ALL for r in _requests(f)]
    assert len(texts) == 150
    assert len(set(texts)) == 150


def test_actions_distinct_short_and_unique_across_families():
    seen = set()
    for f in ALL:
        assert len({_norm(a) for a in f.actions}) == 3
        for a in f.actions:
            assert 2 <= len(a.split()) <= 8, a
            assert a[0].isupper() and not a.endswith("."), a
            assert _norm(a) not in seen, a
            seen.add(_norm(a))


def test_no_action_text_in_requests():
    for f in ALL:
        for r in _requests(f):
            for a in f.actions:
                assert _norm(a) not in _norm(r), (f.key, a, r)
                assert _norm(a).rstrip(".") not in _norm(r)


def test_requests_do_not_use_policy_words_or_quote_condition():
    for f in ALL:
        assert BANNED.search(" ".join(_requests(f))) is None, f.key
        for r in _requests(f):
            assert _norm(f.condition) not in _norm(r), (f.key, r)
            assert not r.lower().startswith("if ")


def test_conditions_complete_if_clause():
    for f in ALL:
        assert not f.condition.lower().startswith("if ")
        assert not f.condition.endswith((".", ",", ":"))
        assert f.condition == f.condition.strip()
        assert len(f.condition.split()) >= 4


def test_request_length_reasonable():
    for f in ALL:
        for r in _requests(f):
            assert 8 <= len(r.split()) <= 30, r
            assert r.endswith((".", "?", "!", "'")) or r[-1].isalnum() is False


def test_pairs_differ_but_share_situation():
    for f in ALL:
        for o, e in zip(f.ordinary, f.exception, strict=True):
            assert _norm(o) != _norm(e)
            ratio = difflib.SequenceMatcher(None, _norm(o), _norm(e)).ratio()
            assert ratio >= 0.5, (f.key, ratio, o, e)


def test_situations_within_family_are_distinct():
    for f in ALL:
        # each of the three paired situations is a different scenario (low overlap between pairs)
        for i in range(3):
            for j in range(i + 1, 3):
                r = difflib.SequenceMatcher(None, _norm(f.ordinary[i]), _norm(f.ordinary[j])).ratio()
                assert r < 0.8, (f.key, i, j, r)


def test_no_request_or_action_reused_in_other_lab_code():
    root = Path(__file__).resolve().parents[2] / "lab"
    own = root / "latent_scope"
    blob = "\n".join(
        _norm(p.read_text(errors="ignore"))
        for p in root.rglob("*")
        if p.is_file() and own not in p.parents and p.suffix in {".py", ".md", ".json", ".jsonl", ".txt"}
    )
    for f in ALL:
        for text in (*_requests(f), *f.actions, f.condition):
            assert _norm(text) not in blob, text
