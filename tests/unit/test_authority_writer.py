"""Plumbing tests for the trained cue writer. Synthetic strings only; not a scientific run."""

import json
from pathlib import Path

import pytest

from lab.authority import writer
from lab.authority.writer import DEV_REVIEWS, extract, fit, parse

W = fit()


def review(cue_a, attr_a, cue_b, attr_b):
    return f"{cue_a}: {attr_a}; {cue_b}: {attr_b}"


def test_fit_json_roundtrip_and_deterministic():
    text = json.dumps(W, sort_keys=True)
    assert json.loads(text) == W
    assert json.dumps(fit(), sort_keys=True) == text
    assert list(W["weights"]) == sorted(W["weights"])
    for v in W["weights"].values():
        assert v == round(v, W["decimals"])
    assert extract(json.loads(text), review("this decides the choice", "a", "not decisive here", "b")) == "a"


def test_learned_signs_cover_requested_vocabulary():
    t = W["weights"]
    for word in ["relevant", "required", "important", "decisive", "essential", "priority", "mandatory", "needed"]:
        assert t[word] > 0.4, word
    for word in ["incidental", "optional", "unrelated", "irrelevant", "unnecessary", "ignored"]:
        assert t[word] < -0.4, word
    assert "not" not in t and "not" in W["negators"]


def test_dev_reviews_fit_and_pick_text_not_index():
    chosen_positions = set()
    for text, idx in DEV_REVIEWS:
        got = extract(W, text)
        assert got == parse(text)[idx][1], text
        chosen_positions.add(idx)
    assert chosen_positions == {0, 1}


# lexical choices: new frames and new word combinations, none copied from the development strings
@pytest.mark.parametrize(
    "cue_yes,cue_no",
    [
        ("essential", "optional"),
        ("mandatory step", "unnecessary step"),
        ("this was needed", "this was ignored"),
        ("priority for us", "irrelevant for us"),
        ("decisive", "incidental"),
        ("relevant", "unrelated"),
        ("important here", "unrelated here"),
        ("required", "not required"),
        ("not optional", "optional"),
        ("not irrelevant", "irrelevant"),
        ("not incidental", "incidental"),
        ("not unnecessary", "unnecessary"),
        ("is not ignored", "is ignored"),
        ("decisive for the choice", "not decisive for the choice"),
        ("not unrelated to the choice", "unrelated to the choice"),
        ("isn't optional", "isn't needed"),
        ("never optional", "never essential"),
    ],
)
@pytest.mark.parametrize("flip", [False, True])
def test_lexical_choices_and_clause_reversal(cue_yes, cue_no, flip):
    yes_is_first = not flip
    a, b = ("alpha unit", "beta unit")
    text = review(cue_yes, a, cue_no, b) if yes_is_first else review(cue_no, b, cue_yes, a)
    assert extract(W, text) == a


def test_reversal_returns_same_attribute_for_all_dev_reviews():
    for text, idx in DEV_REVIEWS:
        (c1, a1), (c2, a2) = parse(text)
        swapped = f"{c2}: {a2}; {c1}: {a1}"
        assert extract(W, swapped) == extract(W, text) == parse(text)[idx][1]


def test_attribute_text_is_never_scored():
    # words that look like cues inside attributes do not matter, and the result is the attribute text verbatim
    text = review("decisive here", "optional irrelevant ignored", "incidental here", "essential mandatory needed")
    assert extract(W, text) == "optional irrelevant ignored"
    assert (
        extract(W, text.replace("optional irrelevant ignored", "x").replace("essential mandatory needed", "y")) == "x"
    )


def test_surrounding_whitespace_and_case_do_not_matter():
    text = "  THIS Is ESSENTIAL :  tidy house  ;  Not NEEDED here : loud street  "
    assert extract(W, text) == "tidy house"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "essential: a",
        "essential: a; optional: b; optional: c",
        "essential: a; optional: b;",
        "essential a; optional b",
        "essential: a; optional b",
        "essential: ; optional: b",
        ": a; optional: b",
        "essential: a: b; optional: c",
        "essential: a, optional: b",
        "123: a; ???: b",
        "essential: a\noptional: b",
    ],
)
def test_malformed_abstains(text):
    assert extract(W, text) is None


@pytest.mark.parametrize("value", [None, 3, b"essential: a; optional: b", ["essential: a; optional: b"]])
def test_non_string_abstains(value):
    assert extract(W, value) is None


@pytest.mark.parametrize(
    "text",
    [
        review("no evidence here", "a", "nothing known", "b"),  # neither cue is informative
        review("essential", "a", "unfamiliar vocabulary", "b"),  # only one side has evidence
        review("zorp", "a", "optional", "b"),
        review("essential", "a", "important", "b"),  # both positive
        review("not needed", "a", "ignored", "b"),  # both negative
        review("optional", "a", "unnecessary", "b"),
        review("not optional", "a", "not irrelevant", "b"),
        review("essential but optional", "a", "unrelated", "b"),  # contradictory inside one cue
        review("incidental yet decisive", "a", "irrelevant", "b"),
        review("essential", "same text", "optional", "Same Text"),  # identical attributes
    ],
)
def test_abstains_without_one_positive_and_one_negative(text):
    assert extract(W, text) is None


def test_negation_scope_and_parity():
    t = W["weights"]
    s = writer.score
    assert s(W, "relevant")[0] == pytest.approx(t["relevant"])
    assert s(W, "not relevant")[0] == pytest.approx(-t["relevant"])
    assert s(W, "not not relevant")[0] == pytest.approx(t["relevant"])
    assert s(W, "relevant, not optional")[0] == pytest.approx(t["relevant"] - t["optional"])
    assert s(W, "unknown words only")[0] == 0.0


def test_unknown_and_empty_weights_abstain():
    empty = {"margin": 0.4, "conflict": 0.5, "negators": ["not"], "weights": {}}
    assert extract(empty, review("essential", "a", "optional", "b")) is None


def test_no_dependency_on_project_data():
    src = Path(writer.__file__).read_text()
    imports = [ln.split()[1].split(".")[0] for ln in src.splitlines() if ln.startswith(("import ", "from "))]
    assert sorted(imports) == ["numpy", "re"]
    assert "open(" not in src and "read_text" not in src
