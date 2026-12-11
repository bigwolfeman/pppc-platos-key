from dataclasses import FrozenInstanceError, replace

import pytest

from lab.decision_replay.world import FAMILIES, Case, make_case

VARIANTS = ("incident", "replay1", "replay2", "audit", "exception", "later")


def test_family_inventory():
    assert isinstance(FAMILIES, tuple)
    assert len(FAMILIES) == len(set(FAMILIES)) == 12
    assert all(isinstance(name, str) and name for name in FAMILIES)


@pytest.mark.parametrize("family", FAMILIES)
def test_twins_and_postconditions(family):
    requests, items = set(), set()
    for variant in VARIANTS:
        left, right = (make_case(family, p, variant) for p in (0, 1))
        assert isinstance(left, Case)
        assert left.request == right.request
        assert left.actions == right.actions
        assert isinstance(left.actions, tuple)
        assert len(left.actions) == len(set(left.actions)) == 3
        assert left.lesson != right.lesson and left.raw != right.raw
        assert all(tag not in left.request.lower() for tag in (*VARIANTS, *FAMILIES, "project"))
        requests.add(left.request)
        items.add(left.request.split("`")[1])
        for p, case in enumerate((left, right)):
            incident = make_case(family, p, "incident")
            assert case.lesson == incident.lesson
            assert case.raw == incident.raw
            assert incident.request.split("`")[1] in case.raw.lower()
            if variant != "incident":
                item = case.request.split("`")[1]
                assert item not in (case.raw + case.lesson).lower()
            winner = 2 if variant == "exception" else p
            # Repeated, out-of-order calls must not carry state across decisions.
            for i in (2, 0, 1, 0, 2, 1):
                assert case.verify(i) is (i == winner)
            # The verifier follows the edit, not its position in the tuple.
            rotated = replace(case, actions=case.actions[1:] + case.actions[:1])
            assert [i for i in range(3) if rotated.verify(i)] == [(winner - 1) % 3]
    assert len(requests) == len(items) == len(VARIANTS)


def test_invalid_inputs_and_immutability():
    case = make_case(FAMILIES[0], 0, "incident")
    with pytest.raises(FrozenInstanceError):
        case.request = "edited"
    for index in (-1, 3, False, 1.0):
        with pytest.raises(IndexError):
            case.verify(index)
    for polarity in (-1, 2, True, 0.0):
        with pytest.raises(ValueError):
            make_case(FAMILIES[0], polarity, "incident")
    with pytest.raises(KeyError):
        make_case("unknown", 0, "incident")
    with pytest.raises(ValueError):
        make_case(FAMILIES[0], 0, "unknown")
