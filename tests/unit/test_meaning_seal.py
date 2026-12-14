"""Match the independent blind review and make the reader/teacher boundary explicit."""

import hashlib
import json

import pytest

from lab.decision_replay.scorer import digest
from lab.meaning.cases import BANKS, HERE, family, materials, verify_family


def test_blind_key():
    review = json.loads((HERE / "review.json").read_text())
    codes = [k for k in ("P+", "P-", "Q+", "Q-") for _ in range(3)]
    for bank in BANKS:
        report = review[bank]
        assert report["sha256"] == hashlib.sha256((HERE / (bank + ".json")).read_bytes()).hexdigest()
        assert len(report["permutations"]) == 11
        for idx, labels in zip(report["permutations"], report["independent_labels"], strict=True):
            assert sorted(idx) == list(range(12)) and [codes[i] for i in idx] == labels


def test_seal_and_split():
    data = materials()
    lock = json.loads((HERE / "lock.json").read_text())
    assert {k: digest(v) for k, v in data.items()} == lock["inputs"]
    assert len(data["questions"]) == len(data["truth"]) == 640
    assert all(set(r) == {"id", "family", "prompt"} for r in data["questions"])
    assert all(set(r) == {"id", "family", "note"} for r in data["context"])
    z = set()
    for group in [data, data["calibration"], data["smoke"]]:
        names = {x["prompt"].split(":", 1)[0] for x in group["questions"]}
        assert not (z & names)
        z |= names
    assert len(z) == 88


def test_wrong_proposal_key():
    p, t, r, y = family(10)
    z = p["menu"][0]["entries"][0]
    z["check"] = 1 - z["check"]
    with pytest.raises(ValueError):
        verify_family(10, p, t, r, y)


def test_constant_location_cannot_solve_a_quartet():
    for f in range(44):
        _, t, _, truth = family(f)
        find = {r["id"]: r["prompt"].splitlines()[1].split(":")[0] for r in t}
        for project in (0, 1):
            for group in {v["group"] for v in truth}:
                pair = [v for v in truth if v["group"] == group and v["project"] == project]
                assert len({find[v["id"]] for v in pair}) == 1 and {v["gold"] for v in pair} == {0, 1}
