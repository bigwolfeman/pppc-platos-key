"""The writer gets practice actions only; the clean reader gets unlabeled questions only."""

from lab.voice_transfer.prepare import material
from lab.voice_transfer.score import ARMS, compare


def test_split_identity():
    data = material()
    p = data["practice"]
    q = data["questions"]
    c = data["context"]
    truth = {r["id"]: r for r in data["truth"]}
    assert all(set(r) == {"id", "family", "prompt", "swapped"} for r in q)
    assert all(set(r) == {"id", "family", "note", "history"} for r in c)
    assert all(set(r) == {"id", "family", "project", "prompt", "swapped", "gold"} for r in p)
    assert [r["id"] for r in c] == [r["id"] for r in q]
    by_prompt = {r["prompt"]: r for r in q}
    for row in q:
        opposite = by_prompt[row["swapped"]]
        a = truth[row["id"]]
        b = truth[opposite["id"]]
        assert a["family"] == b["family"] == row["family"]
        if a["project"] == -1:
            assert a == b
        else:
            assert a["project"] != b["project"] and a["gold"] != b["gold"]
    for family in range(32):
        for project in (0, 1):
            s = [r for r in p if r["family"] == family and r["project"] == project]
            assert len(s) == 8 and sum(r["gold"] for r in s) == 4
    r = compare([{**v, "pred": dict.fromkeys(ARMS, 0)} for v in truth.values()])
    assert r["primary"]["fixed"] == r["primary"]["broken"] == 0
