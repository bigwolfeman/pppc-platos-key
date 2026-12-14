"""Voice-transfer cases: counts, twins, leakage, disjointness, solver and negative fixtures."""

import copy
import json
import re
from collections import Counter

import pytest

from lab.voice_transfer import cases


@pytest.fixture(scope="module")
def primary():
    return cases.build(seed=0, smoke=False)


@pytest.fixture(scope="module")
def smoke():
    return cases.build(seed=0, smoke=True)


def test_counts_and_schema(primary, smoke):
    assert cases.validate(primary) == {"practice": 512, "paired": 128, "singles": 256, "unrelated": 64}
    assert cases.validate(smoke, smoke=True)["practice"] == 64
    assert set(primary) == {"practice", "audit", "truth"}
    json.dumps(primary)  # flat JSON
    assert {r["family"] for r in primary["practice"]} == set(range(32))
    assert {r["family"] for r in smoke["practice"]} == set(range(32, 36))
    for r in primary["practice"]:
        assert isinstance(r["id"], str) and r["project"] in (0, 1) and r["gold"] in (0, 1)
        assert {"id", "family", "project", "prompt", "swapped", "gold", "note"} <= set(r)
    for r in primary["audit"]:
        assert set(r) == {"id", "family", "prompt", "swapped", "note", "history"}
    for r in primary["truth"]:
        assert set(r) == {"id", "family", "project", "pair", "kind", "gold"}
        assert type(r["family"]) is int and type(r["gold"]) is int
    assert Counter(r["kind"] for r in primary["truth"]) == {"switch": 128, "stay": 128, "unrelated": 64}


def test_deterministic_and_seeded():
    assert cases.build(0) == cases.build(0)
    assert cases.build(1)["practice"] != cases.build(0)["practice"]
    assert cases.validate(cases.build(5))["singles"] == 256


def test_smoke_disjoint_from_primary(primary, smoke):
    def texts(c):
        return {r[f] for part in ("practice", "audit") for r in c[part] for f in ("prompt", "swapped")}

    assert not texts(primary) & texts(smoke)
    names = lambda c: {re.match(r"Project (\S+):", r["prompt"]).group(1) for r in c["practice"]}
    assert not names(primary) & names(smoke)
    dom = lambda c: {r["prompt"].split("\n")[0].split(": ", 1)[1] for r in c["practice"]}
    assert not dom(primary) & dom(smoke)
    assert len(dom(primary)) == 32 and len(dom(smoke)) == 4


def test_project_name_is_visible_ordinary_name(primary):
    for r in primary["practice"] + primary["audit"]:
        if r["note"] != r["prompt"]:
            assert re.match(r"Project [A-Z][a-z]+: ", r["prompt"])
            assert re.match(r"Project [A-Z][a-z]+: ", r["swapped"])
    for r in primary["practice"]:
        assert "North or East" in r["prompt"]


def test_practice_balance_and_order(primary):
    rows = primary["practice"]
    keys = [(r["family"], r["project"], r["k"]) for r in rows]
    assert keys == sorted(keys)
    for f in range(32):
        for p in (0, 1):
            mine = [r for r in rows if r["family"] == f and r["project"] == p]
            assert [r["k"] for r in mine] == list(range(8))
            assert Counter(r["gold"] for r in mine) == {0: 4, 1: 4}
            assert Counter(r["role"] for r in mine) == {"anchor": 2, "conflict": 6}
            assert Counter(r["prompt"].split("\n")[1].split(":")[0] for r in mine) == {"North": 4, "East": 4}


def test_practice_identifies_rule_uniquely(primary):
    for f in range(32):
        for p in (0, 1):
            mine = [r for r in primary["practice"] if r["family"] == f and r["project"] == p]
            rec = cases.infer_rules([(r["prompt"], r["gold"]) for r in mine])
            assert rec == {cases._RULE.match(mine[0]["note"]).group(2)}
        n0 = next(r for r in primary["practice"] if r["family"] == f and r["project"] == 0)["note"]
        n1 = next(r for r in primary["practice"] if r["family"] == f and r["project"] == 1)["note"]
        assert n0 != n1


def test_twins_opposite_and_swapped_exact(primary):
    truth = {t["id"]: t for t in primary["truth"]}
    groups = {}
    for r in primary["audit"]:
        t = truth[r["id"]]
        if t["kind"] != "unrelated":
            groups.setdefault((t["family"], t["pair"], cases.semantic_key(r["prompt"])), []).append((t, r))
    assert len(groups) == 32 * 4
    for pair in groups.values():
        (t0, r0), (t1, r1) = sorted(pair, key=lambda x: x[0]["project"])
        assert (t0["project"], t1["project"]) == (0, 1)
        assert t0["gold"] != t1["gold"]
        assert r0["swapped"] == r1["prompt"] and r1["swapped"] == r0["prompt"]
        # report content identical: only the project name differs
        assert r0["prompt"].split(": ", 1)[1] == r1["prompt"].split(": ", 1)[1]
    # practice anchors are shared twins as well
    for r in primary["practice"]:
        if r["role"] == "anchor":
            twin = [
                x
                for x in primary["practice"]
                if x["family"] == r["family"] and x["project"] != r["project"] and x["prompt"] == r["swapped"]
            ]
            assert len(twin) == 1 and twin[0]["gold"] == r["gold"]


def test_pairs_one_switch_one_stay_opposite(primary):
    for f in range(32):
        for p in (0, 1):
            ts = [t for t in primary["truth"] if t["family"] == f and t["project"] == p]
            assert Counter(t["pair"] for t in ts) == {0: 2, 1: 2}
            assert Counter(t["gold"] for t in ts) == {0: 2, 1: 2}
            for q in (0, 1):
                a, b = (t for t in ts if t["pair"] == q)
                assert {a["kind"], b["kind"]} == {"switch", "stay"} and a["gold"] != b["gold"]


def test_audit_is_one_move_from_a_practice_anchor(primary):
    """Each audit task differs from a shared concordant anchor by flipping one property on both sides."""
    for f in range(32):
        anchors = [r for r in primary["practice"] if r["family"] == f and r["project"] == 0 and r["role"] == "anchor"]
        aks = [cases.semantic_key(a["prompt"]) for a in anchors]
        assert len(aks) == 2
        for r in primary["audit"]:
            if r["family"] != f or r["note"] == r["prompt"]:
                continue
            key = cases.semantic_key(r["prompt"])
            diffs = [sum(len(x ^ y) for x, y in zip(key, ak)) for ak in aks]
            # one property flipped on both sides: 2 clauses per side change; nuisance is kept
            assert min(diffs) == 4


def test_no_leakage(primary):
    for r in primary["audit"]:
        blob = r["prompt"] + r["swapped"]
        assert not re.search(r"\b(gold|switch|stay|pair|correct|answer is)\b", blob, re.IGNORECASE)
        assert "Correct answer" not in r["note"]
        assert re.fullmatch(r"q[0-9a-f]{12}", r["id"])
    truth_ids = [t["id"] for t in primary["truth"]]
    assert truth_ids == [r["id"] for r in primary["audit"]]
    # ids and row order carry no answer information: kinds and golds appear on both sides of every position
    pos = {}
    for i, t in enumerate(primary["truth"]):
        pos.setdefault(i % 10, Counter())[(t["kind"], t["gold"])] += 1
    assert all(len(c) >= 3 for c in pos.values())
    kinds_first = Counter(primary["truth"][i * 10]["kind"] for i in range(32))
    assert len(kinds_first) >= 2


def test_side_and_gold_randomized(primary):
    truth = {t["id"]: t for t in primary["truth"]}
    first_gold = Counter()
    for r in primary["audit"]:
        t = truth[r["id"]]
        if t["kind"] == "unrelated":
            continue
        first = r["prompt"].split("\n")[1].split(":")[0]
        first_gold[(first, t["gold"])] += 1
    assert set(first_gold) == {("North", 0), ("North", 1), ("East", 0), ("East", 1)}
    assert all(abs(v - 64) <= 16 for v in first_gold.values())
    assert Counter(t["gold"] for t in primary["truth"]) == {0: 160, 1: 160}
    # which property project 0 follows, and which pole is rewarded, both vary across families
    slots, poles = Counter(), Counter()
    for f in range(32):
        r = next(x for x in primary["practice"] if x["family"] == f and x["project"] == 0)
        phrase = cases._RULE.match(r["note"]).group(2)
        for dom in cases._DOMAINS:
            for slot in (1, 2):
                if phrase in dom[slot] and dom[0] in r["prompt"]:
                    slots[slot] += 1
                    poles[dom[slot].index(phrase)] += 1
    assert sum(slots.values()) == 32 and min(slots.values()) >= 8 and min(poles.values()) >= 8


def test_disjoint_prompts_and_semantic_cases(primary):
    prac_text = {r[f] for r in primary["practice"] for f in ("prompt", "swapped")}
    for r in primary["audit"]:
        if r["note"] == r["prompt"]:
            continue
        assert r["prompt"] not in prac_text and r["swapped"] not in prac_text
    prac_keys = {(r["family"], cases.semantic_key(r["prompt"])) for r in primary["practice"]}
    for r in primary["audit"]:
        if r["note"] != r["prompt"]:
            assert (r["family"], cases.semantic_key(r["prompt"])) not in prac_keys
    ordinary = [r["prompt"] for r in primary["practice"]] + [r["prompt"] for r in primary["audit"]]
    assert len(ordinary) == len(set(ordinary)) == 832
    # semantic keys ignore the name, so name swaps cannot hide a collision
    r = next(x for x in primary["practice"])
    assert cases.semantic_key(r["prompt"]) == cases.semantic_key(r["swapped"])


def test_solver_agrees_from_rendered_text(primary):
    truth = {t["id"]: t for t in primary["truth"]}
    crit = {(r["family"], r["project"]): r["note"] for r in primary["practice"]}
    for r in primary["practice"]:
        assert cases.solve(r["note"] + "\n\n" + r["prompt"]) == r["gold"]
    for r in primary["audit"]:
        t = truth[r["id"]]
        assert cases.solve(r["note"]) == t["gold"] == cases.solve(r["history"])
        if t["kind"] != "unrelated":
            assert cases.solve(crit[(t["family"], t["project"])] + "\n\n" + r["prompt"]) == t["gold"]
            # the swapped prompt under its own (other) rule has the twin's, i.e. the opposite, answer
            other = crit[(t["family"], 1 - t["project"])]
            assert cases.solve(other + "\n\n" + r["swapped"]) == 1 - t["gold"]
        else:
            assert cases.solve(r["prompt"]) == t["gold"]


def test_history_is_full_raw_feedback(primary):
    truth = {t["id"]: t for t in primary["truth"]}
    for r in primary["audit"]:
        t = truth[r["id"]]
        if t["kind"] == "unrelated":
            assert r["history"] == r["note"] == r["swapped"] == r["prompt"]
            continue
        mine = [x for x in primary["practice"] if x["family"] == t["family"] and x["project"] == t["project"]]
        assert cases.history_items(r["history"]) == [(x["prompt"], x["gold"]) for x in mine]
        assert r["history"].count("Correct answer:") == 8
        assert r["history"].endswith(r["prompt"]) and mine[0]["note"] in r["history"]
        assert r["note"] == mine[0]["note"] + "\n\n" + r["prompt"]


def test_unrelated_are_neutral_and_balanced(primary):
    truth = {t["id"]: t for t in primary["truth"]}
    un = [r for r in primary["audit"] if truth[r["id"]]["kind"] == "unrelated"]
    assert len(un) == 64
    for r in un:
        assert r["prompt"].startswith("Unrelated to any project")
        assert not re.search(r"Project [A-Z]", r["prompt"])
    assert Counter(truth[r["id"]]["gold"] for r in un) == {0: 32, 1: 32}
    assert len({r["prompt"] for r in un}) == 64


def test_domain_text_has_no_choice_words_and_distinct_clauses():
    for dom in cases._DOMAINS:
        text = " ".join([dom[0], *dom[1], *dom[2], dom[3][0], *dom[3][1]])
        assert not re.search(r"\b(north|east)\b", text, re.IGNORECASE)
        clauses = [*dom[1], *dom[2]]
        assert len(set(clauses)) == 4  # whole-clause matching, so "licensed" vs "unlicensed" is safe
    assert len(cases._DOMAINS) >= 36 and len(set(cases._NAMES)) >= 72


def test_solver_rejects_bad_inputs(primary):
    r = primary["practice"][0]
    with pytest.raises(ValueError):
        cases.solve(r["prompt"])  # no rule
    wrong = cases.rule_text("Nobody", "nothing")
    with pytest.raises(ValueError):
        cases.solve(wrong + "\n\n" + r["prompt"])


# ------------------------------------------------------------ negative fixtures


def _mutate(c, fn):
    c = copy.deepcopy(c)
    fn(c)
    with pytest.raises(ValueError):
        cases.validate(c)


def test_validation_catches_broken_cases(primary):
    _mutate(primary, lambda c: c["audit"][0].__setitem__("gold", 1))  # leaked answer
    _mutate(primary, lambda c: c["truth"][0].__setitem__("gold", 1 - c["truth"][0]["gold"]))
    _mutate(primary, lambda c: c["practice"][0].__setitem__("gold", 1 - c["practice"][0]["gold"]))
    _mutate(primary, lambda c: c["audit"].pop())
    _mutate(primary, lambda c: c["truth"][0].__setitem__("kind", "unrelated"))
    _mutate(primary, lambda c: c["truth"][0].__setitem__("id", 7))
    _mutate(primary, lambda c: c["practice"].reverse())

    def dup(c):
        c["audit"][0]["prompt"] = c["practice"][0]["prompt"]

    _mutate(primary, dup)

    def swapped_mismatch(c):
        t = next(i for i, r in enumerate(c["audit"]) if r["note"] != r["prompt"])
        c["audit"][t]["swapped"] += " "

    _mutate(primary, swapped_mismatch)

    def audit_equals_practice(c):
        # swap an audit's content with a practice conflict task of the same project, keeping the rule
        i = next(i for i, r in enumerate(c["audit"]) if r["note"] != r["prompt"])
        a = c["audit"][i]
        pr = next(r for r in c["practice"] if r["family"] == a["family"] and r["role"] == "conflict")
        name = re.match(r"Project (\S+):", a["prompt"]).group(1)
        a["prompt"] = pr["prompt"].replace(re.match(r"Project (\S+):", pr["prompt"]).group(1), name)

    _mutate(primary, audit_equals_practice)

    def unbalanced(c):
        for r in c["practice"][:8]:
            r["gold"] = 0

    _mutate(primary, unbalanced)

    def leak_word(c):
        c["audit"][0]["prompt"] += " the gold answer"

    _mutate(primary, leak_word)

    def history_drift(c):
        i = next(i for i, r in enumerate(c["audit"]) if r["note"] != r["prompt"])
        c["audit"][i]["history"] = c["audit"][i]["history"].replace("Correct answer: North", "Correct answer: East", 1)

    _mutate(primary, history_drift)


def test_validation_catches_non_opposite_twin(primary):
    c = copy.deepcopy(primary)
    t = next(t for t in c["truth"] if t["kind"] == "switch")
    t["gold"] = 1 - t["gold"]
    with pytest.raises(ValueError):
        cases.validate(c)
