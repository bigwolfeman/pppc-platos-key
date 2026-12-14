"""Invented-input checks of the third-wording cases, proposal replay, gate choice and fast-matrix fit.

CPU only. Nothing here measures a model: scores are made up, the only network is a tiny random fixture.
"""

import itertools
import json
import random
from dataclasses import replace

import pytest
import torch

from lab.binding import bridge
from lab.meaning import cases, learner
from lab.voice_transfer.writer import Engine, frozen_hash

FAMILIES = [f for fs in cases.SPLIT.values() for f in fs]
CONFLICT = ("conflict0", "conflict1")


@pytest.fixture(scope="module")
def data():
    return cases.materials()


@pytest.fixture(scope="module")
def built():
    return {f: cases.family(f) for f in FAMILIES}


def inventories(f):
    """Independent view of the sealed dictionary: statement, A, B, C phrases of each property."""
    _, *props = cases.domain(f)
    a, b, c = cases.layout(f)[0]
    return props, a, b, c


def clauses(prompt):
    return [x for side in cases.parts(prompt)[1] for x in side]


def tag_of(prompt):
    return {x[4:] for x in clauses(prompt) if x[4:] in cases.TAGS and x.startswith("tag ")}


def semantic_gold(f, prompt):
    """Independent semantic key: which option holds the positive phrase of the project's property."""
    props, *_ = inventories(f)
    head, sides = cases.parts(prompt)
    name, question = head[len("Project ") :].split(": ", 1)
    project = cases.NAMES[2 * f : 2 * f + 2].index(name)
    if question.startswith("Which entry has"):
        tag = question.split()[4]
        return next(i for i, s in enumerate(sides) if "tag " + tag in s)
    prop = props[project ^ cases.layout(f)[1]]
    positive = set(prop[1])
    hits = [i for i, s in enumerate(sides) if positive & set(s)]
    assert len(hits) == 1
    return hits[0]


# ---------------------------------------------------------------- cases: sealed roles and isolation


def test_split_sizes_and_families_are_disjoint(data):
    assert [len(cases.SPLIT[k]) for k in ("audit", "calibration", "smoke")] == [32, 8, 4]
    assert sorted(FAMILIES) == list(range(44))
    banks = lambda fs: [f % 4 for f in fs]
    assert {b: banks(cases.SPLIT["audit"]).count(b) for b in range(4)} == dict.fromkeys(range(4), 8)
    assert {b: banks(cases.SPLIT["calibration"]).count(b) for b in range(4)} == dict.fromkeys(range(4), 2)
    assert {b: banks(cases.SPLIT["smoke"]).count(b) for b in range(4)} == dict.fromkeys(range(4), 1)
    assert [r["family"] for r in data["truth"]] == [f for f in cases.SPLIT["audit"] for _ in range(20)]
    for split in ("calibration", "smoke"):
        assert {r["family"] for r in data[split]["questions"]} == set(cases.SPLIT[split])
    # every family uses its own domain and own two project names
    domains = [json.dumps(cases.domain(f)) for f in FAMILIES]
    assert len(set(domains)) == 44 and len(set(cases.NAMES[:88])) == 88


def test_heldout_c_never_appears_in_wake_sham_or_menu(built):
    for f, (practice, tests, _context, _truth) in built.items():
        props, a, b, c = inventories(f)
        c_statements = [prop[k][c] for prop in props for k in (1, 2)]
        written = json.dumps([practice["wake"], practice["sham"], practice["menu"]])
        for phrase in c_statements:
            assert phrase not in written, (f, phrase)
        for z in practice["menu"][0]["entries"]:
            assert z["old"] in {prop[k][a] for prop in props for k in (1, 2)}
            assert set(z["options"]) <= {prop[k][b] for prop in props for k in (1, 2)}
        # the held-out prompts are fresh in the other direction too: C only (plus a tag) in the novel groups
        truth = {t["id"]: t for t in _truth}
        for q in tests:
            g = truth[q["id"]]["group"]
            used = {x for x in clauses(q["prompt"]) if not x.startswith("tag ")}
            if g in ("novel0", "novel1", "agree"):
                assert used <= set(c_statements) and len(used) == 4, (f, g)
            if g == "familiar":
                assert used <= {prop[k][a] for prop in props for k in (1, 2)}
            if g == "other":
                assert used and used <= {prop[k][x] for prop in props for k in (1, 2) for x in range(3)}


def test_proposal_prompts_hide_project_tests_and_c(built):
    for f, (practice, _tests, _ctx, _truth) in built.items():
        props, _a, _b, c = inventories(f)
        for text in learner.choices(practice):
            assert text.startswith("Choose the rewrite closest in meaning")
            assert not any(n in text for n in cases.NAMES[2 * f : 2 * f + 2])
            assert "Project " not in text and "Verified" not in text and "Which entry" not in text
            assert not any(t in text for t in cases.TAGS if f"tag {t}" in text)
            for prop in props:
                assert prop[1][c] not in text and prop[2][c] not in text and prop[0] not in text
        assert len(learner.choices(practice)) == 8
        # both listing orders for each entry, adjacent
        entries = practice["menu"][0]["entries"]
        got = learner.choices(practice)
        for i, z in enumerate(entries):
            first, second = got[2 * i : 2 * i + 2]
            assert first == cases.proposal(z["old"], z["options"]) and second == cases.proposal(
                z["old"], z["options"][::-1]
            )


def test_menu_entries_are_exactly_the_four_property_polarities(built):
    for f, (practice, *_rest) in built.items():
        props, a, b, _c = inventories(f)
        entries = practice["menu"][0]["entries"]
        assert len(entries) == 4 and practice["menu"][0]["family"] == f
        seen = set()
        for z in entries:
            owner = [(i, k) for i, p in enumerate(props) for k in (1, 2) if p[k][a] == z["old"]]
            assert len(owner) == 1
            i, k = owner[0]
            seen.add(owner[0])
            # intended candidate: same property and polarity in B; rival: same property, opposite polarity
            assert z["options"][z["check"]] == props[i][k][b]
            assert z["options"][1 - z["check"]] == props[i][3 - k][b]
        assert len(seen) == 4


def test_roles_have_no_cross_leak_and_fresh_incidentals(data, built):
    for practice, tests, context, truth in built.values():
        wake, sham = practice["wake"], practice["sham"]
        assert len(wake) == len(sham) == 12 and len(tests) == len(context) == len(truth) == 20
        for row in wake + sham:
            assert set(row) == {"id", "family", "prompt", "gold"}
            assert "Verified convention" not in row["prompt"]
        for row in tests:
            assert set(row) == {"id", "family", "prompt"}
        assert {tuple(sorted(c)) for c in context} == {("family", "id", "note")}
        assert {x["id"] for x in tests} == {x["id"] for x in context} == {x["id"] for x in truth}
        # fresh incidental tags: wake, sham and every test group use different tags
        wake_tags = set().union(*(tag_of(r["prompt"]) for r in wake))
        sham_tags = set().union(*(tag_of(r["prompt"]) for r in sham))
        test_tags = [tag_of(r["prompt"]) for r in tests]
        assert wake_tags.isdisjoint(sham_tags)
        assert all(t.isdisjoint(wake_tags | sham_tags) for t in test_tags)
        # same logical facts and labels, new surface
        assert [r["gold"] for r in wake] == [r["gold"] for r in sham]
        assert all(w["prompt"] != s["prompt"] for w, s in zip(wake, sham, strict=True))
        assert {w["id"] for w in wake}.isdisjoint({s["id"] for s in sham})
        for note, row in zip(sorted(context, key=lambda r: r["id"]), sorted(tests, key=lambda r: r["id"]), strict=True):
            kind = next(t["group"] for t in truth if t["id"] == row["id"])
            if kind == "other":
                assert note["note"] == row["prompt"]
            else:
                head, body = note["note"].split("\n\n", 1)
                assert body == row["prompt"] and head.startswith("Verified convention for ")
    # roles never share a prompt, id or family across audit, calibration and smoke
    sets = {
        "audit": data["practice"]["wake"] + data["practice"]["sham"] + data["questions"],
        "calibration": data["calibration"]["practice"]["wake"]
        + data["calibration"]["practice"]["sham"]
        + data["calibration"]["questions"],
        "smoke": data["smoke"]["practice"]["wake"] + data["smoke"]["practice"]["sham"] + data["smoke"]["questions"],
    }
    for left, right in itertools.combinations(sets, 2):
        assert {r["family"] for r in sets[left]}.isdisjoint({r["family"] for r in sets[right]})
        assert {r["id"] for r in sets[left]}.isdisjoint({r["id"] for r in sets[right]})
        assert {r["prompt"] for r in sets[left]}.isdisjoint({r["prompt"] for r in sets[right]})
    # no phrase is shared between families
    allphrases = [x for f in FAMILIES for p in cases.domain(f)[1:] for k in (1, 2) for x in p[k]]
    assert len(allphrases) == len(set(allphrases)) == 528


def test_gold_labels_match_independent_semantic_key_and_controls(built):
    for f, (practice, tests, _ctx, truth) in built.items():
        for row in practice["wake"] + practice["sham"]:
            assert row["gold"] == semantic_gold(f, row["prompt"]) == cases.solve(f, row["prompt"])
        gold = {t["id"]: t["gold"] for t in truth}
        for row in tests:
            assert gold[row["id"]] == semantic_gold(f, row["prompt"])
        # wake: conflict0, conflict1, agree; each quartet answers East twice and North twice
        for g in range(3):
            quartet = practice["wake"][4 * g : 4 * g + 4]
            assert sum(r["gold"] for r in quartet) == 2
            names = [r["prompt"].split(":", 1)[0] for r in quartet]
            body = [r["prompt"].split("\n", 1)[1] for r in quartet]
            assert names[0] != names[1] and body[0] == body[1] and body[2] == body[3]
            assert (quartet[0]["gold"] != quartet[1]["gold"]) == (g < 2)  # conflict twins differ, agreement equal
            assert (quartet[2]["gold"] != quartet[3]["gold"]) == (g < 2)
            assert quartet[0]["gold"] != quartet[2]["gold"] and quartet[1]["gold"] != quartet[3]["gold"] or g == 2
        by_group = {}
        for t in truth:
            by_group.setdefault(t["group"], {})[(t["variant"], t["project"])] = t["gold"]
        assert set(by_group) == set(cases.TEST)
        for group, cell in by_group.items():
            assert len(cell) == 4 and sum(cell.values()) == 2, (f, group)
            same_prompt_twin = cell[(0, 0)] == cell[(0, 1)]
            assert same_prompt_twin == (group in ("agree", "other"))  # unrelated and agreement controls
            assert cell[(1, 0)] == 1 - cell[(0, 0)] and cell[(1, 1)] == 1 - cell[(0, 1)]
    # unrelated control: the answer follows the named tag and not the project; same layout and branch remain
    for f in FAMILIES[:8]:
        _, tests, _, truth = built[f]
        text = {x["id"]: x["prompt"] for x in tests}
        others = [t for t in truth if t["group"] == "other"]
        for t in others:
            assert "Which entry has the" in text[t["id"]]
        for v in (0, 1):
            pair = [t for t in others if t["variant"] == v]
            assert pair[0]["gold"] == pair[1]["gold"]
            assert text[pair[0]["id"]].split(": ", 1)[1] == text[pair[1]["id"]].split(": ", 1)[1]


def test_audit_labels_balance_and_two_layouts_share_properties(built):
    for f in FAMILIES:
        _p, _t, _c, truth = built[f]
        total = [t["gold"] for t in truth]
        assert sum(total) == 10 and len(total) == 20
    for f in FAMILIES:
        props, _a, _b, c = inventories(f)
        _p, tests, _ctx, truth = built[f]
        ids = {t["id"]: t["group"] for t in truth}
        used = {"novel0": set(), "novel1": set()}
        for q in tests:
            g = ids[q["id"]]
            if g in used:
                used[g] |= {x for x in clauses(q["prompt"]) if not x.startswith("tag ")}
        assert used["novel0"] == used["novel1"] == {prop[k][c] for prop in props for k in (1, 2)}
        prompts = {g: [q["prompt"] for q in tests if ids[q["id"]] == g] for g in used}
        assert not set(prompts["novel0"]) & set(prompts["novel1"])


# ---------------------------------------------------------------- blind verifier and template equivalence


def test_verifier_accepts_every_family_and_rejects_corruption(built):
    for f, (practice, tests, context, truth) in built.items():
        cases.verify_family(f, practice, tests, context, truth)
    f = 0
    practice, tests, context, truth = built[f]

    def broken(mutate):
        p = json.loads(json.dumps(practice))
        t = json.loads(json.dumps(tests))
        c = json.loads(json.dumps(context))
        y = json.loads(json.dumps(truth))
        mutate(p, t, c, y)
        with pytest.raises(ValueError):
            cases.verify_family(f, p, t, c, y)

    props, a, b, c3 = inventories(f)
    broken(lambda p, t, c, y: p["menu"][0]["entries"][0].update(check=1 - p["menu"][0]["entries"][0]["check"]))
    broken(lambda p, t, c, y: p["menu"][0]["entries"][0].update(options=[props[0][1][c3], props[0][2][c3]]))
    broken(lambda p, t, c, y: p["sham"][0].update(gold=1 - p["sham"][0]["gold"]))
    broken(lambda p, t, c, y: p["wake"][0].update(gold=1 - p["wake"][0]["gold"]))
    broken(lambda p, t, c, y: y[0].update(gold=1 - y[0]["gold"]))
    broken(lambda p, t, c, y: p["menu"][0]["entries"].pop())
    broken(lambda p, t, c, y: c[0].update(note="Verified convention.\n\nnot the question"))
    # a rival that leaves the property (either polarity of the other property) is not a same-property opposite
    entry = practice["menu"][0]["entries"][0]
    owner = next(i for i, prop in enumerate(props) for k in (1, 2) if prop[k][a] == entry["old"])
    for k in (1, 2):
        rival = props[1 - owner][k][b]
        broken(
            lambda p, t, c, y, rival=rival: p["menu"][0]["entries"][0]["options"].__setitem__(1 - entry["check"], rival)
        )
    # an entry whose intended candidate is the rival (wrong polarity) is not the verified meaning either
    broken(lambda p, t, c, y: p["menu"][0]["entries"][0].update(options=entry["options"][::-1]))


def test_every_template_substitution_preserves_the_answer(built):
    for f, (practice, *_rest) in built.items():
        entries = practice["menu"][0]["entries"]
        for mask in itertools.product((0, 1), repeat=4):
            mapping = {z["old"]: z["options"][z["check"]] for z, on in zip(entries, mask, strict=True) if on}
            for row in practice["sham"][::3] if f % 2 else practice["sham"]:
                new = cases.substitute(row["prompt"], mapping)
                assert cases.solve(f, new) == semantic_gold(f, new) == row["gold"]
                # every replaced clause appears; nothing else changes (including tag, order and listing side)
                old_sides = cases.parts(row["prompt"])[1]
                new_sides = cases.parts(new)[1]
                assert new_sides == [[mapping.get(x, x) for x in side] for side in old_sides]
                assert new.splitlines()[1][:4] == row["prompt"].splitlines()[1][:4]
        assert cases.substitute(practice["sham"][0]["prompt"], {}) == practice["sham"][0]["prompt"]


def test_order_swaps_and_rendered_solver_agree(built):
    rng = random.Random(7)
    for f, (practice, tests, _ctx, _truth) in built.items():
        for row in (practice["wake"] + practice["sham"] + tests)[::5]:
            head, sides = cases.parts(row["prompt"])
            name, question = head[len("Project ") :].split(": ", 1)
            expected = semantic_gold(f, row["prompt"])
            for first in (0, 1):
                text = cases.render(name, question, sides, first)
                assert cases.parts(text) == (head, sides) and cases.solve(f, text) == expected
            shuffled = [rng.sample(s, 3) for s in sides]
            assert cases.solve(f, cases.render(name, question, shuffled, 0)) == expected
            # exchanging the labels attached to the two option bodies exchanges the answer
            assert cases.solve(f, cases.render(name, question, sides[::-1], 1)) == 1 - expected
            # a different project name asks for the other property or the same tag question
            other = cases.NAMES[2 * f : 2 * f + 2]
            twin = other[1 - other.index(name)]
            renamed = cases.render(twin, question, sides, 0)
            assert cases.solve(f, renamed) == semantic_gold(f, renamed)


def test_solver_rejects_ambiguous_or_foreign_rows(built):
    practice, *_ = built[0]
    prompt = practice["wake"][0]["prompt"]
    head, sides = cases.parts(prompt)
    name, question = head[len("Project ") :].split(": ", 1)
    with pytest.raises(ValueError):
        cases.parts(prompt.replace("Reply with North or East.", "Reply."))
    dup = [[sides[0][0], sides[0][0], sides[0][1]], sides[1]]
    with pytest.raises(ValueError):
        cases.parts(cases.render(name, question, dup, 0))
    with pytest.raises(ValueError):  # both options hold a positive phrase -> not unique
        cases.solve(0, cases.render(name, question, [sides[0], sides[0]], 0))


# ---------------------------------------------------------------- proposal replay: accepted, rejected and mixed


def margin_score(value):
    return {"logits": [0.0, float(value)]}


def view_scores(entries, statuses):
    """Invented proposal scores, two listing views per entry (second view has the answer labels exchanged)."""
    out = []
    for z, status in zip(entries, statuses, strict=True):
        good = 1.0 if z["check"] == 1 else -1.0  # first-view margin that picks the intended candidate
        a, b = {
            "accepted": (good, -good),
            "opposite": (-good, good),  # stable but picks the rival
            "unstable": (good, good),  # position bias: both views choose the same label
            "tie": (0.0, 0.0),
            "tie_view": (good, 0.0),
        }[status]
        out += [margin_score(a), margin_score(b)]
    return out


@pytest.fixture(scope="module")
def pair_practice(built):
    out = {"wake": [], "sham": [], "menu": []}
    for f in (32, 33):
        for key in out:
            out[key] += built[f][0][key]
    return out


def expected_rows(rows, mapping_by_family):
    return [
        [[mapping_by_family[r["family"]].get(x, x) for x in side] for side in cases.parts(r["prompt"])[1]] for r in rows
    ]


def test_replay_accepts_only_stable_correct_views(pair_practice):
    entries = [g["entries"] for g in pair_practice["menu"]]
    scores = view_scores(entries[0], ["accepted"] * 4) + view_scores(entries[1], ["accepted"] * 4)
    rows, log = learner.replay(pair_practice, scores)
    assert set(rows) == {"wake", "sham", "rewrite", "oracle"} and len(log) == 8
    assert {z["status"] for z in log} == {"accepted"}
    verified = {g["family"]: {z["old"]: z["options"][z["check"]] for z in g["entries"]} for g in pair_practice["menu"]}
    assert [cases.parts(r["prompt"])[1] for r in rows["rewrite"]] == expected_rows(pair_practice["sham"], verified)
    assert rows["rewrite"] == rows["oracle"] != rows["sham"]
    assert rows["wake"] is pair_practice["wake"] and rows["sham"] is pair_practice["sham"]
    for new, old in zip(rows["rewrite"], pair_practice["sham"], strict=True):
        assert (new["id"], new["family"], new["gold"]) == (old["id"], old["family"], old["gold"])
        assert cases.solve(new["family"], new["prompt"]) == new["gold"]


@pytest.mark.parametrize("status", ["opposite", "unstable", "tie", "tie_view"])
def test_replay_falls_back_to_a_when_every_proposal_is_rejected(pair_practice, status):
    entries = [g["entries"] for g in pair_practice["menu"]]
    scores = view_scores(entries[0], [status] * 4) + view_scores(entries[1], [status] * 4)
    rows, log = learner.replay(pair_practice, scores)
    assert rows["rewrite"] == pair_practice["sham"]  # the sham-equivalent: no edit survives
    assert rows["rewrite"] != rows["oracle"]  # but the verified B is still available to the oracle
    assert [z["status"] for z in log] == [("opposite" if status == "opposite" else "unstable")] * 8
    assert len(log) == 8 and {z["family"] for z in log} == {32, 33}  # failed proposals are retained
    verified = {g["family"]: {z["old"]: z["options"][z["check"]] for z in g["entries"]} for g in pair_practice["menu"]}
    assert [cases.parts(r["prompt"])[1] for r in rows["oracle"]] == expected_rows(pair_practice["sham"], verified)


def test_replay_mixed_proposals_apply_only_the_accepted_subset(pair_practice):
    entries = [g["entries"] for g in pair_practice["menu"]]
    first = ["accepted", "opposite", "accepted", "unstable"]
    second = ["tie", "accepted", "tie_view", "accepted"]
    rows, log = learner.replay(pair_practice, view_scores(entries[0], first) + view_scores(entries[1], second))
    kept = {}
    for g, statuses in zip(pair_practice["menu"], (first, second), strict=True):
        kept[g["family"]] = {
            z["old"]: z["options"][z["check"]] for z, s in zip(g["entries"], statuses, strict=True) if s == "accepted"
        }
    assert [z["status"] for z in log] == [
        "accepted", "opposite", "accepted", "unstable", "unstable", "accepted", "unstable", "accepted",
    ]  # fmt: skip
    assert [z["source"] for z in log] == [z["old"] for g in pair_practice["menu"] for z in g["entries"]]
    assert [cases.parts(r["prompt"])[1] for r in rows["rewrite"]] == expected_rows(pair_practice["sham"], kept)
    assert rows["sham"] != rows["rewrite"] != rows["oracle"]
    # the sham drops all edits: it still holds the original A phrases
    assert rows["sham"] == pair_practice["sham"] and rows["wake"] == pair_practice["wake"]
    for new in rows["rewrite"]:
        assert cases.solve(new["family"], new["prompt"]) == new["gold"]
    # views are logged as the raw margins
    assert log[0]["views"] == [
        view_scores(entries[0], first)[0]["logits"][1],
        view_scores(entries[0], first)[1]["logits"][1],
    ]


def test_replay_requires_all_proposal_scores_and_keeps_c_out_of_writes(pair_practice, built):
    with pytest.raises(ValueError):
        learner.replay(pair_practice, [margin_score(1)] * 15)
    entries = [g["entries"] for g in pair_practice["menu"]]
    scores = view_scores(entries[0], ["accepted"] * 4) + view_scores(entries[1], ["accepted"] * 4)
    rows, _ = learner.replay(pair_practice, scores)
    for f in (32, 33):
        _props, _a, _b, c = inventories(f)
        statements = {x for prop in _props for k in (1, 2) for x in [prop[k][c]]}
        text = json.dumps([r["prompt"] for key in ("rewrite", "oracle") for r in rows[key] if r["family"] == f])
        assert not any(s in text for s in statements)


# ---------------------------------------------------------------- gate choice on invented scores


def gate_rows(items):
    outputs, truth = [], []
    for i, (m, r, y) in enumerate(items):
        outputs.append({"id": f"x{i}", "scores": {"native": {"logits": [0.0, m]}}, "ideal": {"rewrite": r}})
        truth.append({"id": f"x{i}", "gold": y})
    return outputs, truth


def reference_gate(items):
    """Plain-Python grid search with the written tie order: correct, fewer changes, smaller gains, lower, upper, cutoff."""
    best = None
    for t in [-1.0, *sorted({abs(m) for m, _, _ in items})]:
        for low in (0, 1, 2, 4):
            for high in (0, 1, 2, 4):
                right = changed = 0
                for m, r, y in items:
                    z = m + (low if abs(m) <= t else high) * r
                    right += int((z > 0) == bool(y))
                    changed += int((z > 0) != (m > 0))
                merit = (-right, changed, low + high, low, high, t)
                if best is None or merit < best:
                    best = merit
    return {"threshold": best[-1], "low": best[3], "high": best[4]}


def test_gate_keeps_native_when_nothing_is_gained():
    items = [(2.0, -1.0, 1), (-1.5, 3.0, 0), (0.5, 0.0, 1), (-0.25, -1.0, 0)]
    assert learner.choose_gate(*gate_rows(items)) == {"threshold": -1.0, "low": 0, "high": 0}


def test_gate_cutoff_is_inclusive_and_prefers_smallest_gain_and_cutoff():
    items = [
        (3.0, -4.0, 1),  # large, right, and a gain would break it
        (-2.0, 3.0, 0),  # larger than the cutoff, right, and a gain would break it
        (-0.5, 1.0, 1),  # low-margin native error fixable by gain 1 (exactly at the cutoff)
        (0.5, -1.0, 0),  # same on the other side
    ]
    assert learner.choose_gate(*gate_rows(items)) == {"threshold": 0.5, "low": 1, "high": 0}


def test_gate_can_choose_an_unsplit_policy_and_uses_larger_gain_only_when_needed():
    items = [(-0.5, 1.0, 1), (2.0, -3.0, 0), (1.0, 0.0, 1)]
    # one gain of 1 fixes both errors everywhere: no cutoff (-1) and zero lower gain
    assert learner.choose_gate(*gate_rows(items)) == {"threshold": -1.0, "low": 0, "high": 1}
    needs_four = [(-0.5, 0.25, 1), (0.25, -0.5, 0), (3.0, 0.0, 1)]
    assert learner.choose_gate(*gate_rows(needs_four)) == reference_gate(needs_four)
    assert (
        learner.choose_gate(*gate_rows(needs_four))["low"] == 4
        or learner.choose_gate(*gate_rows(needs_four))["high"] == 4
    )


def test_gate_matches_independent_grid_search_on_random_scores():
    rng = random.Random(3)
    for _ in range(25):
        n = rng.randrange(4, 30)
        items = [(rng.randrange(-16, 17) / 4, rng.randrange(-8, 9) / 4, rng.randrange(2)) for _ in range(n)]
        got = learner.choose_gate(*gate_rows(items))
        assert got == reference_gate(items), items
        # reported policy really attains the reference accuracy at the stated cutoff
        right = sum(
            ((m + (got["low"] if abs(m) <= got["threshold"] else got["high"]) * r) > 0) == bool(y) for m, r, y in items
        )
        native = sum((m > 0) == bool(y) for m, _, y in items)
        assert right >= native


def test_gate_requires_exactly_the_calibration_ids():
    outputs, truth = gate_rows([(1.0, 0.0, 1), (-1.0, 0.0, 0)])
    with pytest.raises(ValueError):
        learner.choose_gate(outputs[:1], truth)
    with pytest.raises(ValueError):
        learner.choose_gate(outputs + outputs[:1], truth)
    with pytest.raises(ValueError):
        learner.choose_gate([{**outputs[0], "id": "other"}, outputs[1]], truth)


# ---------------------------------------------------------------- fit_one against direct gradients


D = 16


def tiny_features(streams=3, items=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = {
        "c": torch.randn(streams, items, 2, D, generator=g),
        "e": torch.randn(streams, items, 2, D, generator=g),
        "m": torch.randn(streams, items, 2, generator=g),
    }
    y = torch.randint(0, 2, (streams, items, 2), generator=g)
    params = {
        "C": torch.randn(32, D, generator=g) / D**0.5,
        "E": torch.randn(32, D, generator=g) / D**0.5,
        "mu": torch.randn(D, generator=g) * 0.1,
    }
    return f, y, params


def hand_fit(f, y, p, steps=8, lr=16.0):
    """Float64 re-derivation: M <- M - lr * dL/dM with the closed-form gradient of mean binary cross entropy."""
    f = {k: v.double() for k, v in f.items()}
    p = {k: v.double() for k, v in p.items()}
    pc = torch.nn.functional.normalize((f["c"] - p["mu"]) @ p["C"].T, dim=-1)
    pe = torch.nn.functional.normalize(f["e"] @ p["E"].T, dim=-1)
    n = f["m"].shape[1] * 2
    mats = torch.zeros(f["m"].shape[0], 32, 32, dtype=torch.float64)
    curve = []

    def losses(mat):
        z = f["m"] + torch.einsum("snpi,sij,snpj->snp", pe, mat, pc)
        t = y.double()
        per = torch.clamp(z, min=0) - z * t + torch.log1p(torch.exp(-z.abs()))
        return per.mean((1, 2)), z

    for _ in range(steps + 1):
        loss, z = losses(mats)
        curve.append(loss.tolist())
        if len(curve) == steps + 1:
            break
        coef = (torch.sigmoid(z) - y.double()) / n  # dL/dz
        grad = torch.einsum("snp,snpi,snpj->sij", coef, pe, pc)
        mats = mats - lr * grad
    return mats, curve


def test_fit_one_matches_direct_gradient_steps():
    f, y, p = tiny_features()
    mats, curve = learner.fit_one(f, y, p)
    want, want_curve = hand_fit(f, y, p)
    assert mats.shape == (3, 32, 32) and len(curve) == 9
    assert torch.allclose(mats.double(), want, atol=2e-4, rtol=1e-3)
    assert torch.allclose(torch.tensor(curve), torch.tensor(want_curve), atol=1e-4)
    # exactly eight updates: seven or nine would land elsewhere
    seven, _ = hand_fit(f, y, p, steps=7)
    nine, _ = hand_fit(f, y, p, steps=9)
    assert not torch.allclose(mats.double(), seven, atol=1e-3) and not torch.allclose(mats.double(), nine, atol=1e-3)
    assert torch.allclose(
        torch.tensor(curve[0]),
        torch.nn.functional.binary_cross_entropy_with_logits(f["m"], y.float(), reduction="none").mean((1, 2)),
    )
    assert float(mats.abs().max()) > 0


def test_fit_one_decreases_loss_on_learnable_labels_and_flip_changes_the_matrix():
    f, _, p = tiny_features(seed=2)
    f["m"] = torch.zeros_like(f["m"])
    target = torch.randn(3, 32, 32)
    pc = torch.nn.functional.normalize((f["c"] - p["mu"]) @ p["C"].T, dim=-1)
    pe = torch.nn.functional.normalize(f["e"] @ p["E"].T, dim=-1)
    y = (torch.einsum("snpi,sij,snpj->snp", pe, target, pc) > 0).long()
    mats, curve = learner.fit_one(f, y, p)
    path = torch.tensor(curve)
    assert torch.allclose(path[0], torch.full((3,), 0.6931472), atol=1e-6)
    assert (path[-1] < path[0] - 0.01).all() and (path[1:] <= path[:-1] + 1e-6).all()
    # exchanging the two project outcomes inside conflict twins (the swapped arm) points the other way
    flipped, _ = learner.fit_one(f, y.flip(-1), p)
    conflict = y[..., 0] != y[..., 1]
    assert conflict.any() and not torch.allclose(flipped, mats, atol=1e-3)
    assert torch.equal(y.flip(-1)[~conflict], y[~conflict])


def test_fit_one_has_no_coupling_between_streams_or_projects():
    f, y, p = tiny_features(streams=3, seed=4)
    base, curve = learner.fit_one(f, y, p)
    g, y2 = {k: v.clone() for k, v in f.items()}, y.clone()
    for value in g.values():
        value[1] = torch.randn_like(value[1])
    y2[1] = 1 - y2[1]
    again, curve2 = learner.fit_one(g, y2, p)
    for s in (0, 2):
        assert torch.allclose(again[s], base[s], atol=1e-6)
        assert [row[s] for row in curve2] == pytest.approx([row[s] for row in curve], abs=1e-6)
    assert not torch.allclose(again[1], base[1], atol=1e-3)
    # reordering streams only reorders the answers
    order = torch.tensor([2, 0, 1])
    permuted, _ = learner.fit_one({k: v[order] for k, v in f.items()}, y[order], p)
    assert torch.allclose(permuted, base[order], atol=1e-6)
    # one matrix serves both projects: renaming the project slots changes nothing
    slots, _ = learner.fit_one({k: (v.flip(2) if v.ndim > 2 else v) for k, v in f.items()}, y.flip(2), p)
    assert torch.allclose(slots, base, atol=1e-5)


def test_fit_one_gradients_stay_off_the_host_and_inputs():
    host = torch.nn.Linear(D, D)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3, 12, 2, D, generator=g)
    f = {"c": host(x), "e": host(x.flip(-1)), "m": host(x).sum(-1)}
    y = torch.randint(0, 2, (3, 12, 2), generator=g)
    p = {k: v.clone().requires_grad_(True) for k, v in tiny_features()[2].items()}
    mats, curve = learner.fit_one(f, y, p)
    assert not mats.requires_grad and mats.grad_fn is None
    assert all(q.grad is None for q in host.parameters()) and all(q.grad is None for q in p.values())
    assert all(isinstance(v, float) for row in curve for v in row) and torch.is_grad_enabled()
    assert torch.isfinite(mats).all()
    with pytest.raises(ValueError):  # non-finite activations are rejected, not fitted
        bad = {**f, "m": f["m"].detach() * float("inf")}
        learner.fit_one(bad, y, p)


# ---------------------------------------------------------------- the tiny model end to end (random weights)


@pytest.mark.parametrize("model", ["hybrid", "dense"])
def test_writer_on_a_tiny_random_host_freezes_the_parent(request, pair_practice, model):
    host = replace(request.getfixturevalue(model), revision="tiny")
    e = Engine(host, True)
    before = frozen_hash(host)
    params = bridge.initialize({"c": torch.randn(2, 6, 2, host.d_model)})
    mats, info = learner.writer(e, pair_practice, params)
    assert tuple(mats) == learner.KEYS
    assert all(m.shape == (2, 32, 32) and torch.isfinite(m).all() and not m.requires_grad for m in mats.values())
    assert all(len(info["losses"][k]) == 9 for k in learner.KEYS)
    assert len(info["log"]) == 8 and len(info["proposals"]) == 16
    # at zero matrix the loss is the shared parent loss: lenses and rewrite begin identically
    first = {k: info["losses"][k][0] for k in learner.KEYS}
    assert first["rewrite"] == first["meaning"] == first["literal"]
    assert frozen_hash(host) == before
    assert all(q.grad is None for q in host.model.parameters())
    assert set(info["native"]) == {"wake", "sham", "rewrite", "oracle"}
    assert all(len(v) == 24 for v in info["native"].values())


def test_reader_rejects_rows_that_carry_labels_or_notes():
    row = {"id": "a", "family": 0, "prompt": "x"}
    for extra in ("gold", "note", "variant", "group"):
        with pytest.raises(ValueError, match="reader leak"):
            learner.reader(None, [{**row, extra: 1}], {}, {}, {})
    with pytest.raises(ValueError, match="reader leak"):
        learner.reader(None, [{"id": "a", "prompt": "x"}], {}, {}, {})
