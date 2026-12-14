"""Evidence-width stimuli, labels and views: synthetic CPU checks only. No model, no scored outcomes.

The oracle below is written independently of `cases.solve` and reads the frozen design (properties, priorities)
plus the rendered text, never the stored gold.
"""

import itertools
import re
from collections import Counter, defaultdict

import pytest

from lab.evidence_width import cases
from lab.evidence_width.cases import SIGNS, design, family, materials, solve, views
from lab.meaning.cases import SPLIT, TAGS

ALL = [f for fs in SPLIT.values() for f in fs]
GROUPS_PRACTICE = ("conflict0", "conflict1", "agree", "other")
SHAM = (0, 4, 5, 6)  # original clause order plus the three clause-order views
VIEWS = (0, 1, 2, 3)  # both listing orders x both option-to-label bindings


def decode(text):
    """Return (project name, question, {label: clauses}, listing order of labels)."""
    lines = text.split("\n")
    assert len(lines) == 4 and lines[3] == "Reply with North or East."
    m = re.fullmatch(r"Project (.+?): (.+)", lines[0])
    assert m
    body = {}
    order = []
    for line in lines[1:3]:
        label, rest = line.split(": ", 1)
        assert rest.endswith(".")
        body[label] = rest[:-1].split("; ")
        order.append(label)
    return m[1], m[2], body, order


def oracle(f, text):
    """Index (0 North, 1 East) of the correct option, from the design alone."""
    name, question, body, _ = decode(text)
    q, props, _, priority = design(f)
    assert name in priority
    if question == q:
        want = set(props[priority[name]][1])
    else:
        tag = re.fullmatch(r"Which entry carries the (\w+) tag\?", question)[1]
        want = {"tag " + tag}
    hits = [i for i, label in enumerate(("North", "East")) if want & set(body[label])]
    assert len(hits) == 1
    return hits[0]


def wording_of(f, text):
    """Which of the three wordings (0, 1, 2) every property clause in the prompt uses."""
    _, props, _, _ = design(f)
    _, _, body, _ = decode(text)
    found = set()
    for clauses in body.values():
        for clause in clauses:
            for prop in props:
                for w in range(3):
                    if clause in (prop[1][w], prop[2][w]):
                        found.add(w)
    return found


def position_of_gold(text, gold):
    return decode(text)[3].index(("North", "East")[gold])


@pytest.fixture(scope="module")
def fams():
    return {f: family(f) for f in ALL}


@pytest.fixture(scope="module")
def rows(fams):
    """Every practice and test row with its group, variant, project and gold."""
    out = []
    for practice, test, _, truth in fams.values():
        for i, r in enumerate(practice):
            out.append(
                {
                    **r,
                    "kind": "practice",
                    "phase": "AB"[i // 16],
                    "group": GROUPS_PRACTICE[(i % 16) // 4],
                    "variant": (i % 4) // 2,
                    "project": i % 2,
                }
            )
        by_id = {r["id"]: r for r in truth}
        assert set(by_id) == {r["id"] for r in test}
        for r in test:
            t = by_id[r["id"]]
            out.append(
                {**r, "kind": "test", "phase": "test", **{k: t[k] for k in ("group", "variant", "project", "gold")}}
            )
    return out


def test_counts_and_streams(fams):
    d = materials()
    audit = SPLIT["audit"]
    assert (len(d["practice"]), len(d["questions"]), len(d["context"]), len(d["truth"])) == (1024, 640, 640, 640)
    assert len(d["practice"]) == 32 * len(audit)
    groups = Counter(r["group"] for r in d["truth"])
    assert groups == {"novel0": 128, "novel1": 128, "familiar": 128, "agree": 128, "other": 128}
    novel = {(r["family"], r["group"], r["variant"]) for r in d["truth"] if r["group"].startswith("novel")}
    assert len(d["truth"]) // 5 * 2 == 256 and len(novel) == 128
    assert len({(f, g) for f, g, _ in novel}) == 64  # 64 novel conflict groups
    for split, size in {"calibration": 8, "smoke": 4}.items():
        assert len(d[split]["practice"]) == 32 * size and len(d[split]["questions"]) == 20 * size
    for f in ALL:
        practice, test, _, _ = fams[f]
        assert (len(practice), len(test)) == (32, 20)


def test_no_outcome_leak_in_inputs(fams):
    for practice, test, context, truth in fams.values():
        assert all("gold" not in r for r in test + context)
        assert {r["id"] for r in test} == {r["id"] for r in context} == {r["id"] for r in truth}
        assert all(set(r) == {"id", "family", "prompt"} for r in test)


def test_case_and_task_disjointness(fams, rows):
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) == 44 * 52
    prompts = [r["prompt"] for r in rows]
    assert len(set(prompts)) == len(prompts)
    seen = set()
    for r in rows:
        v = views(r["prompt"])
        assert not (set(v) & seen), "a view text is shared between cases"
        seen.update(v)
    subjects = [design(f)[0] for f in ALL]
    assert len(set(subjects)) == len(subjects)
    clauses = [x for f in ALL for prop in design(f)[1] for g in (1, 2) for x in prop[g]]
    assert len(clauses) == len(set(clauses)) == 44 * 12
    names = [n for f in ALL for n in design(f)[3]]
    assert len(names) == len(set(names)) == 88
    for f in ALL:
        practice, test, _, _ = fams[f]
        pt = {decode(r["prompt"])[1] for r in practice}
        tt = {decode(r["prompt"])[1] for r in test}
        # the same project question is reused across phases by design; explicit tag tasks never are
        tags_p = {m[1] for x in pt if (m := re.fullmatch(r"Which entry carries the (\w+) tag\?", x))}
        tags_t = {m[1] for x in tt if (m := re.fullmatch(r"Which entry carries the (\w+) tag\?", x))}
        assert tags_p and tags_t and not (tags_p & tags_t) and tags_p | tags_t <= set(TAGS)
        assert design(f)[0] in pt and design(f)[0] in tt
    # no practice prompt (text) is reused as a test prompt, in any family
    pp = {r["prompt"] for r in rows if r["kind"] == "practice"}
    assert not (pp & {r["prompt"] for r in rows if r["kind"] == "test"})
    # splits use different families, banks reused only with different subjects
    assert len(set(ALL)) == len(ALL) == 44


def test_practice_exposes_a_and_b_never_c(fams, rows):
    for f in ALL:
        a, b, c = design(f)[2]
        assert sorted((a, b, c)) == [0, 1, 2]
        pr = [r for r in rows if r["family"] == f and r["kind"] == "practice"]
        te = [r for r in rows if r["family"] == f and r["kind"] == "test"]
        w = Counter(tuple(wording_of(f, r["prompt"])) for r in pr)
        assert w == {(a,): 16, (b,): 16}
        assert Counter(r["phase"] for r in pr) == {"A": 16, "B": 16}
        # every practice phase has two conflict quartets, one agreement and one unrelated quartet
        for phase in "AB":
            assert Counter(r["group"] for r in pr if r["phase"] == phase) == {g: 4 for g in GROUPS_PRACTICE}
        # test: C everywhere except the single fresh A conflict
        for r in te:
            ws = wording_of(f, r["prompt"])
            assert ws == ({a} if r["group"] == "familiar" else {c}), (f, r["group"])
        assert Counter(r["group"] for r in te) == {g: 4 for g in ("novel0", "novel1", "familiar", "agree", "other")}


def test_names_and_project_wiring(fams, rows):
    for f in ALL:
        names = list(design(f)[3])
        priority = design(f)[3]
        assert len(names) == 2 and sorted(priority.values()) == [0, 1]
        assert not set(names) & {n for g in ALL if g != f for n in design(g)[3]}
        for r in rows:
            if r["family"] != f:
                continue
            name, _, body, _ = decode(r["prompt"])
            assert name == names[r["project"]]
            assert not any(name in c for cl in body.values() for c in cl)
            assert sorted(body) == ["East", "North"]
    # name -> project is not a priority shortcut: project index 0 carries each priority equally often
    for split, fs in SPLIT.items():
        first = Counter(next(iter(design(f)[3].values())) for f in fs)
        assert first == {0: len(fs) // 2, 1: len(fs) // 2}, split


def test_wrong_name_or_family_is_rejected(fams):
    f = 0
    prompt = fams[f][0][0]["prompt"]
    other = next(iter(design(1)[3]))
    with pytest.raises(Exception, match="wrong project"):
        solve(f, prompt.replace(next(iter(design(f)[3])), other))
    with pytest.raises(ValueError):  # another family's solver must not accept this prompt
        solve(1, prompt)


@pytest.mark.parametrize("family_id", [0, 5, 33, 41])
def test_solver_matches_independent_oracle_on_every_view(fams, family_id):
    practice, test, _, truth = fams[family_id]
    gold = {r["id"]: r["gold"] for r in truth}
    for r in practice + test:
        y = r.get("gold", gold.get(r["id"]))
        assert solve(family_id, r["prompt"]) == oracle(family_id, r["prompt"]) == y
        for t, s in zip(views(r["prompt"]), SIGNS, strict=True):
            assert solve(family_id, t) == oracle(family_id, t) == (y if s > 0 else 1 - y)


def test_every_row_and_view_validates(fams, rows):
    for r in rows:
        f = r["family"]
        assert solve(f, r["prompt"]) == oracle(f, r["prompt"]) == r["gold"]
        for t in views(r["prompt"]):
            assert solve(f, t) == oracle(f, t)


def test_option_swaps_listing_and_sign(rows):
    for r in rows:
        text = r["prompt"]
        _, _, body0, order0 = decode(text)
        vs = views(text)
        assert vs[0] == text and len(set(vs)) == 7
        for k, (flip, rev) in enumerate(itertools.product((0, 1), (0, 1))):
            _, _, body, order = decode(vs[k])
            # flip swaps which body sits under each label; rev only reverses the physical listing
            assert body == ({"North": body0["East"], "East": body0["North"]} if flip else body0), k
            assert order == (order0[::-1] if rev else order0), k
            assert SIGNS[k] == (-1 if flip else 1), k
        for k in (4, 5, 6):
            _, _, body, order = decode(vs[k])
            assert order == order0 and SIGNS[k] == 1
            assert all(sorted(body[x]) == sorted(body0[x]) and body[x] != body0[x] for x in body0)
    assert SIGNS == (1, 1, -1, -1, 1, 1, 1)


def test_sign_flips_gold_only_when_labels_swap(rows):
    for r in rows:
        for k, t in enumerate(views(r["prompt"])):
            y = oracle(r["family"], t)
            assert y == (r["gold"] if SIGNS[k] > 0 else 1 - r["gold"])
            # the physically listed correct option text is unchanged by a label swap
            _, _, body, _ = decode(t)
            _, _, body0, _ = decode(r["prompt"])
            assert body[("North", "East")[y]] == body0[("North", "East")[r["gold"]]] or k >= 4


def test_four_unique_layout_combinations(fams):
    smoke = [(design(f)[2], tuple(design(f)[3].values())) for f in SPLIT["smoke"]]
    assert len(smoke) == len(set(smoke)) == 4
    assert len({d[0] for d in smoke}) == 4  # four different wording orders (A, B, C assignments)
    # across the audit set all six orders and both orientations occur, evenly
    audit_perm = Counter(design(f)[2] for f in SPLIT["audit"])
    assert len(audit_perm) == 6 and max(audit_perm.values()) - min(audit_perm.values()) <= 1
    # wording of the first listed phase layout is also exercised: each of A, B, C appears in each role
    roles = Counter((i, p[i]) for f in SPLIT["audit"] for p in [design(f)[2]] for i in range(3))
    assert len(roles) == 9
    # within a family the four layout flags (first listed, flip, conflict order) are not constant
    for f in SPLIT["audit"]:
        firsts = {decode(r["prompt"])[3][0] for r in fams[f][0]}
        assert firsts == {"North", "East"}


def test_clause_order_control_is_equal_size_and_label_free(rows):
    for r in rows:
        vs = views(r["prompt"])
        real = [vs[k] for k in VIEWS]
        sham = [vs[k] for k in SHAM]
        assert len(real) == len(sham) == len(set(sham)) == len(set(real)) == 4
        assert sham[0] == real[0] == r["prompt"]
        _, _, body0, order0 = decode(r["prompt"])
        orders = set()
        for t in sham:
            _, _, body, order = decode(t)
            assert order == order0 and set(body) == set(body0)  # no listing or label swap
            for label in body:
                assert sorted(body[label]) == sorted(body0[label])
            orders.add(tuple(tuple(body[x]) for x in ("North", "East")))
        assert len(orders) == 4
        for label in body0:  # four unique clause orders inside each option
            assert len({decode(t)[2][label].__str__() for t in sham}) == 4
        assert {SIGNS[k] for k in SHAM} == {1}
        assert {tuple(decode(t)[2]["North"]) for t in real} != {tuple(decode(t)[2]["North"]) for t in sham}


def test_group_structure_and_label_agreement(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["family"], r["phase"], r["group"])].append(r)
    assert len(by) == 44 * 13
    for (f, phase, g), rs in by.items():
        assert len(rs) == 4
        q = {decode(r["prompt"])[1] for r in rs}
        assert len(q) == 1
        gold = {(r["variant"], r["project"]): r["gold"] for r in rs}
        assert set(gold) == {(0, 0), (0, 1), (1, 0), (1, 1)}
        for v in (0, 1):
            # both projects see one identical option listing under their own name
            bodies = {r["prompt"].split("\n", 1)[1] for r in rs if r["variant"] == v}
            assert len(bodies) == 1
            if g.startswith(("conflict", "novel", "familiar")):
                assert gold[(v, 0)] != gold[(v, 1)], (f, phase, g)  # opposed projects
            else:
                assert gold[(v, 0)] == gold[(v, 1)], (f, phase, g)
        # the other variant reverses every project's side and listing position
        for p in (0, 1):
            assert gold[(0, p)] != gold[(1, p)]
        texts = {r["variant"]: r["prompt"] for r in rs if r["project"] == 0}
        assert position_of_gold(texts[0], gold[(0, 0)]) != position_of_gold(texts[1], gold[(1, 0)])
        if g == "other":
            assert "carries the" in next(iter(q))
        else:
            assert design(f)[0] in q
        assert len({r["id"] for r in rs}) == 4


def test_position_and_project_shortcuts_fail_in_every_view(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["family"], r["phase"], r["group"])].append(r)
    for k in range(7):
        label_total = Counter()
        position_total = Counter()
        project_table = defaultdict(Counter)
        for (f, phase, g), rs in by.items():
            for r in rs:
                t = views(r["prompt"])[k]
                y = oracle(r["family"], t)
                pos = position_of_gold(t, y)
                label_total[y] += 1
                position_total[pos] += 1
                project_table[(f, g.rstrip("01"), r["project"])][y] += 1
        n = sum(label_total.values())
        # always-North, always-East, always-first and always-second listed each score exactly half
        assert label_total[0] == label_total[1] == position_total[0] == position_total[1] == n // 2, k
        for key, c in project_table.items():
            # a fixed table "project -> side" gets half of every project's decisions in each group type
            assert max(c.values()) <= sum(c.values()) // 2, (k, key)
    # per quartet and view, the two variants force opposite label and opposite position (consistency)
    for rs in by.values():
        for k in range(7):
            for p in (0, 1):
                ts = [views(r["prompt"])[k] for r in rs if r["project"] == p]
                ys = [oracle(rs[0]["family"], t) for t in ts]
                assert sorted(ys) == [0, 1]
                assert sorted(position_of_gold(t, y) for t, y in zip(ts, ys, strict=True)) == [0, 1]


def test_conflict_pair_has_no_project_constant_answer(rows):
    # In a conflict quartet, a rule that answers by project alone can fit at most one project per variant.
    by = defaultdict(list)
    for r in rows:
        if r["group"].startswith(("conflict", "novel", "familiar")):
            by[(r["family"], r["phase"], r["group"])].append(r)
    for rs in by.values():
        for rule in itertools.product((0, 1), repeat=2):  # project -> fixed side
            hits = sum(r["gold"] == rule[r["project"]] for r in rs)
            assert hits == 2, rule


def test_stimulus_validity(rows):
    for r in rows:
        f = r["family"]
        q, props, _, _ = design(f)
        _, question, body, _ = decode(r["prompt"])
        for clauses in body.values():
            assert len(clauses) == len(set(clauses)) == 3
            assert sum(c.startswith("tag ") for c in clauses) == 1
            for prop in props:  # exactly one clause of each property, from one polarity
                assert len({c for c in clauses if c in prop[1] + prop[2]}) == 1
        for prop in props:
            pos = [bool(set(body[x]) & set(prop[1])) for x in ("North", "East")]
            assert sum(pos) == 1  # the two options contrast on every property
        tags = [c for x in body.values() for c in x if c.startswith("tag ")]
        assert len(set(tags)) == 2
        if question != q:
            m = re.fullmatch(r"Which entry carries the (\w+) tag\?", question)
            assert m and "tag " + m[1] in tags


def test_solver_rejects_malformed_stimuli(fams):
    f = 0
    prompt = fams[f][0][0]["prompt"]
    _, question, body, _ = decode(prompt)
    lines = prompt.split("\n")

    def with_east(text):
        return "\n".join([lines[0], lines[1], f"East: {text}.", lines[3]])

    props = design(f)[1]
    with pytest.raises(Exception, match="missing or ambiguous property"):
        solve(f, with_east("; ".join(body["East"][:2] + body["North"][:1])))
    both = [props[0][1][0], props[0][2][0], "tag acorn"]
    with pytest.raises(Exception, match="missing or ambiguous property"):
        solve(f, with_east("; ".join(both)))
    with pytest.raises(Exception, match="unknown question"):
        solve(f, prompt.replace(question, "Which entry is nicest?"))
    with pytest.raises(Exception, match="nonunique"):
        absent = next(t for t in TAGS if f"tag {t}" not in prompt)
        solve(f, prompt.replace(question, f"Which entry carries the {absent} tag?"))
    with pytest.raises(ValueError, match="bad cue"):
        solve(f, prompt.replace("Reply with North or East.", "Reply with A or B."))


def test_contexts_do_not_change_questions_and_follow_the_project(fams):
    for f in SPLIT["audit"]:
        _, test, context, truth = fams[f]
        q = {r["id"]: r for r in test}
        t = {r["id"]: r for r in truth}
        names = list(design(f)[3])
        for c in context:
            r = q[c["id"]]
            assert c["note"].endswith(r["prompt"])
            if t[c["id"]]["group"] == "other":
                assert c["note"] == r["prompt"]
            else:
                project = t[c["id"]]["project"]
                props = design(f)[1]
                head = c["note"].split("\n\n", 1)[0]
                assert head.startswith(f"Verified convention for {names[project]}: choose the option ")
                phrase = head.removeprefix(
                    f"Verified convention for {names[project]}: choose the option "
                ).removesuffix(".")
                assert phrase in [p[0] for p in props]


def test_note_convention_matches_gold_on_conflicts(fams):
    """The privileged note names the project's own criterion; applying it with the oracle gives the stored gold."""
    for f in SPLIT["audit"]:
        _, _, context, truth = fams[f]
        t = {r["id"]: r for r in truth}
        _, props, _, priority = design(f)
        names = list(priority)
        for c in context:
            row = t[c["id"]]
            if row["group"] == "other":
                continue
            phrase = c["note"].split("choose the option ", 1)[1].split("\n\n", 1)[0].removesuffix(".")
            prop = next(p for p in props if p[0] == phrase)
            body = decode(c["note"].split("\n\n", 1)[1])[2]
            hit = [i for i, label in enumerate(("North", "East")) if set(body[label]) & set(prop[1])]
            assert len(hit) == 1 and hit[0] == row["gold"]
            assert priority[names[row["project"]]] == props.index(prop)


def test_tags_are_valid_and_unique_in_family(fams):
    for f in ALL:
        practice, test, _, _ = fams[f]
        tags = []
        for r in practice + test:
            _, _, body, _ = decode(r["prompt"])
            tags.extend(c for x in body.values() for c in x if c.startswith("tag "))
        assert {t.removeprefix("tag ") for t in tags} <= set(TAGS)
        assert cases.NAMES == list(dict.fromkeys(cases.NAMES))
