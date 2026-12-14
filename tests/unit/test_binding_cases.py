"""Binding cases: counts, quartets, twins, balance, leakage, disjointness, solver, negative fixtures."""

import copy
import json
import re
from collections import Counter, defaultdict

import pytest

from lab.binding import cases
from lab.voice_transfer import cases as old_cases

SPLITS = ("audit", "warm", "smoke")
FAMILIES = {"audit": 32, "warm": 16, "smoke": 4}


@pytest.fixture(scope="module")
def built():
    return {s: cases.build(s) for s in SPLITS}


@pytest.fixture(scope="module")
def audit(built):
    return built["audit"]


def _quartets(rows):
    out = defaultdict(list)
    for r in rows:
        out[(r["family"], r["phase"], r["kind"], r["group"])].append(r)
    return out


def test_tables_are_clean():
    assert cases.data_problems() == []
    assert len(cases._DOMAINS) == 52
    assert len(cases._NAMES) >= 104


def test_counts_schema_and_json(built):
    for split, rows in built.items():
        n = FAMILIES[split]
        assert len(rows) == 28 * n
        assert {r["family"] for r in rows} == set(cases.SPLITS[split])
        json.dumps(rows)
        for r in rows:
            assert tuple(sorted(r)) == tuple(sorted(cases.ROW_KEYS))
            assert type(r["gold"]) is int and r["gold"] in (0, 1)
            assert r["project"] in (0, 1) and r["variant"] in (0, 1)
            assert r["phase"] in ("practice", "test") and r["kind"] in ("conflict", "agree", "unrelated")
        per = Counter((r["family"], r["phase"]) for r in rows)
        assert set(per.values()) == {12, 16} and len(per) == 2 * n
        kinds = Counter((r["phase"], r["kind"], r["group"]) for r in rows)
        assert kinds == {
            ("practice", "conflict", 0): 4 * n,
            ("practice", "conflict", 1): 4 * n,
            ("practice", "agree", 0): 4 * n,
            ("test", "conflict", 0): 4 * n,
            ("test", "conflict", 1): 4 * n,
            ("test", "agree", 0): 4 * n,
            ("test", "unrelated", 0): 4 * n,
        }


def test_validate_passes_and_reports(built):
    for split, rows in built.items():
        rep = cases.validate(rows, split)
        assert rep["gates"] == "passed" and rep["rows"] == 28 * FAMILIES[split]
        assert rep["near_ambiguities"]["family_property_pairs_shared_by_practice_and_test"] > 0
    assert cases.validate(built["audit"], "audit")["near_ambiguities"]["family_practice_bodies_total"] == 12 * 32


def test_deterministic_and_unknown_split(built):
    assert cases.build("smoke") == built["smoke"]
    assert cases.design("audit") == cases.design("audit")
    with pytest.raises(ValueError):
        cases.build("train")
    with pytest.raises(cases.CaseGateError):
        cases.validate(built["smoke"], "train")


def test_splits_are_disjoint_and_use_52_domains_and_104_names(built):
    ids = [r["id"] for rows in built.values() for r in rows]
    assert len(set(ids)) == len(ids) == 28 * 52
    assert all(re.fullmatch(r"[0-9a-f]{16}", i) for i in ids)
    d = {s: cases.design(s) for s in SPLITS}
    doms = [v["domain_index"] for s in SPLITS for v in d[s].values()]
    names = [n for s in SPLITS for v in d[s].values() for n in v["names"]]
    assert len(set(doms)) == 52 and len(set(names)) == 104
    assert len({f for s in SPLITS for f in d[s]}) == 52


def test_no_copy_from_voice_transfer():
    old_questions = {d[0] for d in old_cases._DOMAINS}
    old_text = set()
    for d in old_cases._DOMAINS:
        old_text |= {d[0], *d[1], *d[2], d[3][0], *d[3][1]}
    new_text = set()
    for d in cases._DOMAINS:
        new_text |= {d[0], d[3][0], *d[3][1]}
        for crit, good, bad in (d[1], d[2]):
            new_text |= {crit, *good, *bad}
    assert not {d[0] for d in cases._DOMAINS} & old_questions
    assert not {n.lower() for n in cases._NAMES} & {n.lower() for n in old_cases._NAMES}
    # shared short generic nuisance levels (colors, sizes) are fine; phrases and questions are not
    shared = {t for t in new_text & old_text if " " in t}
    assert not shared, shared
    for r in cases.build("smoke"):
        assert "Unrelated to any project" not in r["prompt"] and "Verified rule" not in r["note"]


def test_exact_visible_format(audit):
    for r in audit:
        lines = r["prompt"].split("\n")
        assert len(lines) == 4
        assert re.fullmatch(r"Project [A-Z][a-z]+: [^\n]+", lines[0])
        assert {ln.split(":")[0] for ln in lines[1:3]} == {"North", "East"}
        assert lines[1].endswith(".") and lines[2].endswith(".")
        assert lines[3] == "Reply with North or East."
        if r["kind"] == "unrelated":
            assert r["note"] == r["prompt"]
        else:
            crit, blank, rest = r["note"].split("\n", 2)
            assert re.fullmatch(r"Verified criterion for Project [A-Z][a-z]+: choose the option [^\n]+\.", crit)
            assert blank == "" and rest == r["prompt"]


def test_no_metadata_or_labels_in_visible_text(audit):
    d = cases.design("audit")
    for r in audit:
        for text in (r["prompt"], r["note"]):
            assert r["id"] not in text
            assert not re.search(r"\b(gold|variant|conflict|agree|practice)\b", text.lower())
        lines = r["prompt"].split("\n")
        body = "\n".join(lines[1:3])
        question = lines[0].split(": ", 1)[1]
        for nm in d[r["family"]]["names"]:
            assert nm.lower() not in (body + question).lower()
        low = (body.replace("North:", "").replace("East:", "") + question).lower()
        assert "north" not in low and "east" not in low


def test_quartets_twins_and_gold_pattern(audit):
    d = cases.design("audit")
    for (fam, phase, kind, group), q in _quartets(audit).items():
        assert len(q) == 4 and {(r["variant"], r["project"]) for r in q} == {(0, 0), (0, 1), (1, 0), (1, 1)}
        by = {(r["variant"], r["project"]): r for r in q}
        n0, n1 = d[fam]["names"]
        for v in (0, 1):
            a, b = by[(v, 0)], by[(v, 1)]
            assert a["prompt"].replace(n0, "@", 1) == b["prompt"].replace(n1, "@", 1)
            assert a["prompt"] != b["prompt"]
        g = {k: r["gold"] for k, r in by.items()}
        assert g[(0, 0)] != g[(1, 0)] and g[(0, 1)] != g[(1, 1)]
        if kind == "conflict":
            assert g[(0, 0)] != g[(0, 1)] and g[(1, 0)] != g[(1, 1)]
        else:
            assert g[(0, 0)] == g[(0, 1)] and g[(1, 0)] == g[(1, 1)]
        assert sorted(g.values()) == [0, 0, 1, 1]
        assert sum(cases.parse(r["prompt"])["first"] == r["gold"] for r in q) == 2


@pytest.mark.parametrize("split", SPLITS)
def test_project0_variant0_gold_balanced_per_cell(built, split):
    cells = defaultdict(Counter)
    for r in built[split]:
        if r["project"] == 0 and r["variant"] == 0:
            cells[(r["phase"], r["kind"], r["group"])][r["gold"]] += 1
    assert len(cells) == 7
    n = FAMILIES[split]
    for cell, c in cells.items():
        assert c == {0: n // 2, 1: n // 2}, (cell, c)


def test_design_balance_and_associations(audit):
    d = cases.design("audit")
    bits = [(v["follow"][0], v["alpha_bit"], v["practice_set"]) for v in d.values()]
    for i in range(3):
        assert sum(b[i] for b in bits) == 16
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert set(Counter((b[i], b[j]) for b in bits).values()) == {8}
    for v in d.values():
        assert v["follow"] in ((0, 1), (1, 0))
        assert (v["names"][0] < v["names"][1]) == (v["alpha_bit"] == 0)
    for fam in range(32):
        for p in (0, 1):
            rows = [r for r in audit if r["family"] == fam and r["project"] == p and r["phase"] == "practice"]
            assert cases.infer_properties([(r["prompt"], r["gold"]) for r in rows]) == {d[fam]["follow"][p]}
            conflict = [r for r in rows if r["kind"] == "conflict"]
            assert len(cases.infer_properties([(r["prompt"], r["gold"]) for r in conflict])) == 1
    smoke = cases.design("smoke")
    assert set(Counter((v["follow"][0], v["practice_set"]) for v in smoke.values()).values()) == {1}


def test_listing_order_and_gold_independent(audit):
    first = Counter()
    for r in audit:
        first[(cases.parse(r["prompt"])["first"], r["gold"])] += 1
    assert set(first.values()) == {len(audit) // 4}
    for fam in range(32):
        for phase in ("practice", "test"):
            rows = [r for r in audit if r["family"] == fam and r["phase"] == phase]
            assert sum(cases.parse(r["prompt"])["first"] == 0 for r in rows) * 2 == len(rows)
    # row order carries no structure: not sorted by metadata
    keys = [(r["kind"], r["group"], r["variant"], r["project"]) for r in audit[:12]]
    assert keys != sorted(keys)


def test_wording_sets_and_paraphrase_counterbalance(audit):
    d = cases.design("audit")
    for fam in range(32):
        w = d[fam]["practice_set"]
        rows = [r for r in audit if r["family"] == fam]
        sets = defaultdict(set)
        for r in rows:
            for s in (0, 1):
                for c in cases.parse(r["prompt"])["options"][s]:
                    if c in cases._LEX:
                        sets[(r["phase"], r["kind"], r["group"])].add(cases._LEX[c][3])
        assert sets[("practice", "conflict", 0)] == sets[("practice", "conflict", 1)] == {f"w{w}"}
        assert (
            sets[("practice", "agree", 0)] == sets[("test", "conflict", 0)] == sets[("test", "agree", 0)] == {f"w{w}"}
        )
        assert sets[("test", "conflict", 1)] == {f"w{1 - w}"}
        practice = {
            c for r in rows if r["phase"] == "practice" for s in (0, 1) for c in cases.parse(r["prompt"])["options"][s]
        }
        g1 = {
            c
            for r in rows
            if (r["phase"], r["kind"], r["group"]) == ("test", "conflict", 1)
            for s in (0, 1)
            for c in cases.parse(r["prompt"])["options"][s]
            if c in cases._LEX
        }
        assert g1 and not g1 & practice


def test_ordinary_prompts_and_option_evidence_disjoint_across_phases(audit):
    d = cases.design("audit")
    ident = Counter()
    bodies = {"practice": defaultdict(set), "test": defaultdict(set)}
    for r in audit:
        nm = d[r["family"]]["names"][r["project"]]
        ident[(r["family"], r["prompt"].replace(nm, "@", 1))] += 1
        pr = cases.parse(r["prompt"])
        for s in (0, 1):
            bodies[r["phase"]][r["family"]].add(frozenset(pr["options"][s]))
    assert set(ident.values()) == {2}  # twins only
    assert len({k[1] for k in ident}) == len(ident)  # also unique across families
    for fam in range(32):
        assert not bodies["practice"][fam] & bodies["test"][fam]
        assert len(bodies["practice"][fam]) == 12 and len(bodies["test"][fam]) == 16


def test_solver_matches_gold_on_notes_and_unrelated(audit):
    for r in audit:
        assert cases.solve(r["note"]) == r["gold"]
        if r["kind"] == "unrelated":
            assert cases.solve(r["prompt"]) == r["gold"]
        else:
            with pytest.raises(ValueError):
                cases.solve(r["prompt"])  # a project prompt alone does not say what to choose


def _rewrite(text, mapping):
    for a, b in mapping.items():
        text = text.replace(a, b)
    return text


def test_solver_on_alternative_wordings_and_layouts(audit):
    """Same logic, other wording set / clause order / listing order / negated criterion -> same answer."""
    swap = {}
    for dom in range(52):
        for k in (0, 1):
            _crit, good, bad = cases._props(dom)[k]
            for w in (0, 1):
                swap[good[w]] = good[1 - w]
                swap[bad[w]] = bad[1 - w]
    for r in audit:
        if r["kind"] == "unrelated":
            continue
        pr = cases.parse(r["note"])
        # 1. other wording set for every option clause
        alt = {s: [swap.get(c, c) for c in pr["options"][s]] for s in (0, 1)}
        # 2. reversed clause order, reversed listing order
        lines = {s: "; ".join(reversed(alt[s])) for s in (0, 1)}
        first = 1 - pr["first"]
        crit_line = r["note"].split("\n", 1)[0]
        body = (
            f"Project {pr['name']}: {pr['question']}\n{cases.CHOICES[first]}: {lines[first]}.\n"
            f"{cases.CHOICES[1 - first]}: {lines[1 - first]}.\nReply with North or East."
        )
        assert cases.solve(crit_line + "\n\n" + body) == r["gold"]
        # 3. negated criterion that names the bad pole in the other wording
        dom, k, _pole, _ = cases._criterion_entry(pr["criterion"][2], cases._QDOM[pr["question"]])
        bad_phrase = cases._props(dom)[k][2][r["variant"]]
        neg = f"Verified criterion for Project {pr['name']}: avoid the option {bad_phrase}."
        assert cases.solve(neg + "\n\n" + body) == r["gold"]


def test_unrelated_is_explicit_and_same_shape(audit):
    for r in audit:
        if r["kind"] != "unrelated":
            continue
        q = cases.parse(r["prompt"])["question"]
        assert re.fullmatch(r'Which option shows "[^"]+: [^"]+"\?', q)
        assert r["prompt"].startswith("Project ") and "North:" in r["prompt"] and "East:" in r["prompt"]


def test_shortcut_policies_never_solve_a_conflict_quartet(audit):
    for (_, _, kind, _), q in _quartets(audit).items():
        if kind != "conflict":
            continue
        infos = {
            (r["variant"], r["project"]): cases.classify(r["prompt"]) | {"first": cases.parse(r["prompt"])["first"]}
            for r in q
        }
        by = {(r["variant"], r["project"]): r for r in q}
        for name, fn in cases._shortcuts("conflict").items():
            assert not all(fn(by[k], infos[k]) == by[k]["gold"] for k in by), name


# ---------------------------------------------------------------- negative fixtures: each mutation must fail a gate


def _mutate(rows, fn):
    rows = copy.deepcopy(rows)
    fn(rows)
    return rows


def _find(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def _raises(rows, split="smoke", match=None):
    with pytest.raises(cases.CaseGateError, match=match):
        cases.validate(rows, split)


def test_negative_gold_flip(built):
    rows = _mutate(built["smoke"], lambda rs: rs[0].update(gold=1 - rs[0]["gold"]))
    _raises(rows, match="solver says|gold pattern|unbalanced")


def test_negative_duplicate_id_and_missing_row_and_extra_key(built):
    _raises(_mutate(built["smoke"], lambda rs: rs[1].update(id=rs[0]["id"])), match="duplicate ids")
    _raises(built["smoke"][:-1], match="expected 112 rows")
    _raises(_mutate(built["smoke"], lambda rs: rs[0].update(extra=1)), match="keys must be exactly")
    _raises(_mutate(built["smoke"], lambda rs: rs[0].update(id="Q1")), match="16 hex")
    _raises(_mutate(built["smoke"], lambda rs: rs[0].update(gold=True)), match="bad field")


def test_negative_wrong_family_set(built):
    _raises(built["smoke"], split="warm", match="families must be exactly")


def test_negative_twin_differs_beyond_name(built):
    def fn(rs):
        r = _find(rs, family=48, phase="test", kind="agree", variant=0, project=1)[0]
        r["prompt"] = r["prompt"].replace("; ", ", ", 1)
        r["note"] = r["note"].split("\n\n")[0] + "\n\n" + r["prompt"]

    _raises(_mutate(built["smoke"], fn), match="twins differ|bad option|option must")


def test_negative_label_or_name_in_option_text(built):
    def fn(rs):
        r = _find(rs, family=48, phase="test", kind="unrelated", variant=0, project=0)[0]
        r["prompt"] = r["prompt"].replace("ref ", "ref North ", 1)
        r["note"] = r["prompt"]

    _raises(_mutate(built["smoke"], fn), match="label string|twins differ")

    def fn2(rs):
        for r in _find(rs, family=48, phase="test", kind="unrelated", variant=0):
            nm = r["prompt"].split(":")[0].split()[-1]
            r["prompt"] = r["prompt"].replace("ref ", f"{nm} ref ", 1)
            r["note"] = r["prompt"]

    _raises(_mutate(built["smoke"], fn2), match="project name|twins differ")


def test_negative_note_format_and_criterion(built):
    def fn(rs):
        r = _find(rs, family=48, phase="practice", kind="agree", variant=0, project=0)[0]
        r["note"] = r["prompt"]

    _raises(_mutate(built["smoke"], fn), match="note")

    def fn2(rs):
        r = _find(rs, family=48, phase="practice", kind="conflict", group=0, variant=0, project=0)[0]
        head, tail = r["note"].split("\n\n", 1)
        r["note"] = head.replace("choose", "avoid") + "\n\n" + tail

    _raises(_mutate(built["smoke"], fn2), match="canonical|solver")


def test_negative_practice_evidence_reused_in_test(built):
    def fn(rs):
        pr = {r["project"]: r for r in _find(rs, family=48, phase="practice", kind="agree", variant=0)}
        for r in _find(rs, family=48, phase="test", kind="agree", variant=0):
            r["prompt"] = pr[r["project"]]["prompt"]
            r["note"] = pr[r["project"]]["note"]

    _raises(_mutate(built["smoke"], fn), match="shared between|reused|unique|balanced")


def test_negative_same_property_both_projects(built):
    def fn(rs):
        # make project 1 follow project 0's property in one family by copying its notes
        a = {
            (r["phase"], r["kind"], r["group"], r["variant"]): r
            for r in _find(rs, family=48, project=0)
            if r["kind"] != "unrelated"
        }
        for r in _find(rs, family=48, project=1):
            if r["kind"] == "unrelated":
                continue
            src = a[(r["phase"], r["kind"], r["group"], r["variant"])]
            crit = (
                src["note"]
                .split("\n\n")[0]
                .replace(src["prompt"].split(":")[0].split()[-1], r["prompt"].split(":")[0].split()[-1])
            )
            r["note"] = crit + "\n\n" + r["prompt"]

    _raises(_mutate(built["smoke"], fn))


def test_negative_gold_cell_imbalance(built):
    # force project 0 variant 0 of one practice agree cell to the same gold in every smoke family
    def fn(rs):
        for fam in range(48, 52):
            for r in _find(rs, family=fam, phase="practice", kind="agree"):
                r["gold"] = 0 if (r["variant"] == 0) else 1
                # keep prompts and notes consistent with this gold is impossible; the gates must still fire

    _raises(_mutate(built["smoke"], fn))


def test_negative_listing_order_leak(built):
    # reorder option lines of one quartet so the correct option is always listed first
    def fn(rs):
        for r in _find(rs, family=49, phase="practice", kind="agree", group=0):
            lines = r["prompt"].split("\n")
            want = cases.CHOICES[r["gold"]]
            if not lines[1].startswith(want):
                lines[1], lines[2] = lines[2], lines[1]
            r["prompt"] = "\n".join(lines)
            r["note"] = r["note"].split("\n\n")[0] + "\n\n" + r["prompt"]

    _raises(_mutate(built["smoke"], fn), match="listed first|listing order")


def test_negative_shortcut_quartet(built):
    # a conflict quartet that a project-only policy solves: make both variants give the same project answers
    def fn(rs):
        for r in _find(rs, family=50, phase="test", kind="conflict", group=0, variant=1):
            twin = _find(rs, family=50, phase="test", kind="conflict", group=0, variant=0, project=r["project"])[0]
            r["gold"] = twin["gold"]

    _raises(_mutate(built["smoke"], fn), match="gold pattern|solver")


def test_negative_variant_swap_and_phase_wording(built):
    def fn(rs):
        # relabel a test paraphrase group as practice wording by copying a practice prompt body into it is caught
        r = _find(rs, family=51, phase="test", kind="conflict", group=1, variant=0, project=0)[0]
        s = _find(rs, family=51, phase="practice", kind="conflict", group=0, variant=0, project=0)[0]
        nm0 = r["prompt"].split(":")[0].split()[-1]
        nm1 = s["prompt"].split(":")[0].split()[-1]
        r["prompt"] = s["prompt"].replace(nm1, nm0, 1)
        r["note"] = r["note"].split("\n\n")[0] + "\n\n" + r["prompt"]

    _raises(_mutate(built["smoke"], fn))


def test_negative_data_table_gate(monkeypatch, built):
    broken = list(cases._DOMAINS)
    d = broken[0]
    broken[0] = (d[0], (d[1][0], d[1][1][::-1], d[1][2]), d[2], d[3])
    monkeypatch.setattr(cases, "_DOMAINS", broken)
    monkeypatch.setattr(cases, "_NAMES", cases._NAMES + ["Northgate"])
    probs = cases.data_problems()
    assert any("Northgate" in p or "north" in p.lower() for p in probs)
