import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from lab.why import mirror
from lab.why.mirror import CONTROL_SIDES, MAIN_SIDES, ORDERS, PER_FAMILY, cases, derive, validate
from lab.why.spec import NAMES, Mirror

MAIN = cases(False)
SMOKE = cases(True)


def by_family(rows):
    out = defaultdict(list)
    for r in rows:
        out[r.family].append(r)
    return out


def is_main(r):
    return r.side in MAIN_SIDES


def original_range(rows):
    r = next(r for r in rows if not r.reflected)
    return r.lo, r.hi


def test_counts_and_determinism():
    assert len(MAIN) == 48 * 104 == 4992 and len(SMOKE) == 2 * 104 == 208
    assert PER_FAMILY == 104
    assert cases(False) == MAIN and cases(True) == SMOKE
    assert len(by_family(MAIN)) == 48 and len(by_family(SMOKE)) == 2
    for rows in list(by_family(MAIN).values()) + list(by_family(SMOKE).values()):
        assert len(rows) == 104 and sum(map(is_main, rows)) == 96


def test_genre_and_width_balance():
    fams = by_family(MAIN)
    cells = Counter((rows[0].genre, original_range(rows)[0] == original_range(rows)[1]) for rows in fams.values())
    assert cells == {(g, s): 12 for g in ("prose", "code") for s in (True, False)}
    assert all(row.genre == rows[0].genre for rows in fams.values() for row in rows)
    assert all(
        (r.lo == r.hi) == (original_range(rows)[0] == original_range(rows)[1]) for rows in fams.values() for r in rows
    )
    assert sorted(f.split("_")[0] for f in by_family(SMOKE)) == ["smoke", "smoke"]
    assert {rows[0].genre for rows in by_family(SMOKE).values()} == {"prose", "code"}
    wide = [original_range(r) for r in fams.values() if original_range(r)[0] != original_range(r)[1]]
    assert all(4 <= hi - lo <= 15 for lo, hi in wide)


def test_slot_crossing_is_complete():
    for rows in list(by_family(MAIN).values()) + list(by_family(SMOKE).values()):
        main = Counter((r.side, r.reflected, r.order, r.direction, r.form) for r in rows if is_main(r))
        assert len(main) == 96 and set(main.values()) == {1}
        assert {
            (s, r, o, d, f)
            for s in MAIN_SIDES
            for r in (0, 1)
            for o in ORDERS
            for d in ("asc", "desc")
            for f in ("chain", "and")
        } == set(main)
        ctrl = [r for r in rows if not is_main(r)]
        assert Counter((r.side, r.reflected) for r in ctrl) == {(s, x): 1 for s in CONTROL_SIDES for x in (0, 1)}
        assert {(r.order, r.direction, r.form) for r in ctrl} == {((0, 1, 2), "asc", "chain")}


def test_all_numbers_are_two_digit_and_controls_included():
    for r in MAIN + SMOKE:
        nums = [int(n) for n in re.findall(r"\d+", r.text)]
        assert nums and all(10 <= n <= 99 for n in nums), (r.family, r.side, nums)
        assert 10 <= r.value <= 99 and 10 <= r.lo <= r.hi <= 99
        # the value statement, not a threshold, is what is verified
        assert str(r.value) in re.findall(r"\d+", r.text)
        assert "verified" in r.text.lower()


def test_ranges_and_contexts_distinct_and_smoke_disjoint():
    seen = []
    for rows in list(by_family(MAIN).values()) + list(by_family(SMOKE).values()):
        orig = original_range(rows)
        refl = next((r.lo, r.hi) for r in rows if r.reflected)
        assert orig != refl
        seen += [orig, refl]
    assert len(seen) == len(set(seen)) == 100
    idents = [re.search(r"(\w+) = \d\d", rows[0].text).group(1) for rows in by_family(MAIN).values()]
    smoke_idents = [re.search(r"(\w+) = \d\d", rows[0].text).group(1) for rows in by_family(SMOKE).values()]
    assert len(set(idents)) == 48 and not set(idents) & set(smoke_idents) and len(set(smoke_idents)) == 2
    assert not set(by_family(MAIN)) & set(by_family(SMOKE))
    assert len({c[0] for c in mirror.CONTEXTS}) == len(mirror.CONTEXTS) >= 50
    assert len({c[1] for c in mirror.CONTEXTS}) == len(mirror.CONTEXTS)


def test_reflection_preserves_gold_and_maps_values():
    for rows in list(by_family(MAIN).values()) + list(by_family(SMOKE).values()):
        pairs = defaultdict(dict)
        for r in rows:
            pairs[(r.side, r.order, r.direction, r.form)][r.reflected] = r
        assert len(pairs) == 4 + 96 // 2 and all(set(p) == {0, 1} for p in pairs.values())
        (lo, hi) = original_range(rows)
        total = {a.value + b.value for a, b in ((p[0], p[1]) for p in pairs.values())}
        assert len(total) == 1
        (m,) = total
        for p in pairs.values():
            a, b = p[0], p[1]
            assert (b.lo, b.hi) == (m - hi, m - lo) and (a.lo, a.hi) == (lo, hi)
            assert b.destinations == a.destinations[::-1] and b.destinations[1] == a.destinations[1]
            assert a.gold == b.gold and a.side == b.side and a.text != b.text
            assert (a.order, a.direction, a.form) == (b.order, b.direction, b.form)
            assert {a.reflected, b.reflected} == {0, 1}
            assert a.gold == a.destinations[0 if a.value < a.lo else 1 if a.value <= a.hi else 2]
            assert b.gold == b.destinations[0 if b.value < b.lo else 1 if b.value <= b.hi else 2]
        # sides are original keys: reflection puts the original low side above the reflected range
        assert pairs[("low", (0, 1, 2), "asc", "chain")][1].value == pairs[("low", (0, 1, 2), "asc", "chain")][1].hi + 1
        assert (
            pairs[("high", (0, 1, 2), "asc", "chain")][1].value == pairs[("high", (0, 1, 2), "asc", "chain")][1].lo - 1
        )


def test_side_values_and_controls_match_geometry():
    for rows in by_family(MAIN).values():
        lo, hi = original_range(rows)
        want = {"low": lo - 1, "high": hi + 1, "at_low": lo, "at_high": hi, "far_low": lo - 5, "far_high": hi + 5}
        orig_gold = {"low": 0, "high": 2, "at_low": 1, "at_high": 1, "far_low": 0, "far_high": 2}
        for r in rows:
            if not r.reflected:
                assert r.value == want[r.side]
                assert r.gold == r.destinations[orig_gold[r.side]]
            else:
                assert (
                    r.gold == r.destinations[{0: 0, 1: 1, 2: 2}[0 if r.value < r.lo else 1 if r.value <= r.hi else 2]]
                )
        if lo == hi:
            ctl = {r.side: r.text for r in rows if not r.reflected and r.side in ("at_low", "at_high")}
            assert ctl["at_low"] == ctl["at_high"]  # duplicate prompt, expected for singletons


def test_texts_distinct_except_singleton_endpoint_duplicates():
    for rows in by_family(MAIN).values():
        c = Counter(r.text for r in rows)
        dups = [t for t, n in c.items() if n > 1]
        lo, hi = original_range(rows)
        assert len(dups) == (2 if lo == hi else 0)  # at_low==at_high, original and reflected
        assert all(n == 2 for n in c.values() if n > 1)


def test_independent_checker_agrees_and_has_no_eval():
    for r in MAIN + SMOKE:
        d = derive(r)
        assert (d["value"], d["lo"], d["hi"], d["order"], d["direction"], d["form"], d["destinations"], d["gold"]) == (
            r.value,
            r.lo,
            r.hi,
            r.order,
            r.direction,
            r.form,
            r.destinations,
            r.gold,
        )
    src = Path(mirror.__file__).read_text()
    assert not re.search(r"\b(eval|exec)\(", src)


def test_checker_rejects_tampering():
    r = next(r for r in MAIN if r.side == "high" and r.direction == "asc" and r.form == "chain")
    for bad in (
        r.text.replace("<=", ">=", 1),
        r.text.replace(" < ", " <= ", 1),
        r.text.replace(str(r.hi), str(r.hi + 1), 1),
        r.text.replace("North", "East", 1),
        r.text.replace(mirror.INSTRUCTION, "Answer briefly."),
    ):
        assert bad != r.text
        with pytest.raises(ValueError):
            validate([Mirror(*[*r.__dict__.values()][:-1], bad)])
    with pytest.raises(ValueError):  # wrong gold
        validate([Mirror(*[*r.__dict__.values()][:-2], (r.gold + 1) % 3, r.text)])


def test_display_controls_direction_form_order():
    for r in MAIN + SMOKE:
        ops = Counter(re.findall(r"<=|>=|<|>", r.text))
        want = {"<", "<="} if r.direction == "asc" else {">", ">="}
        assert set(ops) == want  # strict outer clauses, inclusive middle, one direction throughout
        assert ops["<" if r.direction == "asc" else ">"] == 2 and ops["<=" if r.direction == "asc" else ">="] == (2)
        n_and = r.text.count(" and ")
        assert n_and == (1 if r.form == "and" else 0)
        lines = [l for l in r.text.split("\n") if re.match(r"(If|if) ", l)]
        assert len(lines) == 3
        # clause k in display order is the bin order[k]; check via destination names
        for line, b in zip(lines, r.order):
            assert NAMES[r.destinations[b]] in line
        if r.form == "and":
            assert sum(" and " in l for l in lines) == 1
        else:
            assert sum(l.count("<=") + l.count(">=") == 2 for l in lines) == 1


def test_clause_positions_and_names_balanced():
    for rows in by_family(MAIN).values():
        main = [r for r in rows if is_main(r)]
        for pos in range(3):
            assert Counter(r.order[pos] for r in main) == {b: 32 for b in range(3)}
        last_is_high = sum(r.order[2] == 2 for r in main)
        assert last_is_high == 32
    cells = defaultdict(Counter)
    for rows in by_family(MAIN).values():
        r = next(r for r in rows if not r.reflected)
        cells[(r.genre, r.lo == r.hi)][r.destinations] += 1
    for cell, c in cells.items():
        assert c == {p: 2 for p in mirror.DESTINATIONS}, cell
    overall = Counter(
        r.destinations
        for r in MAIN
        if not r.reflected and r.side == "low" and r.order == (0, 1, 2) and r.direction == "asc" and r.form == "chain"
    )
    assert set(overall.values()) == {8}
    # every name occupies every clause position equally in the original and the reflected coordinates
    pos = Counter()
    for r in MAIN:
        if is_main(r):
            pos[(r.reflected, NAMES[r.destinations[r.order[2]]])] += 1
    assert len(set(pos.values())) == 1


def test_gold_names_not_dominated_and_every_name_reachable():
    c = Counter(r.gold for r in MAIN)
    assert set(c) == {0, 1, 2} and max(c.values()) < 0.45 * len(MAIN)
    for r in MAIN:
        assert Counter(re.findall(r"\b(North|East|West)\b", r.text)) == {n: 2 for n in NAMES}


def test_prompts_are_plain_user_text():
    for r in MAIN[:300] + SMOKE:
        assert "```" not in r.text and "<|" not in r.text and not re.search(r"(?im)^(user|assistant|system):", r.text)
        assert r.text.rstrip().endswith("North, East, or West.")
        assert "\n\n" not in r.text
    assert {r.genre for r in MAIN} == {"prose", "code"}
    assert any(l.startswith("if ") for l in next(r for r in MAIN if r.genre == "code").text.split("\n"))
