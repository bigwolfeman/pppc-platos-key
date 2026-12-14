"""Gates and numbers of the new-wording scorer, on invented rows only."""

import copy
import json

import pytest

from lab.meaning.score import ARMS, GROUPS, OPPOSITE, GateError, compare

CELLS = [(v, p) for v in (0, 1) for p in (0, 1)]


def make_rows(fams=range(32), margin=None):
    """Invented rows. Default: every arm is right everywhere with margin +-1.

    ``margin(arm, family, group, variant, project, gold)`` may return another float.
    """
    rows = []
    for f in fams:
        for g in GROUPS:
            for v, p in CELLS:
                gold = (f % 2) ^ v ^ (p if g in OPPOSITE else 0)
                scores = {}
                for arm in ARMS:
                    m = margin(arm, f, g, v, p, gold) if margin else None
                    scores[arm] = (1.0 if gold else -1.0) if m is None else m
                scores["repeat"] = scores["native"]
                rows.append(
                    {
                        "id": f"r{len(rows)}",
                        "family": f,
                        "project": p,
                        "variant": v,
                        "group": g,
                        "gold": gold,
                        "scores": scores,
                    }
                )
    return rows


def wrong(row_gold):
    return -1.0 if row_gold else 1.0


def test_clean_rows_all_right_and_json_ready():
    out = compare(make_rows())
    assert json.loads(json.dumps(out)) == out
    assert out["gate"]["rows"] == 640 and out["gate"]["families"] == 32
    for arm in ARMS:
        a = out["arms"][arm]
        assert a["novel"]["quartet"] == {"k": 64, "n": 64, "fix": 0, "brk": 0, "prior": 64}
        assert a["novel"]["single"]["n"] == 256 and a["novel"]["variant"]["n"] == 128
        assert a["familiar"]["quartet"]["n"] == 32 and a["other"]["single"]["k"] == 128
    p = out["primary"]["rewrite_vs_sham_quartets"]
    assert (p["ka"], p["kb"], p["n"], p["fam"], p["d"]) == (64, 64, 64, 32, 0.0)
    assert (p["pos"], p["tie"], p["neg"]) == (0, 32, 0)
    # arms equal to native: every directed twin is an exact tie
    assert out["directed"]["rewrite"]["novel"] == {"k": 0, "n": 128, "ties": 128}
    assert out["directed"]["rewrite"]["familiar"]["n"] == 64
    assert out["other_breaks"]["n"] == 128 and out["other_breaks"]["d"] == 0.0


def test_smoke_families_and_wrong_family_set():
    out = compare(make_rows(range(40, 44)), smoke=True)
    assert out["smoke"] and out["gate"]["families"] == 4 and out["gate"]["rows"] == 80
    with pytest.raises(GateError, match="families must be exactly"):
        compare(make_rows(range(40, 44)))
    with pytest.raises(GateError, match="families must be exactly"):
        compare(make_rows(), smoke=True)
    with pytest.raises(GateError, match="families must be exactly"):
        compare(make_rows(range(31)))


def mutate(fn):
    rows = copy.deepcopy(make_rows())
    fn(rows)
    return rows


@pytest.mark.parametrize(
    "fn,msg",
    [
        (lambda r: r[1].update(id=r[0]["id"]), "duplicate id"),
        (lambda r: r[1].update(variant=r[0]["variant"], project=r[0]["project"]), "duplicate key"),
        (lambda r: r[0].update(extra=1), "missing or extra"),
        (lambda r: r[0].pop("scores"), "missing or extra"),
        (lambda r: r[0].update(group="bogus"), "bad family"),
        (lambda r: r[0].update(gold=True), "bad family"),
        (lambda r: r[0].update(project=2), "bad family"),
        (lambda r: r[0]["scores"].pop("gate"), "scores arms mismatch"),
        (lambda r: r[0]["scores"].update(extra=1.0), "scores arms mismatch"),
        (lambda r: r[0]["scores"].update(gate=float("nan")), "finite"),
        (lambda r: r[0]["scores"].update(gate="1"), "finite"),
        (lambda r: r[0]["scores"].update(repeat=0.5), "repeat margin"),
        (lambda r: r.pop(), "has 19 rows"),
        (lambda r: r.pop(), "has cells"),
        (lambda r: r.__delitem__(slice(0, 20)), "families must be exactly"),
    ],
)
def test_schema_count_and_coverage_gates(fn, msg):
    with pytest.raises(GateError, match=msg):
        compare(mutate(fn))


def flip(rows, family, group, variant, project):
    for r in rows:
        if (r["family"], r["group"], r["variant"], r["project"]) == (family, group, variant, project):
            r["gold"] ^= 1


@pytest.mark.parametrize("group", GROUPS)
def test_gold_pattern_gates(group):
    # flipping one row breaks both the variant reversal and the twin pattern of its quartet
    rows = make_rows()
    flip(rows, 3, group, 0, 0)
    with pytest.raises(GateError) as e:
        compare(rows)
    text = " ".join(e.value.failures)
    assert "does not reverse across variants" in text
    assert ("twin gold must differ" in text) == (group in OPPOSITE)
    assert ("twin gold must match" in text) == (group not in OPPOSITE)


def test_twin_pattern_gate_alone():
    # flip a whole project in one group: variant reversal still holds, twin pattern fails
    rows = make_rows()
    for v in (0, 1):
        flip(rows, 0, "novel0", v, 1)
    with pytest.raises(GateError, match="twin gold must differ"):
        compare(rows)
    rows = make_rows()
    for v in (0, 1):
        flip(rows, 0, "agree", v, 1)
    with pytest.raises(GateError, match="twin gold must match"):
        compare(rows)


def test_rejects_non_list_and_non_dict_rows():
    with pytest.raises(GateError, match="must be a list"):
        compare({"a": 1})
    with pytest.raises(GateError, match="not a dict"):
        compare(make_rows() + [3])


def test_prediction_rule_ties_go_north_and_counts():
    # gold 1 (East) rows with margin 0 are wrong; gold 0 rows with margin 0 are right
    def m(arm, f, g, v, p, gold):
        return 0.0 if arm == "rewrite" else None

    out = compare(make_rows(margin=m))
    a = out["arms"]["rewrite"]["familiar"]["single"]
    assert (a["k"], a["n"], a["fix"], a["brk"], a["prior"]) == (64, 128, 0, 64, 128)
    assert out["arms"]["rewrite"]["novel"]["quartet"]["k"] == 0
    assert out["arms"]["rewrite"]["novel"]["quartet"]["brk"] == 64


def test_fixes_breaks_and_quartets_vs_native():
    # native wrong on family 0 novel0 variant 0 (both projects); sham fixes it; rewrite wrong on novel1 f1 project 0 v1
    def m(arm, f, g, v, p, gold):
        if arm in ("native", "repeat") and (f, g, v) == (0, "novel0", 0):
            return wrong(gold)
        if arm == "rewrite" and (f, g, v, p) == (1, "novel1", 1, 0):
            return wrong(gold)
        return None

    out = compare(make_rows(margin=m))
    nat = out["arms"]["native"]["novel"]
    assert nat["single"]["k"] == 254 and nat["quartet"]["k"] == 63 and nat["variant"]["k"] == 127
    sham = out["arms"]["sham"]["novel"]
    assert (sham["single"]["fix"], sham["single"]["brk"], sham["single"]["prior"]) == (2, 0, 254)
    assert (sham["quartet"]["fix"], sham["variant"]["fix"]) == (1, 1)
    rw = out["arms"]["rewrite"]["novel"]
    assert (rw["single"]["fix"], rw["single"]["brk"]) == (2, 1)
    assert (rw["quartet"]["k"], rw["quartet"]["fix"], rw["quartet"]["brk"]) == (63, 1, 1)
    assert (rw["variant"]["k"], rw["variant"]["fix"], rw["variant"]["brk"]) == (127, 1, 1)
    assert out["arms"]["rewrite"]["novel0"]["quartet"]["k"] == 32
    assert out["arms"]["rewrite"]["novel1"]["quartet"]["k"] == 31


def test_primary_one_counts_and_ci():
    # rewrite loses one novel quartet in the first 8 families; sham is perfect
    def m(arm, f, g, v, p, gold):
        return wrong(gold) if arm == "rewrite" and f < 8 and (g, v, p) == ("novel0", 0, 0) else None

    p = compare(make_rows(margin=m))["primary"]["rewrite_vs_sham_quartets"]
    assert (p["ka"], p["kb"], p["n"]) == (56, 64, 64)
    assert p["d"] == pytest.approx(-0.25)
    assert (p["pos"], p["tie"], p["neg"]) == (0, 24, 8)
    lo, hi = p["ci"]
    assert lo < -0.25 < hi < 0.0
    # deterministic
    assert compare(make_rows(margin=m))["primary"]["rewrite_vs_sham_quartets"] == p


def test_directed_discrimination_hits_ties_and_orientation_invariance():
    # meaning moves each twin apart in the gold direction (hit) in every novel twin; literal never moves except
    # one reversed twin per family (miss); familiar twins stay exact ties.
    def m(arm, f, g, v, p, gold):
        if g not in ("novel0", "novel1"):
            return None
        base = 1.0 if gold else -1.0
        if arm == "meaning":
            return base * 3
        if arm == "literal" and (g, v, p) == ("novel0", 0, 0):
            return base * 3  # only A moves, with gold: a hit
        return None

    out = compare(make_rows(margin=m))
    # meaning: A shifts by +2*base_A, B shifts by +2*base_B and base_A = -base_B for opposite twins
    # => shift difference = 4*base_A, times (2*gold_A-1) = 4 > 0: every twin a hit
    assert out["directed"]["meaning"]["novel"] == {"k": 128, "n": 128, "ties": 0}
    assert out["directed"]["meaning"]["familiar"] == {"k": 0, "n": 64, "ties": 64}
    # literal: only twin (novel0, variant 0) per family has a shift (A only) => hit; the rest are ties
    assert out["directed"]["literal"]["novel"] == {"k": 32, "n": 128, "ties": 96}
    assert out["directed"]["literal"]["novel0"] == {"k": 32, "n": 64, "ties": 32}
    p = out["primary"]["meaning_vs_literal_directed"]
    assert (p["ka"], p["kb"], p["n"], p["fam"]) == (128, 32, 128, 32)
    assert (p["ties_a"], p["ties_b"]) == (0, 96)
    assert p["d"] == pytest.approx(3.0) and (p["pos"], p["neg"]) == (32, 0)
    assert p["ci"][0] == p["ci"][1] == 3.0  # every family has d = 3
    assert out["directed_contrasts"]["meaning_vs_rewrite"]["ka"] == 128


def test_directed_wrong_direction_is_a_miss_not_a_tie():
    def m(arm, f, g, v, p, gold):
        if arm == "lexical" and g == "novel0" and p == 0:
            return -4.0 if gold else 4.0  # A shifted against gold: miss
        return None

    out = compare(make_rows(margin=m))
    assert out["directed"]["lexical"]["novel0"] == {
        "k": 0,
        "n": 64,
        "ties": 0,
    }  # B never shifts, A moves against gold: miss
    assert out["directed"]["lexical"]["novel1"]["ties"] == 64


def test_other_group_break_rate_handles_zero_denominator():
    # gate breaks 4 originally right 'other' rows; four breaks 1
    def m(arm, f, g, v, p, gold):
        if g == "other" and arm == "gate" and f < 4 and (v, p) == (0, 0):
            return wrong(gold)
        if g == "other" and arm == "four" and f == 0 and (v, p) == (0, 0):
            return wrong(gold)
        return None

    o = compare(make_rows(margin=m))["other_breaks"]
    assert (o["ka"], o["kb"], o["n"], o["d"]) == (4, 1, 128, pytest.approx(3 / 128))
    assert (o["pos"], o["tie"], o["neg"]) == (3, 29, 0)
    assert o["ci"][0] <= o["d"] <= o["ci"][1] and o["drop"] == 0

    # native wrong on every 'other' row: zero denominator, rate and interval undefined
    def z(arm, f, g, v, p, gold):
        return wrong(gold) if g == "other" and arm in ("native", "repeat") else None

    o = compare(make_rows(margin=z))["other_breaks"]
    assert o["n"] == 0 and o["d"] is None and o["ci"] is None and o["tie"] == 32


def test_other_group_resamples_with_zero_denominator_are_dropped():
    # only family 0 has originally-correct 'other' rows; draws missing family 0 are dropped
    def m(arm, f, g, v, p, gold):
        if g == "other" and arm in ("native", "repeat") and f != 0:
            return wrong(gold)
        if g == "other" and arm == "gate" and f == 0 and (v, p) == (0, 0):
            return wrong(gold)
        return None

    o = compare(make_rows(margin=m))["other_breaks"]
    assert o["n"] == 4 and o["ka"] == 1 and o["d"] == pytest.approx(0.25)
    assert 0 < o["drop"] < 10_000
    assert o["ci"][0] <= 0.25 <= o["ci"][1]


def test_all_contrasts_present_with_families_and_intervals():
    out = compare(make_rows())
    assert set(out["quartets"]) == {
        "rewrite_vs_sham",
        "rewrite_vs_lexical",
        "rewrite_vs_wake",
        "oracle_vs_rewrite",
        "gate_vs_four",
        "meaning_vs_literal",
        "meaning_vs_rewrite",
        "rewrite_vs_swapped",
    }
    assert set(out["directed_contrasts"]) == {"meaning_vs_literal", "rewrite_vs_sham", "meaning_vs_rewrite"}
    for c in [*out["quartets"].values(), *out["directed_contrasts"].values(), *out["primary"].values()]:
        assert c["fam"] == 32 and len(c["ci"]) == 2 and c["pos"] + c["tie"] + c["neg"] == 32
