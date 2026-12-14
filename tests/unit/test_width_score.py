"""Gates and numbers of the evidence-width scorer, on invented rows only (synthetic negative controls)."""

import copy
import json

import pytest

from lab.evidence_width.score import (
    ARMS,
    DIAGNOSTIC,
    GROUPS,
    OPPOSITE,
    PRIMARY,
    SECONDARY,
    GateError,
    compare,
)

CELLS = [(v, p) for v in (0, 1) for p in (0, 1)]
EXPECTED_ARMS = [
    "native",
    "repeat",
    "note",
    "lexical",
    "learned",
    "random",
    "full",
    "sham",
    "views",
    "views32",
    "depth",
    "swapped",
    "vote",
    "combined",
    "gate",
    "fixed",
]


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


def wrong(gold):
    return -1.0 if gold else 1.0


def test_arm_names_and_json_ready_clean_rows():
    assert list(ARMS) == EXPECTED_ARMS
    out = compare(make_rows())
    assert json.loads(json.dumps(out)) == out
    assert out["gate"]["rows"] == 640 and out["gate"]["families"] == 32
    for arm in ARMS:
        a = out["arms"][arm]
        assert a["novel"]["quartet"] == {"k": 64, "n": 64, "fix": 0, "brk": 0, "prior": 64}
        assert a["familiar"]["quartet"]["n"] == 32 and a["other"]["single"]["k"] == 128
        assert a["agree"]["quartet"]["k"] == 32
        # every arm equals native: nothing moves, every directed twin is an exact tie (a miss)
        assert out["directed"][arm]["novel"] == {"k": 0, "n": 128, "ties": 128}
    for tier in ("primary", "secondary", "diagnostic"):
        for c in out[tier].values():
            for m in c.values():
                assert m["d"] == 0.0 and m["fixed"] == m["broken"] == 0
                assert m["ties"] == 32 and m["wins"] == m["losses"] == 0
    assert out["primary"]["full_vs_learned"]["quartet"]["n"] == 64
    assert out["primary"]["full_vs_learned"]["directed"]["n"] == 128
    for o in out["other_breaks"].values():
        assert o["n"] == 128 and o["d"] == 0.0


def test_contrast_sets_present():
    out = compare(make_rows())
    assert set(out["primary"]) == set(PRIMARY) == {"full_vs_learned", "views_vs_sham"}
    assert set(out["secondary"]) == set(SECONDARY) == {"full_vs_random", "views_vs_full", "views32_vs_learned"}
    assert (
        set(out["diagnostic"])
        == set(DIAGNOSTIC)
        == {
            "depth_vs_full",
            "full_vs_lexical",
            "views_vs_swapped",
            "combined_vs_views",
            "combined_vs_vote",
            "full_vs_gate",
            "gate_vs_fixed",
        }
    )
    assert set(out["other_breaks"]) == {"gate_vs_fixed", "gate_vs_full"}
    for tier in ("primary", "secondary", "diagnostic"):
        for c in out[tier].values():
            assert set(c) == {"quartet", "directed"}
            for m in c.values():
                assert m["fam"] == 32 and len(m["ci"]) == 2
                assert m["wins"] + m["ties"] + m["losses"] == 32


def test_smoke_families_and_wrong_family_set():
    out = compare(make_rows(range(40, 44)), smoke=True)
    assert out["smoke"] and out["gate"]["families"] == 4 and out["gate"]["rows"] == 80
    assert out["primary"]["views_vs_sham"]["quartet"]["n"] == 8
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
        (lambda r: r[0]["scores"].pop("fixed"), "scores arms mismatch"),
        (lambda r: r[0]["scores"].pop("wake", None) or r[0]["scores"].update(wake=1.0), "scores arms mismatch"),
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


def test_repeat_must_equal_native_even_when_both_wrong():
    # a disabled arm that is not identical to native is a broken run, in any row and group
    rows = make_rows()
    rows[7]["scores"]["repeat"] = -rows[7]["scores"]["native"]
    with pytest.raises(GateError, match="repeat margin"):
        compare(rows)


def test_rejects_non_list_and_non_dict_rows():
    with pytest.raises(GateError, match="must be a list"):
        compare({"a": 1})
    with pytest.raises(GateError, match="not a dict"):
        compare(make_rows() + [3])


def flip(rows, family, group, variant, project):
    for r in rows:
        if (r["family"], r["group"], r["variant"], r["project"]) == (family, group, variant, project):
            r["gold"] ^= 1


@pytest.mark.parametrize("group", GROUPS)
def test_gold_pattern_gates(group):
    rows = make_rows()
    flip(rows, 3, group, 0, 0)
    with pytest.raises(GateError) as e:
        compare(rows)
    text = " ".join(e.value.failures)
    assert "does not reverse across variants" in text
    assert ("twin gold must differ" in text) == (group in OPPOSITE)
    assert ("twin gold must match" in text) == (group not in OPPOSITE)


def test_twin_pattern_gate_alone():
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


def test_ties_go_north_and_regressions_vs_native():
    def m(arm, f, g, v, p, gold):
        return 0.0 if arm == "full" else None

    out = compare(make_rows(margin=m))
    a = out["arms"]["full"]["familiar"]["single"]
    assert (a["k"], a["n"], a["fix"], a["brk"], a["prior"]) == (64, 128, 0, 64, 128)
    assert out["arms"]["full"]["novel"]["quartet"] == {"k": 0, "n": 64, "fix": 0, "brk": 64, "prior": 64}
    assert out["arms"]["learned"]["novel"]["quartet"]["k"] == 64


def test_fixes_and_breaks_vs_native_with_all_unit_kinds():
    # native wrong on family 0 novel0 variant 0 (both projects); sham fixes it; views wrong on one row
    def m(arm, f, g, v, p, gold):
        if arm in ("native", "repeat") and (f, g, v) == (0, "novel0", 0):
            return wrong(gold)
        if arm == "views" and (f, g, v, p) == (1, "novel1", 1, 0):
            return wrong(gold)
        return None

    out = compare(make_rows(margin=m))
    nat = out["arms"]["native"]["novel"]
    assert nat["single"]["k"] == 254 and nat["quartet"]["k"] == 63 and nat["variant"]["k"] == 127
    sham = out["arms"]["sham"]["novel"]
    assert (sham["single"]["fix"], sham["single"]["brk"], sham["single"]["prior"]) == (2, 0, 254)
    assert (sham["quartet"]["fix"], sham["variant"]["fix"]) == (1, 1)
    v = out["arms"]["views"]["novel"]
    assert (v["single"]["fix"], v["single"]["brk"]) == (2, 1)
    assert (v["quartet"]["k"], v["quartet"]["fix"], v["quartet"]["brk"]) == (63, 1, 1)
    assert out["arms"]["views"]["novel0"]["quartet"]["k"] == 32
    assert out["arms"]["views"]["novel1"]["quartet"]["k"] == 31


def test_primary_quartet_fractions_ci_fixed_broken_and_wins():
    # views loses one novel quartet in the first 8 families; sham is perfect
    def m(arm, f, g, v, p, gold):
        return wrong(gold) if arm == "views" and f < 8 and (g, v, p) == ("novel0", 0, 0) else None

    c = compare(make_rows(margin=m))["primary"]["views_vs_sham"]["quartet"]
    assert (c["ka"], c["kb"], c["n"]) == (56, 64, 64)
    assert c["frac_a"] == 56 / 64 and c["frac_b"] == 1.0
    assert c["d"] == pytest.approx(-8 / 64)  # fraction of the 64 units, not a per-family count
    assert (c["fixed"], c["broken"]) == (0, 8)
    assert (c["wins"], c["ties"], c["losses"]) == (0, 24, 8)
    lo, hi = c["ci"]
    assert -1 <= lo < c["d"] < hi < 0.0
    assert 0 <= c["ci_a"][0] <= c["frac_a"] <= c["ci_a"][1] <= 1
    assert c["ci_b"] == [1.0, 1.0]
    # deterministic (seed 0)
    assert compare(make_rows(margin=m))["primary"]["views_vs_sham"]["quartet"] == c


def test_ci_bounds_are_fractions_with_one_sided_effect():
    # full right on every novel quartet, learned wrong on all of family 0..15 novel0 and novel1
    def m(arm, f, g, v, p, gold):
        return wrong(gold) if arm == "learned" and f < 16 and g in ("novel0", "novel1") and (v, p) == (0, 0) else None

    c = compare(make_rows(margin=m))["primary"]["full_vs_learned"]["quartet"]
    assert (c["ka"], c["kb"], c["fixed"], c["broken"]) == (64, 32, 32, 0)
    assert c["d"] == pytest.approx(0.5)
    assert (c["wins"], c["ties"], c["losses"]) == (16, 16, 0)
    assert 0 < c["ci"][0] < 0.5 < c["ci"][1] <= 1.0


def test_directed_hits_ties_miss_and_totals():
    # full moves each twin apart in the gold direction (hit); learned moves only twin (novel0, variant 0)
    # per family: a hit. Everything else is an exact tie and counts as a miss.
    def m(arm, f, g, v, p, gold):
        if g not in ("novel0", "novel1"):
            return None
        base = 1.0 if gold else -1.0
        if arm == "full":
            return base * 3
        if arm == "learned" and (g, v, p) == ("novel0", 0, 0):
            return base * 3
        return None

    out = compare(make_rows(margin=m))
    assert out["directed"]["full"]["novel"] == {"k": 128, "n": 128, "ties": 0}
    assert out["directed"]["full"]["familiar"] == {"k": 0, "n": 64, "ties": 64}
    assert out["directed"]["learned"]["novel"] == {"k": 32, "n": 128, "ties": 96}
    assert out["directed"]["learned"]["novel0"] == {"k": 32, "n": 64, "ties": 32}
    c = out["primary"]["full_vs_learned"]["directed"]
    assert (c["ka"], c["kb"], c["n"], c["fam"]) == (128, 32, 128, 32)
    assert c["d"] == pytest.approx(96 / 128) and (c["fixed"], c["broken"]) == (96, 0)
    assert (c["wins"], c["ties"], c["losses"]) == (32, 0, 0)
    assert c["ci"][0] == c["ci"][1] == pytest.approx(0.75)  # every family has the same 3 of 4 gain
    assert c["unit"] == "twins" and out["primary"]["full_vs_learned"]["quartet"]["unit"] == "quartets"


def test_directed_wrong_direction_is_a_miss_not_a_tie():
    def m(arm, f, g, v, p, gold):
        if arm == "lexical" and g == "novel0" and p == 0:
            return -4.0 if gold else 4.0  # A shifted against gold: miss
        return None

    out = compare(make_rows(margin=m))
    assert out["directed"]["lexical"]["novel0"] == {"k": 0, "n": 64, "ties": 0}
    assert out["directed"]["lexical"]["novel1"]["ties"] == 64
    c = out["diagnostic"]["full_vs_lexical"]["directed"]
    assert (c["ka"], c["kb"], c["d"]) == (0, 0, 0.0)  # a sign-flipped shift and an exact tie are both misses


def test_negative_control_identical_arms_give_no_effect_and_swapped_sign_reverses_it():
    # an arm that mirrors native cannot beat anything; an arm that moves against gold is a loss, not a win
    def m(arm, f, g, v, p, gold):
        if g in ("novel0", "novel1") and arm == "views":
            return 3.0 * (1.0 if gold else -1.0)
        if g in ("novel0", "novel1") and arm == "swapped":
            return -3.0 * (1.0 if gold else -1.0)
        return None

    out = compare(make_rows(margin=m))
    # views == native in prediction (margin sign right everywhere) so quartet fraction is unchanged vs sham
    assert out["primary"]["views_vs_sham"]["quartet"]["d"] == 0.0
    # directed: views hit every novel twin; swapped is wrong on all (shift against gold), never a tie
    c = out["diagnostic"]["views_vs_swapped"]["directed"]
    assert (c["ka"], c["kb"], c["n"]) == (128, 0, 128)
    assert out["directed"]["swapped"]["novel"] == {"k": 0, "n": 128, "ties": 0}
    q = out["diagnostic"]["views_vs_swapped"]["quartet"]
    assert (q["ka"], q["kb"], q["fixed"], q["broken"]) == (64, 0, 64, 0)


def test_secondary_and_diagnostic_contrasts_use_their_own_arms():
    # combined is perfect on novel quartets, vote wrong on family 0 novel1, gate wrong on family 1 novel0
    def m(arm, f, g, v, p, gold):
        if arm == "vote" and (f, g, v, p) == (0, "novel1", 0, 0):
            return wrong(gold)
        if arm == "gate" and (f, g, v, p) == (1, "novel0", 1, 1):
            return wrong(gold)
        return None

    out = compare(make_rows(margin=m))
    cv = out["diagnostic"]["combined_vs_vote"]["quartet"]
    assert (cv["ka"], cv["kb"], cv["fixed"], cv["broken"], cv["wins"]) == (64, 63, 1, 0, 1)
    gf = out["diagnostic"]["gate_vs_fixed"]["quartet"]
    assert (gf["ka"], gf["kb"], gf["fixed"], gf["broken"], gf["losses"]) == (63, 64, 0, 1, 1)
    fg = out["diagnostic"]["full_vs_gate"]["quartet"]
    assert (fg["fixed"], fg["broken"], fg["d"]) == (1, 0, pytest.approx(1 / 64))
    assert out["secondary"]["full_vs_random"]["quartet"]["d"] == 0.0


def test_other_group_break_rates_gate_vs_fixed_and_full():
    # gate breaks 4 originally right 'other' rows; fixed breaks 1; full breaks 2
    def m(arm, f, g, v, p, gold):
        if g != "other" or (v, p) != (0, 0):
            return None
        if arm == "gate" and f < 4:
            return wrong(gold)
        if arm == "fixed" and f == 0:
            return wrong(gold)
        if arm == "full" and f in (0, 1):
            return wrong(gold)
        return None

    o = compare(make_rows(margin=m))["other_breaks"]
    gf, gu = o["gate_vs_fixed"], o["gate_vs_full"]
    assert (gf["ka"], gf["kb"], gf["n"], gf["d"]) == (4, 1, 128, pytest.approx(3 / 128))
    assert (gf["pos"], gf["tie"], gf["neg"]) == (3, 29, 0)
    assert (gu["ka"], gu["kb"], gu["d"]) == (4, 2, pytest.approx(2 / 128))
    assert gf["ci"][0] <= gf["d"] <= gf["ci"][1] and gf["drop"] == 0


def test_other_group_zero_denominator_and_dropped_draws():
    def z(arm, f, g, v, p, gold):
        return wrong(gold) if g == "other" and arm in ("native", "repeat") else None

    o = compare(make_rows(margin=z))["other_breaks"]["gate_vs_fixed"]
    assert o["n"] == 0 and o["d"] is None and o["ci"] is None and o["tie"] == 32

    def m(arm, f, g, v, p, gold):
        if g == "other" and arm in ("native", "repeat") and f != 0:
            return wrong(gold)
        if g == "other" and arm == "gate" and f == 0 and (v, p) == (0, 0):
            return wrong(gold)
        return None

    o = compare(make_rows(margin=m))["other_breaks"]["gate_vs_full"]
    assert o["n"] == 4 and o["ka"] == 1 and o["d"] == pytest.approx(0.25)
    assert 0 < o["drop"] < 10_000
    assert o["ci"][0] <= 0.25 <= o["ci"][1]
