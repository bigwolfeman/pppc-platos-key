"""Gates and numbers of the contrastive project-write scorer, on generated fixtures only."""

import copy
import json
import random

import numpy as np
import pytest

from lab.binding import score
from lab.binding.score import ARMS, GateError, compare

KINDS = {"conflict": (0, 1), "agree": (0,), "unrelated": (0,)}
CELLS = [(v, p) for v in (0, 1) for p in (0, 1)]


def make_rows(wrong=None, salt=0):
    """Fixture rows. ``wrong[arm][(family, kind, group)]`` = number of wrong rows in that quartet (default 0).

    Rows in a quartet are ordered by (variant, project); the first ``w`` of them get a flipped prediction.
    """
    wrong = wrong or {}
    rows = []
    for f in range(32):
        for kind, groups in KINDS.items():
            for g in groups:
                c = (f + g + salt + (kind == "agree") + 2 * (kind == "unrelated")) % 2
                for i, (v, p) in enumerate(CELLS):
                    gold = c ^ v ^ p if kind == "conflict" else c ^ v
                    pred = {}
                    for arm in ARMS:
                        w = wrong.get(arm, {}).get((f, kind, g), 0)
                        pred[arm] = gold ^ (i < w)
                    pred["repeat"] = pred["native"]
                    rows.append(
                        {
                            "id": f"r{len(rows) * 7919 % 100003}-{len(rows)}",
                            "family": f,
                            "project": p,
                            "kind": kind,
                            "group": g,
                            "variant": v,
                            "gold": gold,
                            "pred": pred,
                        }
                    )
    return rows


def plan(per_family):
    """per_family: {family: (wrong in conflict group 0, wrong in conflict group 1)} -> wrong dict for one arm."""
    out = {}
    for f, (a, b) in per_family.items():
        out[(f, "conflict", 0)] = a
        out[(f, "conflict", 1)] = b
    return out


def with_plans(**arm_plans):
    return make_rows({arm: p for arm, p in arm_plans.items()})


def test_perfect_fixture_counts_and_shape():
    out = compare(make_rows())
    assert out["schema"] == score.SCHEMA
    assert out["n"] == {
        "families": 32,
        "rows": 512,
        "quartets": 128,
        "conflict_quartets": 64,
        "conflict_twins": 128,
        "agree_quartets": 32,
        "unrelated_quartets": 32,
    }
    assert set(out["arms"]) == set(ARMS)
    for arm in ARMS:
        c = out["arms"][arm]["conflict"]
        assert c["quartets"] == {"correct": 64, "of": 64, "by_group": {"0": 32, "1": 32}}
        assert c["twins"]["correct"] == 128 and c["twins"]["of"] == 128
        assert c["rows"]["correct"] == 256 and c["rows"]["of"] == 256
        assert out["arms"][arm]["agree"]["quartets"]["correct"] == 32
        assert out["arms"][arm]["unrelated"]["rows"]["of"] == 128
        assert c["quartet_correct_rows_hist"] == [0, 0, 0, 0, 64]
        for kind in KINDS:
            for unit in ("rows", "twins", "quartets"):
                assert out["arms"][arm]["vs_native"][kind][unit] == {"fixes": 0, "losses": 0, "net": 0}
    assert out["gates"]["gold_ones"] == 256


def test_summary_is_json_ready_and_input_untouched():
    rows = make_rows()
    before = copy.deepcopy(rows)
    out = compare(rows)
    assert json.loads(json.dumps(out)) == out
    assert rows == before


def test_row_order_does_not_change_result():
    rows = make_rows(
        {"warm_diff": plan({f: (f % 3, 0) for f in range(32)}), "native": plan({f: (0, 1 + f % 4) for f in range(32)})}
    )
    shuffled = rows[:]
    random.Random(5).shuffle(shuffled)
    assert compare(shuffled) == compare(rows)


def test_counts_match_hand_plan():
    # native: group 0 right in families 0..9 only; note: group 1 right in families 0..4 only
    native = plan({f: (0 if f < 10 else 1, 1) for f in range(32)})
    note = plan({f: (1, 0 if f < 5 else 4) for f in range(32)})
    out = compare(make_rows({"native": native, "note": note, "repeat": native}))
    n = out["arms"]["native"]["conflict"]
    assert n["quartets"] == {"correct": 10, "of": 64, "by_group": {"0": 10, "1": 0}}
    # wrong row #0 is (variant 0, project 0): twin (0,0)/(0,1) fails, variant-1 twin is right
    assert n["twins"] == {"correct": 10 * 2 + 22 * 1 + 32 * 1, "of": 128, "by_group": {"0": 42, "1": 32}}
    assert n["rows"]["correct"] == 10 * 4 + 22 * 3 + 32 * 3
    assert n["quartet_correct_rows_hist"][4] == 10 and n["quartet_correct_rows_hist"][3] == 54
    m = out["arms"]["note"]["conflict"]
    assert m["quartets"] == {"correct": 5, "of": 64, "by_group": {"0": 0, "1": 5}}
    # group 1 with 4 wrong rows -> 0 correct rows in quartet
    assert m["quartet_correct_rows_hist"][0] == 27
    # regression vs native, quartet unit: native right on 10 quartets, note right on 5 (disjoint) -> 5 fixes, 10 losses
    reg = out["arms"]["note"]["vs_native"]["conflict"]["quartets"]
    assert reg == {"fixes": 5, "losses": 10, "net": -5}
    # row unit: for each quartet compare row by row
    rr = out["arms"]["note"]["vs_native"]["conflict"]["rows"]
    # every conflict quartet: native wrong rows are prefix of length wn, note prefix of length wm
    fixes = losses = 0
    for f in range(32):
        for gi, (wn, wm) in enumerate(zip(native_pair(f, 10), note_pair(f))):
            fixes += max(0, wn - wm)
            losses += max(0, wm - wn)
    assert rr == {"fixes": fixes, "losses": losses, "net": fixes - losses}
    # agree and unrelated untouched by a conflict-only plan
    assert out["arms"]["note"]["vs_native"]["agree"]["rows"] == {"fixes": 0, "losses": 0, "net": 0}


def native_pair(f, cut):
    return (0 if f < cut else 1, 1)


def note_pair(f):
    return (1, 0 if f < 5 else 4)


def test_twin_both_right_is_not_two_rows_right():
    # exactly one wrong row in every conflict quartet: quartets 0, rows 3/4, twins 1/2
    one = plan({f: (1, 1) for f in range(32)})
    out = compare(make_rows({"native": one, "repeat": one}))
    c = out["arms"]["native"]["conflict"]
    assert c["quartets"]["correct"] == 0
    assert c["twins"]["correct"] == 64
    assert c["rows"]["correct"] == 192


def test_agree_and_unrelated_counted_separately_from_conflict():
    wrong = {("native"): {(f, "agree", 0): 2 for f in range(0, 32, 2)} | {(f, "unrelated", 0): 4 for f in range(8)}}
    wrong["repeat"] = wrong["native"]
    out = compare(make_rows(wrong))
    assert out["arms"]["native"]["agree"]["quartets"] == {"correct": 16, "of": 32, "by_group": {"0": 16}}
    assert out["arms"]["native"]["unrelated"]["quartets"]["correct"] == 24
    assert out["arms"]["native"]["unrelated"]["rows"]["correct"] == 24 * 4
    assert out["arms"]["native"]["conflict"]["quartets"]["correct"] == 64
    # a perfect arm fixes every harmed unit
    reg = out["arms"]["warm_diff"]["vs_native"]["agree"]["quartets"]
    assert reg == {"fixes": 16, "losses": 0, "net": 16}
    assert out["arms"]["warm_diff"]["vs_native"]["unrelated"]["rows"] == {"fixes": 32, "losses": 0, "net": 32}


def family_totals(wins):
    """Per-family number of all-right conflict quartets from a dict family -> (g0 right?, g1 right?)."""
    return np.array([sum(wins[f]) for f in range(32)])


def right_plan(spec):
    """spec: family -> (g0 right, g1 right) booleans; wrong = 1 row if not right."""
    return plan({f: (0 if spec[f][0] else 1, 0 if spec[f][1] else 1) for f in range(32)})


def test_contrast_numbers_and_orientation():
    spec_a = {f: (f < 20, f < 8) for f in range(32)}
    spec_b = {f: (f < 4, 8 <= f < 12) for f in range(32)}
    out = compare(
        make_rows(
            {
                "linear_diff": right_plan(spec_a),
                "linear_ce": right_plan(spec_b),
            }
        )
    )
    c = out["contrasts"]["primary"]["linear_diff_vs_linear_ce"]
    a = np.array([sum(spec_a[f]) for f in range(32)])
    b = np.array([sum(spec_b[f]) for f in range(32)])
    d = a - b
    assert (c["a"], c["b"]) == ("linear_diff", "linear_ce")
    assert c["a_total"] == a.sum() == 28 and c["b_total"] == b.sum() == 8
    assert c["total"] == 20 and c["mean_per_family"] == pytest.approx(20 / 32)
    assert (c["family_wins"], c["family_losses"], c["family_ties"]) == (
        int((d > 0).sum()),
        int((d < 0).sum()),
        int((d == 0).sum()),
    )
    assert c["family_wins"] + c["family_losses"] + c["family_ties"] == 32
    # quartet level: a-only / b-only counted independently over (family, group)
    a_only = sum(1 for f in range(32) for g in (0, 1) if spec_a[f][g] and not spec_b[f][g])
    b_only = sum(1 for f in range(32) for g in (0, 1) if spec_b[f][g] and not spec_a[f][g])
    assert (c["quartets_a_only"], c["quartets_b_only"]) == (a_only, b_only)
    assert c["total"] == a_only - b_only
    assert c["ci95"][0] <= c["mean_per_family"] <= c["ci95"][1]
    # by group: group 0 a right in 20 and b in 4; group 1 a right in 8 and b in 4
    assert (c["by_group"]["0"]["a_total"], c["by_group"]["0"]["b_total"], c["by_group"]["0"]["total"]) == (20, 4, 16)
    assert (c["by_group"]["1"]["a_total"], c["by_group"]["1"]["b_total"], c["by_group"]["1"]["total"]) == (8, 4, 4)
    # swapping the arms negates the difference
    rev = compare(make_rows({"linear_diff": right_plan(spec_b), "linear_ce": right_plan(spec_a)}))["contrasts"][
        "primary"
    ]["linear_diff_vs_linear_ce"]
    assert rev["total"] == -20 and rev["family_wins"] == c["family_losses"]


def test_bootstrap_matches_manual_resampling():
    spec_a = {f: (f % 2 == 0, f % 3 == 0) for f in range(32)}
    spec_b = {f: (f % 4 == 0, False) for f in range(32)}
    out = compare(make_rows({"warm_diff": right_plan(spec_a), "cold_diff": right_plan(spec_b)}))
    c = out["contrasts"]["primary"]["warm_diff_vs_cold_diff"]
    d = [sum(spec_a[f]) - sum(spec_b[f]) for f in range(32)]
    idx = np.random.default_rng(0).integers(0, 32, size=(10_000, 32))
    means = sorted(sum(d[i] for i in row) / 32 for row in idx)

    # linear-interpolated 2.5 and 97.5 percentiles of 10_000 sorted values, by hand
    def pct(q):
        pos = (len(means) - 1) * q / 100
        lo = int(pos)
        return means[lo] + (means[min(lo + 1, len(means) - 1)] - means[lo]) * (pos - lo)

    assert c["ci95"] == pytest.approx([pct(2.5), pct(97.5)])
    assert out["bootstrap"]["resamples"] == 10_000 and out["bootstrap"]["seed"] == 0


def test_bootstrap_degenerate_and_known_spread():
    zero = compare(make_rows())["contrasts"]["primary"]["linear_diff_vs_linear_ce"]
    assert zero["ci95"] == [0.0, 0.0] and not zero["ci_excludes_zero"] and zero["family_ties"] == 32
    spec_none = {f: (False, False) for f in range(32)}
    out = compare(make_rows({"linear_ce": right_plan(spec_none)}))
    c = out["contrasts"]["primary"]["linear_diff_vs_linear_ce"]
    assert c["ci95"] == [2.0, 2.0] and c["ci_excludes_zero"] and c["family_wins"] == 32 and c["total"] == 64
    # half the families gain one quartet: mean 0.5, sd 0.5 -> interval near 0.5 +- 1.96 * 0.5 / sqrt(32)
    half = {f: (f < 16, False) for f in range(32)}
    c = compare(make_rows({"warm_diff": right_plan(half), "cold_diff": right_plan(spec_none)}))["contrasts"]["primary"][
        "warm_diff_vs_cold_diff"
    ]
    assert c["mean_per_family"] == 0.5 and c["ci_excludes_zero"]
    assert c["ci95"][0] == pytest.approx(0.5 - 0.173, abs=0.03) and c["ci95"][1] == pytest.approx(0.5 + 0.173, abs=0.03)


def test_all_contrast_names_and_pairs():
    out = compare(make_rows())["contrasts"]
    assert {k: (v["a"], v["b"]) for k, v in out["primary"].items()} == {
        "linear_diff_vs_linear_ce": ("linear_diff", "linear_ce"),
        "warm_diff_vs_cold_diff": ("warm_diff", "cold_diff"),
    }
    assert {k: (v["a"], v["b"]) for k, v in out["secondary"].items()} == {
        "linear_diff_vs_linear_swap": ("linear_diff", "linear_swap"),
        "warm_diff_vs_warm_swap": ("warm_diff", "warm_swap"),
        "warm_ce_vs_cold_ce": ("warm_ce", "cold_ce"),
        "warm_diff_vs_warm_ce": ("warm_diff", "warm_ce"),
        "cold_diff_vs_cold_ce": ("cold_diff", "cold_ce"),
    }


def test_interaction_is_difference_of_differences():
    # per-family quartets right: warm_diff 2, warm_ce 1, cold_diff 1, cold_ce 1 on families 0..15 -> interaction 1 there
    # families 16..31: warm_diff 0, warm_ce 2, cold_diff 1, cold_ce 1 -> interaction -2
    arms = {}
    right = {
        "warm_diff": lambda f: (True, True) if f < 16 else (False, False),
        "warm_ce": lambda f: (True, False) if f < 16 else (True, True),
        "cold_diff": lambda f: (True, False),
        "cold_ce": lambda f: (False, True),
    }
    for arm, fn in right.items():
        arms[arm] = right_plan({f: fn(f) for f in range(32)})
    out = compare(make_rows(arms))["contrasts"]["interaction"]
    assert out["warm_diff_minus_warm_ce_total"] == 16 * 1 + 16 * -2
    assert out["cold_diff_minus_cold_ce_total"] == 0
    assert out["total"] == -16 and out["mean_per_family"] == pytest.approx(-0.5)
    assert out["family_wins"] == 16 and out["family_losses"] == 16
    assert out["ci95"][0] < out["mean_per_family"] < out["ci95"][1]
    assert set(out["by_group"]) == {"0", "1"}


def test_primary_unaffected_by_other_arms_failing_agree():
    out = compare(
        make_rows(
            {
                "native": {(f, "unrelated", 0): 2 for f in range(32)},
                "repeat": {(f, "unrelated", 0): 2 for f in range(32)},
            }
        )
    )
    assert out["arms"]["native"]["unrelated"]["quartets"]["correct"] == 0
    assert out["contrasts"]["primary"]["warm_diff_vs_cold_diff"]["total"] == 0


# ---------------------------------------------------------------- gates


def broken(mutate):
    rows = make_rows()
    mutate(rows)
    with pytest.raises(GateError):
        compare(rows)


def find(rows, **kw):
    return next(r for r in rows if all(r[k] == v for k, v in kw.items()))


def test_gate_missing_family_or_group_or_row():
    broken(lambda rows: rows.__delitem__(slice(0, 16)))  # drops family 0
    broken(lambda rows: rows.pop(3))  # drops one row of a quartet
    broken(lambda rows: [r.update(group=1) for r in rows if r["family"] == 5 and r["kind"] == "agree"])
    broken(lambda rows: rows.extend(make_rows()[:1]))  # duplicated row
    broken(lambda rows: [r.update(family=32) for r in rows if r["family"] == 31])  # coverage must be 0..31
    broken(lambda rows: [r.update(family=r["family"] + 1) for r in rows])


def test_gate_two_few_families_even_if_balanced():
    rows = [r for r in make_rows() if r["family"] < 30]
    with pytest.raises(GateError, match="families"):
        compare(rows)


def test_gate_duplicate_id_and_cell():
    broken(lambda rows: rows[1].update(id=rows[0]["id"]))

    def dup_cell(rows):
        a, b = rows[0], rows[1]
        b["project"], b["variant"] = a["project"], a["variant"]

    broken(dup_cell)


def test_gate_bad_types_and_values():
    broken(lambda rows: rows[0].update(id=3))
    broken(lambda rows: rows[0].update(id=""))
    broken(lambda rows: rows[0].update(gold=True))
    broken(lambda rows: rows[0].update(gold=2))
    broken(lambda rows: rows[0].update(project=2))
    broken(lambda rows: rows[0].update(variant=-1))
    broken(lambda rows: rows[0].update(family="0"))
    broken(lambda rows: rows[0].update(family=True))
    broken(lambda rows: rows[0].update(kind="other"))
    broken(lambda rows: rows[0].update(group=2))
    broken(lambda rows: find(rows, kind="agree", family=0).update(group=1))
    broken(lambda rows: rows[0].update(phase="test"))  # extra field
    broken(lambda rows: rows[0].pop("gold"))
    with pytest.raises(GateError):
        compare("not rows")
    with pytest.raises(GateError):
        compare([1])


def test_gate_gold_structure():
    # conflict twins sharing a label (project does not matter)
    broken(
        lambda rows: find(rows, family=0, kind="conflict", group=0, variant=0, project=1).update(
            gold=find(rows, family=0, kind="conflict", group=0, variant=0, project=0)["gold"]
        )
    )

    # agree twins with different labels
    def agree_twin(rows):
        r = find(rows, family=2, kind="agree", group=0, variant=1, project=1)
        r["gold"] ^= 1

    broken(agree_twin)

    def unrelated_twin(rows):
        r = find(rows, family=2, kind="unrelated", group=0, variant=1, project=1)
        r["gold"] ^= 1

    broken(unrelated_twin)

    # a whole conflict quartet where variant does not reverse (project-only shortcut quartet)
    def no_variant_reversal(rows):
        for r in rows:
            if (r["family"], r["kind"], r["group"]) == (4, "conflict", 1):
                r["gold"] = r["project"]

    broken(no_variant_reversal)


def test_gate_orientation_balance_by_group():
    def flip_quartet(rows):
        for r in rows:
            if (r["family"], r["kind"], r["group"]) == (0, "agree", 0):
                r["gold"] ^= 1  # still a valid quartet, but 17/15 orientation

    broken(flip_quartet)

    def always_zero(rows):
        for r in rows:
            if r["kind"] == "conflict" and r["group"] == 0:
                r["gold"] = r["variant"] ^ r["project"]

    broken(always_zero)


def test_gate_orientation_flip_of_two_balanced_quartets_is_allowed():
    # flipping one quartet in each direction keeps orientation balanced: still valid
    rows = make_rows()
    for fam in (0, 1):
        for r in rows:
            if (r["family"], r["kind"], r["group"]) == (fam, "agree", 0):
                r["gold"] ^= 1
    compare(rows)


def test_gate_pred_arms_and_values():
    def drop_arm(rows):
        del rows[10]["pred"]["warm_swap"]

    broken(drop_arm)
    broken(lambda rows: rows[10]["pred"].update(extra=0))
    broken(lambda rows: rows[10]["pred"].update(native=2, repeat=2))
    broken(
        lambda rows: (
            rows[10]["pred"].update(native=True, repeat=True)
            if rows[10]["pred"]["native"] == 1
            else rows[10]["pred"].update(native=False, repeat=False)
        )
    )
    broken(lambda rows: rows[10]["pred"].update(native=None, repeat=None))
    broken(lambda rows: rows[10].update(pred=None))
    broken(lambda rows: rows[10].pop("pred"))
    broken(lambda rows: rows[10]["pred"].update(native=0.5))


def test_gate_repeat_must_equal_native():
    def flip_repeat(rows):
        rows[100]["pred"]["repeat"] ^= 1

    broken(flip_repeat)
    with pytest.raises(GateError, match="repeat"):
        rows = make_rows()
        rows[100]["pred"]["repeat"] ^= 1
        compare(rows)


def test_gate_error_lists_all_failures():
    rows = make_rows()
    rows[0]["pred"]["repeat"] ^= 1
    rows[1]["id"] = rows[2]["id"]
    with pytest.raises(GateError) as info:
        compare(rows)
    assert any("duplicate id" in f for f in info.value.failures)


def test_no_prior_scoring_code_imported():
    import ast
    import pathlib

    tree = ast.parse(pathlib.Path(score.__file__).read_text())
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
    }
    assert not any(m and m.split(".")[0] == "lab" for m in mods)


def test_random_arm_floor_is_near_half():
    rng = random.Random(0)
    rows = make_rows()
    for r in rows:
        for arm in ARMS:
            if arm not in ("native", "repeat"):
                r["pred"][arm] = rng.randint(0, 1)
    out = compare(rows)
    total = sum(out["arms"][a]["conflict"]["quartets"]["correct"] for a in ARMS if a not in ("native", "repeat"))
    assert 0 < total < 9 * 64 / 4  # expected 1/16 of 64 quartets per arm
