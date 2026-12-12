"""Synthetic fixtures only: scripted logits test the invariant-decision analysis plumbing, never a scientific result."""

import copy
import itertools
import json

import pytest

from lab.invariance.analysis import summarize

PERMS = list(itertools.permutations(range(3)))
GOLD_PAIRS = ((0, 1), (0, 2), (1, 2))
BIAS = [0.0, 0.5, 0.0]


def make_orders(i, pivot):
    rots = [list(i[1:] + i[:1]), list(i[2:] + i[:2])]
    others = [q for q in range(3) if q != pivot]

    def swap(a, b):
        o = list(i)
        o[a], o[b] = o[b], o[a]
        return o

    return [list(i), *rots, swap(pivot, others[0]), swap(pivot, others[1]), swap(*others)]


def letters_logits(order, gold, margin, pref):
    return [margin * (a == gold) + pref[k] for k, a in enumerate(order)]


def make_rows(n=6, pivot=0, pref=(0.0, 0.5, 0.0), margins=(1.0, 0.3)):
    """Content margin per member; letter preference ``pref`` added to every displayed letter score."""
    rows = []
    for fi in range(n):
        for p in range(3):
            orders = make_orders(PERMS[(fi + p) % 6], pivot)
            golds = GOLD_PAIRS[p][::-1] if fi % 2 else GOLD_PAIRS[p]
            for m in range(2):
                lg = [letters_logits(o, golds[m], margins[m], pref) for o in orders]
                rows.append(
                    {
                        "family": f"f{fi:02d}",
                        "domain": "integer" if fi % 2 else "string",
                        "pair": p,
                        "member": m,
                        "gold": golds[m],
                        "orders": copy.deepcopy(orders),
                        "logits": {
                            "plain": lg,
                            "rename": copy.deepcopy(lg[:3]),
                            "clause": copy.deepcopy(lg[:3]),
                            "view": copy.deepcopy(lg[:3]),
                        },
                    }
                )
    return rows


def oracle_rows(n=4):
    return make_rows(n, pref=(0, 0, 0), margins=(1.0, 1.0))


def find(rows, fam, pair, member):
    return next(r for r in rows if (r["family"], r["pair"], r["member"]) == (fam, pair, member))


def test_scripted_bias_separates_methods():
    rows = make_rows()
    s = summarize(rows, BIAS, n_families=6)
    assert json.loads(json.dumps(s)) == s
    m = s["methods"]
    # member 0 (margin 1) is always right; member 1 (margin .3 < letter-B preference .5) answers I[1], right only when gold == I[1]
    single_right = sum(r["member"] == 0 or r["gold"] == r["orders"][0][1] for r in rows)
    assert m["single"]["requests_correct"] == {"k": single_right, "n": 36}
    # debiasing removes exactly the scripted preference; wrong sign doubles it; rotations cancel it
    assert m["debias"]["requests_correct"] == {"k": 36, "n": 36}
    assert m["balanced"]["pairs_both_correct"] == {"k": 18, "n": 18}
    assert m["wrong_sign"]["requests_correct"]["k"] <= single_right
    # pivot position 0 sees each action once; letters B, C see one action twice -> unbalanced pooled answers are biased
    assert m["unbalanced"]["pairs_both_correct"]["k"] < 18
    pr = s["primary"]
    assert pr["debias_vs_single_request_correct"]["mean"] > 0
    assert pr["balanced_vs_unbalanced_pair_success"]["mean"] > 0
    g = pr["debias_vs_single_request_correct"]["request_gains_harms"]
    assert g["harms"] == 0 and g["gains"] == 36 - single_right
    assert s["n_boot"] == 10000 and s["seed"] == 0
    assert set(s["by_domain"]) == {"integer", "string"} and s["by_domain"]["integer"]["n_families"] == 3
    assert s["gains_harms"]["balanced_vs_unbalanced_requests"]["harms"] == 0


def test_zero_bias_makes_debias_equal_single_and_wrong_sign_too():
    s = summarize(make_rows(), [0.0, 0.0, 0.0], n_families=6)
    m = s["methods"]
    assert m["debias"] == m["single"] == m["wrong_sign"]
    assert s["primary"]["debias_vs_single_request_correct"]["verdict"] == "inconclusive"


def test_oracle_everything_correct_no_ties_and_stale_counts():
    s = summarize(oracle_rows(), BIAS, n_families=4)
    for name in ("balanced", "unbalanced", "single"):
        assert s["methods"][name]["pairs_both_correct"] == {"k": 12, "n": 12}
        assert s["methods"][name]["pairs_differ"] == {"k": 12, "n": 12}
        assert s["methods"][name]["pairs_stale"] == {"k": 0, "n": 12}
    assert all(v["k"] == 0 for v in s["ties"].values())
    for v in ("rename", "clause", "view"):
        assert s["variants"][v]["consistent_with_plain_balanced_requests"] == {"k": 24, "n": 24}
    assert s["alarm"]["flagged"]["n"] == 0 and s["alarm"]["unflagged"] == {
        "n": 24,
        "h_errors": 0,
        "h_error_rate": 0.0,
        "mistake_confidence_mean": None,
        "mistakes_confident": {"k": 0, "n": 0},
    }
    assert sum(s["letters"]["gold_under_I"].values()) == 24
    assert sum(s["letters"]["single_all_six_orders"].values()) == 24 * 6


def test_pooled_tie_goes_to_first_canonical_single_tie_to_first_letter():
    rows = oracle_rows()
    r = find(rows, "f00", 0, 0)  # gold 0
    r["logits"]["plain"][0] = [1.0, 0.0, 0.0]
    r["logits"]["plain"][1] = [1.0, 0.0, 0.0]
    r["logits"]["plain"][2] = [1.0, 0.0, 0.0]
    # A-only votes across the three rotations give every action one point: tie -> canonical action 0 (= gold here)
    s = summarize(rows, BIAS, n_families=4)
    assert s["ties"]["balanced"] == {"k": 1, "n": 24} and s["methods"]["balanced"]["requests_correct"]["k"] == 24
    # same A-only scores on a request whose gold is 1: the tie still resolves to action 0, so it is wrong
    rows = oracle_rows()
    r = find(rows, "f00", 0, 1)
    assert r["gold"] == 1
    for i in range(3):
        r["logits"]["plain"][i] = [1.0, 0.0, 0.0]
    s = summarize(rows, BIAS, n_families=4)
    assert s["methods"]["balanced"]["requests_correct"]["k"] == 23
    # single tie: tied A/B picks A, action order[0]
    rows = oracle_rows()
    q = find(rows, "f00", 1, 0)
    q["logits"]["plain"][0] = [1.0, 1.0, 0.0]
    s = summarize(rows, BIAS, n_families=4)
    assert s["ties"]["single"] == {"k": 1, "n": 24}
    assert (s["methods"]["single"]["requests_correct"]["k"] == 24) == (q["gold"] == q["orders"][0][0])


def test_alarm_counts_split_and_held_confidence():
    rows = oracle_rows()
    for fam, pair in (("f00", 0), ("f01", 1)):
        r = find(rows, fam, pair, 0)
        wrong = (r["gold"] + 1) % 3
        r["logits"]["plain"][1] = letters_logits(r["orders"][1], wrong, 5.0, [0, 0, 0])  # B disagrees -> flag
        r["logits"]["plain"][5] = letters_logits(r["orders"][5], wrong, 5.0, [0, 0, 0])  # H wrong, confident
    r = find(rows, "f02", 2, 1)  # unflagged yet wrong only on H, with low confidence
    wrong = (r["gold"] + 1) % 3
    r["logits"]["plain"][5] = letters_logits(r["orders"][5], wrong, 0.2, [0, 0, 0])
    s = summarize(rows, BIAS, n_families=4)
    a = s["alarm"]
    assert a["flagged"]["n"] == 2 and a["flagged"]["h_errors"] == 2
    assert a["unflagged"]["n"] == 22 and a["unflagged"]["h_errors"] == 1
    assert a["flagged"]["mistakes_confident"] == {"k": 2, "n": 2}
    assert a["unflagged"]["mistakes_confident"] == {"k": 0, "n": 1}
    assert a["flagged"]["mistake_confidence_mean"] > 0.98
    assert a["rate_difference_flagged_minus_unflagged"] == pytest.approx(1.0 - 1 / 22)
    assert 0.5 < a["auroc_flag_predicts_h_error"] <= 1.0


def test_held_out_order_never_enters_any_method():
    base = summarize(oracle_rows(), BIAS, n_families=4)
    rows = oracle_rows()
    for r in rows:
        r["logits"]["plain"][5] = letters_logits(r["orders"][5], (r["gold"] + 1) % 3, 5.0, [0, 0, 0])
    s = summarize(rows, BIAS, n_families=4)
    for key in ("methods", "primary", "secondary", "ties", "variants", "gains_harms", "by_domain"):
        assert s[key] == base[key]
    assert s["alarm"]["unflagged"]["h_errors"] == 24 and base["alarm"]["unflagged"]["h_errors"] == 0


def test_variants_compare_with_plain_balanced():
    rows = oracle_rows()
    r = find(rows, "f00", 0, 0)
    wrong = (r["gold"] + 1) % 3
    r["logits"]["rename"] = [letters_logits(o, wrong, 1.0, [0, 0, 0]) for o in r["orders"][:3]]
    s = summarize(rows, BIAS, n_families=4)
    v = s["variants"]["rename"]
    assert v["requests_correct"] == {"k": 23, "n": 24} and v["pairs_both_correct"] == {"k": 11, "n": 12}
    assert v["consistent_with_plain_balanced_requests"] == {"k": 23, "n": 24}
    assert v["correct_vs_plain_balanced_requests"]["harms"] == 1
    assert s["variants"]["clause"]["requests_correct"]["k"] == 24


def bad(rows, fn):
    rows = copy.deepcopy(rows)
    fn(rows)
    return rows


MUTATIONS = {
    "missing_row": lambda rows: rows.pop(),
    "duplicate_row": lambda rows: rows.append(copy.deepcopy(rows[0])),
    "same_gold": lambda rows: rows[1].update(gold=rows[0]["gold"]),
    "gold_is_letter_range": lambda rows: rows[0].update(gold=3),
    "bad_domain": lambda rows: rows[0].update(domain="float"),
    "bad_orders_non_rotation": lambda rows: [r["orders"].__setitem__(1, r["orders"][3]) for r in rows[:2]],
    "orders_differ_in_pair": lambda rows: rows[1].update(orders=rows[2]["orders"]),
    "nan": lambda rows: rows[0]["logits"]["plain"][0].__setitem__(0, float("nan")),
    "inf_variant": lambda rows: rows[0]["logits"]["view"][0].__setitem__(1, float("inf")),
    "short_plain": lambda rows: rows[0]["logits"]["plain"].pop(),
    "variant_six_rows": lambda rows: rows[0]["logits"]["rename"].extend(rows[0]["logits"]["plain"][3:]),
    "missing_variant": lambda rows: rows[0]["logits"].pop("clause"),
    "pair_coverage": lambda rows: [r.update(gold=r["gold"]) for r in rows],  # replaced below
}


@pytest.mark.parametrize("name", [k for k in MUTATIONS if k != "pair_coverage"])
def test_invalid_inputs_are_rejected(name):
    with pytest.raises(ValueError):
        summarize(bad(oracle_rows(), MUTATIONS[name]), BIAS, n_families=4)


def test_pair_coverage_and_domain_split_and_family_count():
    rows = oracle_rows()
    # family f00: change pair 2 golds from (1,2) to (0,1): coverage broken
    for r in rows:
        if r["family"] == "f00" and r["pair"] == 2:
            r["gold"] = {1: 0, 2: 1, 0: 0}[r["gold"]]
    with pytest.raises(ValueError, match="cover"):
        summarize(rows, BIAS, n_families=4)
    with pytest.raises(ValueError, match="families"):
        summarize(oracle_rows(), BIAS, n_families=64)
    rows = oracle_rows()
    rows[0]["domain"] = "integer"  # family f00 now mixed
    with pytest.raises(ValueError):
        summarize(rows, BIAS, n_families=4)
    rows = oracle_rows()
    for r in rows:
        r["domain"] = "integer"
    with pytest.raises(ValueError, match="domains"):
        summarize(rows, BIAS, n_families=4)


@pytest.mark.parametrize("bias", [[0.0, 0.0], [0.0, 0.0, float("nan")], [0.0, float("inf"), 0.0], "abc", [1, 2, True]])
def test_bad_bias(bias):
    with pytest.raises(ValueError):
        summarize(oracle_rows(), bias, n_families=4)


def test_constant_base_initial_letter_fails_gate_only_for_many_families():
    rows = oracle_rows()
    for r in rows:
        r["logits"]["plain"][0] = [1.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="constant"):
        summarize(rows, BIAS, n_families=4)
    # a single family is exempt from the gate
    one = [r for r in oracle_rows(2) if r["family"] == "f00"]
    for r in one:
        r["logits"]["plain"][0] = [1.0, 0.0, 0.0]
    summarize(one, BIAS, n_families=1)


def test_orders_structure_requires_common_pivot_and_h():
    rows = oracle_rows()
    for r in rows[:2]:
        r["orders"][5] = r["orders"][3]  # duplicate order, H not the non-pivot swap
    with pytest.raises(ValueError):
        summarize(rows, BIAS, n_families=4)
