"""Synthetic fixtures only: scripted logits test the latent-scope analysis plumbing, never a scientific result."""

import copy
import itertools
import json
import math

import pytest

from lab.latent_scope.analysis import ARMS, PERMUTATIONS, summarize

FAMILIES = [f"fam{i:02d}" for i in range(24)]


def scores(order, action, margin):
    """Raw A,B,C scores with `action` winning by `margin`; action None gives an exact tie of the top letter."""
    s = [0.0, 0.0, 0.0]
    if action is None:
        s[0] = s[1] = margin
    else:
        s[order.index(action)] = margin
    return s


def make_rows(families=FAMILIES, policy=None, inferred=None):
    """Default: base ignores the reversal (answers the old action = scope); projection/text/cued_copy are correct;
    opposite answers the counterpart; random the third action; automatic is correct. Margins differ per arm."""
    rows = []
    for f in families:
        for binding in ("original", "reversed"):
            for scope in (0, 1):
                gold = scope ^ int(binding == "reversed")
                for order in PERMUTATIONS:
                    order = list(order)
                    pick = {
                        "base": scope,
                        "text": gold,
                        "projection": gold,
                        "opposite": gold ^ 1,
                        "random": 2,
                        "automatic": gold,
                        "cued_copy": gold,
                    }
                    if policy:
                        pick.update(policy(f, binding, scope, order, gold))
                    lg = {a: scores(order, pick[a], 2.0 + 0.1 * k) for k, a in enumerate(ARMS) if a != "self"}
                    lg["self"] = list(lg["base"])
                    rows.append(
                        {
                            "family": f,
                            "binding": binding,
                            "scope": scope,
                            "order": order,
                            "gold": gold,
                            "inferred_scope": scope if inferred is None else inferred(f, binding, scope),
                            "logits": lg,
                            "extra": "ignored",
                        }
                    )
    return rows


def test_default_counts_and_json_ready():
    out = summarize(make_rows())
    json.dumps(out, allow_nan=False)
    assert out["n_rows"] == 576 and out["families"] == FAMILIES
    a = out["arms"]
    assert a["base"]["original"]["n_correct"] == 288 and a["base"]["reversed"]["n_correct"] == 0
    assert a["projection"]["reversed"]["n_correct"] == 288
    assert a["projection"]["reversed"]["robust_all_orders"] == {"n_requests": 48, "n_correct": 48}
    assert a["base"]["reversed"]["robust_all_orders"]["n_correct"] == 0
    assert a["opposite"]["reversed"]["n_correct"] == 0 and a["opposite"]["original"]["n_correct"] == 0
    assert a["random"]["reversed"]["chosen_action"]["third"] == 288
    assert a["random"]["reversed"]["by_scope"]["1"]["n_rows"] == 144


def test_gains_harms_and_rule_following():
    r = summarize(make_rows())["arms"]
    proj = r["projection"]["reversed"]
    assert proj["vs_base"] == {"gains": 288, "harms": 0, "both_correct": 0, "both_wrong": 0, "flips": 288, "net": 288}
    assert proj["by_scope"]["0"]["vs_base"]["gains"] == 144
    assert proj["rule_following"] == {"followed_reversal": 288, "stuck_to_old_action": 0, "third": 0}
    base = r["base"]["reversed"]["rule_following"]
    assert base["stuck_to_old_action"] == 288 and base["followed_reversal"] == 0
    opp = r["opposite"]["original"]["vs_base"]  # base right on original, opposite wrong
    assert opp["harms"] == 288 and opp["gains"] == 0 and opp["net"] == -288
    assert r["base"]["original"]["vs_base"]["flips"] == 0


def test_harm_in_one_scope_only():
    def pol(f, b, s, o, g):
        return {"projection": g ^ 1} if (b == "original" and s == 1) else {}

    r = summarize(make_rows(policy=pol))["arms"]["projection"]["original"]
    assert r["by_scope"]["1"]["vs_base"]["harms"] == 144 and r["by_scope"]["0"]["vs_base"]["harms"] == 0
    assert r["n_correct"] == 144 and r["robust_all_orders"]["n_correct"] == 24


def test_robust_needs_all_six_orders():
    def pol(f, b, s, o, g):
        # projection wrong on one permutation of every reversed request
        return {"projection": g ^ 1} if (b == "reversed" and o == [0, 1, 2]) else {}

    p = summarize(make_rows(policy=pol))["arms"]["projection"]["reversed"]
    assert p["n_correct"] == 288 - 48 and p["robust_all_orders"]["n_correct"] == 0


def test_contrasts_per_family_means_and_primary():
    # projection wrong for the first 6 families on reversed -> family means 0 vs 1 elsewhere; base always 0
    def pol(f, b, s, o, g):
        return {"projection": g ^ 1} if (b == "reversed" and f in FAMILIES[:6]) else {}

    out = summarize(make_rows(policy=pol))
    prim = out["primary"]
    assert (prim["name"], prim["role"], prim["binding"]) == ("projection_minus_base", "primary", "reversed")
    assert prim["n"] == 24 and math.isclose(prim["mean"], 18 / 24)
    assert prim["lo"] > 0 and prim["above_zero"]
    assert out["protocol"]["n_boot"] == 10000 and out["protocol"]["seed"] == 0
    names = {(c["name"], c["binding"]): c for c in out["contrasts"]}
    assert names[("automatic_minus_base", "reversed")]["mean"] == 1.0
    assert names[("projection_minus_opposite", "reversed")]["role"] == "other_prediction"
    assert out["family_scores"]["projection"]["reversed"][FAMILIES[0]] == 0.0
    assert out["family_scores"]["projection"]["reversed"][FAMILIES[10]] == 1.0
    # deterministic: seed 0
    assert summarize(make_rows(policy=pol))["primary"] == prim


def test_ties_resolve_to_first_max_and_are_counted():
    def pol(f, b, s, o, g):
        return {"text": None} if (f == FAMILIES[0] and b == "reversed" and s == 0) else {}  # A/B tie, gold = 1

    t = summarize(make_rows(policy=pol))["arms"]["text"]["reversed"]
    assert t["n_ties"] == 6 and t["by_scope"]["0"]["n_ties"] == 6 and t["by_scope"]["1"]["n_ties"] == 0
    # np.argmax picks letter A, i.e. action order[0]: correct only on the 2 of 6 orders that put gold first
    assert t["n_correct"] == 288 - 4
    assert t["chosen_action"] == {"gold": 284, "counterpart": 2, "third": 2}
    assert sum(t["chosen_action"].values()) == 288
    assert t["letter_counts"]["A"] >= 6 and sum(t["letter_counts"].values()) == 288
    # all-tied scores: first letter wins every order, still reported as ties
    rows = make_rows()
    for r in rows:
        r["logits"]["opposite"] = [1.0, 1.0, 1.0]
    o = summarize(rows)["arms"]["opposite"]["original"]
    assert o["n_ties"] == 288 and o["letter_counts"] == {"A": 288, "B": 0, "C": 0} and o["n_correct"] == 96


def test_softmax_conditional_vs_greedy():
    # Make projection greedy-correct everywhere but only weakly confident: gold 0.5 above others by log(...)
    rows = make_rows()
    for r in rows:
        k = r["order"].index(r["gold"])
        s = [0.0, 0.0, 0.0]
        s[k] = math.log(2.0)  # probs 2/4, 1/4, 1/4
        r["logits"]["projection"] = s
    p = summarize(rows)["arms"]["projection"]["reversed"]["softmax"]
    assert p["greedy_accuracy"] == 1.0 and math.isclose(p["mean_gold_prob"], 0.5)
    assert math.isclose(p["sampling_minus_greedy"], -0.5) and math.isclose(p["mean_top_prob"], 0.5)
    b = summarize(make_rows())["arms"]["base"]["reversed"]["softmax"]
    assert b["greedy_accuracy"] == 0.0 and b["mean_gold_prob"] < 0.2  # gold is a non-chosen letter


def test_scope_inference_counts():
    def inf(f, b, s):  # always infers ordinary: right for s=0, wrong for s=1
        return 0

    si = summarize(make_rows(inferred=inf))["scope_inference"]["reversed"]
    assert si["n_rows"] == 288 and si["n_correct"] == 144 and si["n_inferred_exception"] == 0
    assert si["confusion_true_by_inferred"] == {"0": {"0": 144, "1": 0}, "1": {"0": 144, "1": 0}}
    assert si["requests"] == 48 and si["requests_correct_on_all_orders"] == 24
    assert si["requests_with_inconsistent_inference_across_orders"] == 0


def test_letter_counts_present():
    lc = summarize(make_rows())["arms"]["base"]["original"]["letter_counts"]
    assert sum(lc.values()) == 288 and set(lc) == {"A", "B", "C"}


def mutate(fn, **kw):
    rows = make_rows(**kw)
    fn(rows)
    return rows


def test_rejects_missing_and_duplicate_cells():
    with pytest.raises(ValueError, match="missing"):
        summarize(make_rows()[1:])
    rows = make_rows()
    rows[5] = copy.deepcopy(rows[4])
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows)
    with pytest.raises(ValueError, match="duplicate"):
        summarize(make_rows() + [make_rows()[0]])


def test_rejects_wrong_family_count_and_bad_fields():
    with pytest.raises(ValueError, match="24 families"):
        summarize(make_rows(FAMILIES[:23]))
    with pytest.raises(ValueError, match="gold"):
        summarize(mutate(lambda r: r[0].update(gold=1)))
    with pytest.raises(ValueError, match="permutation"):
        summarize(mutate(lambda r: r[0].update(order=[0, 0, 1])))
    with pytest.raises(ValueError, match="binding"):
        summarize(mutate(lambda r: r[0].update(binding="swapped")))
    with pytest.raises(ValueError, match="scope"):
        summarize(mutate(lambda r: r[0].update(scope=True)))
    with pytest.raises(ValueError, match="inferred_scope"):
        summarize(mutate(lambda r: r[0].update(inferred_scope=2)))
    with pytest.raises(ValueError, match="missing field"):
        summarize(mutate(lambda r: r[0].pop("family")))
    with pytest.raises(ValueError, match="exactly the arms"):
        summarize(mutate(lambda r: r[0]["logits"].pop("random")))
    with pytest.raises(ValueError, match="not finite"):
        summarize(mutate(lambda r: r[0]["logits"].update(text=[0.0, float("nan"), 1.0])))
    with pytest.raises(ValueError, match="three numbers"):
        summarize(mutate(lambda r: r[0]["logits"].update(text=[0.0, 1.0])))


def test_rejects_self_mismatch():
    with pytest.raises(ValueError, match="replay identity"):
        summarize(mutate(lambda r: r[7]["logits"].update({"self": [0.0, 0.0, 1e-9]})))


def test_rejects_constant_base_letter_but_not_one_family_smoke():
    def always_a(f, b, s, o, g):
        return {"base": o[0]}

    with pytest.raises(ValueError, match="constant letter"):
        summarize(make_rows(policy=always_a))
    out = summarize(make_rows(FAMILIES[:1], policy=always_a), n_families=1)
    assert out["n_families"] == 1 and out["protocol"]["constant_base_letter_check"] is False
    assert out["arms"]["base"]["original"]["letter_counts"]["A"] == 12


def test_unchanged_logits_under_intervention_are_allowed():
    rows = make_rows()
    for r in rows:
        r["logits"]["projection"] = list(r["logits"]["base"])
    out = summarize(rows)
    assert out["arms"]["projection"]["reversed"]["vs_base"]["flips"] == 0
    assert out["primary"]["mean"] == 0.0


def test_row_order_and_numpy_ints_do_not_matter():
    import numpy as np

    rows = make_rows()
    for r in rows:
        r["order"] = np.array(r["order"])
        r["gold"] = np.int64(r["gold"])
    shuffled = list(reversed(rows))
    assert summarize(shuffled) == summarize(make_rows())
    assert len(list(itertools.permutations(range(3)))) == 6
